//! wgpu renderer: instanced cuboids, one Lambert directional light, one depth-tested world
//! pass and a screen-space FPS overlay pass.

use crate::cube::{cube_geometry, CubeVertex, HALF_EXTENT, INDEX_COUNT};
use crate::hud::{build_fps_vertices, UiVertex};
use crate::math::{Mat4, Vec3};
use crate::particles::ParticleRenderSource;
use crate::scene::{RenderBox, Scene};
use crate::sphere::sphere_geometry;
use bytemuck::{Pod, Zeroable};
use simp_particles::Particle;
use std::error::Error;
use std::mem::size_of;
use std::num::NonZeroU64;
use std::sync::Arc;
use wgpu::util::DeviceExt;
use winit::window::Window;

pub type RendererInitError = Box<dyn Error + Send + Sync + 'static>;

const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

// Window colors are authored as sRGB. Shading happens in linear light and the sRGB
// swap-chain format converts the result back on write.
const BACKGROUND_SRGB: u8 = 0x20;
const FPS_TEXT_SRGB: [u8; 3] = [0xE6, 0xEC, 0xF2];
const FPS_SHADOW_SRGB: [u8; 3] = [0x08, 0x0B, 0x0F];

// Camera, light and the initially empty depth range are fixed for this vertical slice.
const CAMERA_EYE: Vec3 = Vec3::new(5.6, 4.5, 7.9);
const CAMERA_TARGET: Vec3 = Vec3::new(0.0, 2.7, 0.0);
const CAMERA_UP: Vec3 = Vec3::new(0.0, 1.0, 0.0);
// The particle heap is lower and wider than the rigid-body stack, so it gets a closer view.
const PARTICLE_CAMERA_EYE: Vec3 = Vec3::new(4.2, 3.2, 5.8);
const PARTICLE_CAMERA_TARGET: Vec3 = Vec3::new(0.0, 1.05, 0.0);
const VERTICAL_FOV_RADIANS: f32 = 40.0 * std::f32::consts::PI / 180.0;
const Z_NEAR: f32 = 0.1;
const Z_FAR: f32 = 100.0;

/// Direction from the scene toward the light (not the direction light rays travel).
const LIGHT_DIRECTION: Vec3 = Vec3::new(0.45, 0.90, 0.80);
const LIGHT_COLOR: [f32; 3] = [1.0, 1.0, 1.0];
const LIGHT_INTENSITY: f32 = 1.6;

const INITIAL_INSTANCE_CAPACITY: usize = 8;
const INITIAL_UI_VERTEX_CAPACITY: usize = 8192;
const INITIAL_CPU_PARTICLE_CAPACITY: usize = 4096;

/// Uniform block shared with `src/shaders/cube.wgsl`.
/// One matrix (64 bytes) plus two vec4 values (32 bytes), 16-byte aligned.
#[repr(C, align(16))]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SceneUniform {
    view_proj: [[f32; 4]; 4],
    light_direction: [f32; 4],
    light_color: [f32; 4],
}

// Keep these offsets in sync with the WGSL `Scene` struct.
const _: () = {
    assert!(size_of::<SceneUniform>() == 96);
    assert!(std::mem::offset_of!(SceneUniform, view_proj) == 0);
    assert!(std::mem::offset_of!(SceneUniform, light_direction) == 64);
    assert!(std::mem::offset_of!(SceneUniform, light_color) == 80);
};

/// Per-instance model and normal matrices plus linear albedo, shared with `cube.wgsl`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Pod, Zeroable)]
struct InstanceRaw {
    model: [[f32; 4]; 4],
    normal_matrix: [[f32; 4]; 4],
    albedo: [f32; 4],
}

// Keep these offsets in sync with the vertex inputs in `cube.wgsl`.
const _: () = {
    assert!(size_of::<InstanceRaw>() == 144);
    assert!(std::mem::offset_of!(InstanceRaw, model) == 0);
    assert!(std::mem::offset_of!(InstanceRaw, normal_matrix) == 64);
    assert!(std::mem::offset_of!(InstanceRaw, albedo) == 128);
    assert!(size_of::<CubeVertex>() == 24);
    assert!(size_of::<UiVertex>() == 24);
};

const CUBE_VERTEX_ATTRIBUTES: [wgpu::VertexAttribute; 2] =
    wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3];
const INSTANCE_ATTRIBUTES: [wgpu::VertexAttribute; 9] = wgpu::vertex_attr_array![
    2 => Float32x4,
    3 => Float32x4,
    4 => Float32x4,
    5 => Float32x4,
    6 => Float32x4,
    7 => Float32x4,
    8 => Float32x4,
    9 => Float32x4,
    10 => Float32x4,
];
const UI_VERTEX_ATTRIBUTES: [wgpu::VertexAttribute; 2] =
    wgpu::vertex_attr_array![0 => Float32x2, 1 => Float32x4];

pub struct Renderer {
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    world_pipeline: wgpu::RenderPipeline,
    particle_pipeline: wgpu::RenderPipeline,
    ui_pipeline: wgpu::RenderPipeline,
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    scene_uniform_buffer: wgpu::Buffer,
    scene_bind_group: wgpu::BindGroup,
    instance_buffer: wgpu::Buffer,
    instance_capacity: usize,
    particle_bind_group_layout: wgpu::BindGroupLayout,
    sphere_vertex_buffer: wgpu::Buffer,
    sphere_index_buffer: wgpu::Buffer,
    sphere_index_count: u32,
    cpu_particle_buffer: wgpu::Buffer,
    cpu_particle_capacity: usize,
    ui_vertex_buffer: wgpu::Buffer,
    ui_vertex_capacity: usize,
    depth_view: wgpu::TextureView,
    _depth_texture: wgpu::Texture,
    clear_color: wgpu::Color,
    fps_text_linear: [f32; 4],
    fps_shadow_linear: [f32; 4],
}

impl Renderer {
    pub fn new(window: Arc<Window>, width: u32, height: u32) -> Result<Self, RendererInitError> {
        let width = width.max(1);
        let height = height.max(1);

        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::from_env_or_default());
        let surface = instance
            .create_surface(window)
            .map_err(|error| init_error(format!("failed to create a window surface: {error}")))?;

        let adapter = request_adapter(&instance, &surface)?;
        let adapter_info = adapter.get_info();
        eprintln!(
            "SIMP Engine | adapter: {} | backend: {:?}",
            adapter_info.name, adapter_info.backend
        );

        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("SIMP Engine device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::downlevel_defaults().using_resolution(adapter.limits()),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        }))
        .map_err(|error| init_error(format!("failed to create a GPU device: {error}")))?;

        let capabilities = surface.get_capabilities(&adapter);
        let format = preferred_surface_format(&capabilities.formats).ok_or_else(|| {
            init_error("the window surface does not expose an sRGB texture format")
        })?;
        let present_mode = if capabilities
            .present_modes
            .contains(&wgpu::PresentMode::Fifo)
        {
            wgpu::PresentMode::Fifo
        } else {
            capabilities
                .present_modes
                .first()
                .copied()
                .ok_or_else(|| init_error("the window surface exposes no present modes"))?
        };
        let alpha_mode = capabilities
            .alpha_modes
            .first()
            .copied()
            .unwrap_or(wgpu::CompositeAlphaMode::Opaque);

        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width,
            height,
            present_mode,
            desired_maximum_frame_latency: 2,
            alpha_mode,
            view_formats: Vec::new(),
        };
        surface.configure(&device, &config);

        let (depth_texture, depth_view) = create_depth_target(&device, width, height);

        let world_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Instanced Lambert shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/cube.wgsl").into()),
        });
        let ui_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("HUD overlay shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/ui.wgsl").into()),
        });
        let particle_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Instanced soil-particle shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/particle.wgsl").into()),
        });

        let scene_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Scene bind group layout"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(size_of::<SceneUniform>() as u64),
                    },
                    count: None,
                }],
            });

        let scene_uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Scene uniforms"),
            size: size_of::<SceneUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let scene_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Scene bind group"),
            layout: &scene_bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: scene_uniform_buffer.as_entire_binding(),
            }],
        });
        let particle_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Particle storage bind group layout"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                }],
            });

        let world_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("World pipeline layout"),
                bind_group_layouts: &[&scene_bind_group_layout],
                push_constant_ranges: &[],
            });
        let particle_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Particle pipeline layout"),
                bind_group_layouts: &[&scene_bind_group_layout, &particle_bind_group_layout],
                push_constant_ranges: &[],
            });
        let ui_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("HUD pipeline layout"),
            bind_group_layouts: &[],
            push_constant_ranges: &[],
        });

        let cube_vertex_layout = wgpu::VertexBufferLayout {
            array_stride: size_of::<CubeVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &CUBE_VERTEX_ATTRIBUTES,
        };
        let instance_layout = wgpu::VertexBufferLayout {
            array_stride: size_of::<InstanceRaw>() as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &INSTANCE_ATTRIBUTES,
        };

        let world_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Instanced box pipeline"),
            layout: Some(&world_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &world_shader,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[cube_vertex_layout, instance_layout],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: Some(wgpu::Face::Back),
                unclipped_depth: false,
                polygon_mode: wgpu::PolygonMode::Fill,
                conservative: false,
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::Less,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &world_shader,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview: None,
            cache: None,
        });

        let sphere_vertex_layout = wgpu::VertexBufferLayout {
            array_stride: size_of::<CubeVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &CUBE_VERTEX_ATTRIBUTES,
        };
        let particle_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Instanced sphere particle pipeline"),
            layout: Some(&particle_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &particle_shader,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[sphere_vertex_layout],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: Some(wgpu::Face::Back),
                unclipped_depth: false,
                polygon_mode: wgpu::PolygonMode::Fill,
                conservative: false,
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::Less,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &particle_shader,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview: None,
            cache: None,
        });

        let ui_vertex_layout = wgpu::VertexBufferLayout {
            array_stride: size_of::<UiVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &UI_VERTEX_ATTRIBUTES,
        };
        let ui_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("HUD overlay pipeline"),
            layout: Some(&ui_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &ui_shader,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[ui_vertex_layout],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                unclipped_depth: false,
                polygon_mode: wgpu::PolygonMode::Fill,
                conservative: false,
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &ui_shader,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview: None,
            cache: None,
        });

        let (vertices, indices) = cube_geometry();
        let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Cube vertex buffer"),
            contents: bytemuck::cast_slice(&vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Cube index buffer"),
            contents: bytemuck::cast_slice(&indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        let (sphere_vertices, sphere_indices) = sphere_geometry();
        let sphere_vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Particle sphere vertex buffer"),
            contents: bytemuck::cast_slice(&sphere_vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let sphere_index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Particle sphere index buffer"),
            contents: bytemuck::cast_slice(&sphere_indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        let sphere_index_count = sphere_indices.len() as u32;

        let instance_buffer = create_dynamic_vertex_buffer(
            &device,
            "Instance buffer",
            INITIAL_INSTANCE_CAPACITY,
            size_of::<InstanceRaw>() as u64,
        );
        let ui_vertex_buffer = create_dynamic_vertex_buffer(
            &device,
            "HUD vertex buffer",
            INITIAL_UI_VERTEX_CAPACITY,
            size_of::<UiVertex>() as u64,
        );
        let cpu_particle_buffer = create_dynamic_storage_buffer(
            &device,
            "CPU particle storage buffer",
            INITIAL_CPU_PARTICLE_CAPACITY,
            size_of::<Particle>() as u64,
        );

        let background = srgb_u8_to_linear(BACKGROUND_SRGB);
        let clear_color = wgpu::Color {
            r: f64::from(background),
            g: f64::from(background),
            b: f64::from(background),
            a: 1.0,
        };
        let fps_text_linear = [
            srgb_u8_to_linear(FPS_TEXT_SRGB[0]),
            srgb_u8_to_linear(FPS_TEXT_SRGB[1]),
            srgb_u8_to_linear(FPS_TEXT_SRGB[2]),
            1.0,
        ];
        let fps_shadow_linear = [
            srgb_u8_to_linear(FPS_SHADOW_SRGB[0]),
            srgb_u8_to_linear(FPS_SHADOW_SRGB[1]),
            srgb_u8_to_linear(FPS_SHADOW_SRGB[2]),
            1.0,
        ];

        Ok(Self {
            surface,
            device,
            queue,
            config,
            world_pipeline,
            particle_pipeline,
            ui_pipeline,
            vertex_buffer,
            index_buffer,
            scene_uniform_buffer,
            scene_bind_group,
            instance_buffer,
            instance_capacity: INITIAL_INSTANCE_CAPACITY,
            particle_bind_group_layout,
            sphere_vertex_buffer,
            sphere_index_buffer,
            sphere_index_count,
            cpu_particle_buffer,
            cpu_particle_capacity: INITIAL_CPU_PARTICLE_CAPACITY,
            ui_vertex_buffer,
            ui_vertex_capacity: INITIAL_UI_VERTEX_CAPACITY,
            depth_view,
            _depth_texture: depth_texture,
            clear_color,
            fps_text_linear,
            fps_shadow_linear,
        })
    }

    pub(crate) fn device(&self) -> &wgpu::Device {
        &self.device
    }

    pub(crate) fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    /// Reconfigures the swap chain and recreates the depth buffer at the new physical size.
    /// Zero-sized resize events (minimized windows) are ignored until a non-zero size arrives.
    pub fn resize(&mut self, new_width: u32, new_height: u32) {
        if new_width == 0 || new_height == 0 {
            return;
        }

        let size_changed = new_width != self.config.width || new_height != self.config.height;
        self.config.width = new_width;
        self.config.height = new_height;
        // Always reconfigure: besides Resized events, this is also how `SurfaceError::Lost`
        // and `SurfaceError::Outdated` are recovered when the window size did not change.
        self.surface.configure(&self.device, &self.config);

        if size_changed {
            let (depth_texture, depth_view) =
                create_depth_target(&self.device, new_width, new_height);
            self.depth_view = depth_view;
            self._depth_texture = depth_texture;
        }
    }

    /// Draws one frame: the physics scene plus the FPS overlay in the top-left corner.
    pub fn render(
        &mut self,
        scene: &Scene,
        fps: Option<u32>,
        scale_factor: f64,
    ) -> Result<(), wgpu::SurfaceError> {
        let frame = self.surface.get_current_texture()?;
        let output_view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        let aspect_ratio = self.config.width as f32 / self.config.height as f32;
        let projection = Mat4::perspective_rh(VERTICAL_FOV_RADIANS, aspect_ratio, Z_NEAR, Z_FAR);
        let view = Mat4::look_at_rh(CAMERA_EYE, CAMERA_TARGET, CAMERA_UP);
        let view_proj = projection * view;
        let light_direction = LIGHT_DIRECTION.normalized();
        let scene_uniform = SceneUniform {
            view_proj: view_proj.to_cols_array(),
            light_direction: [light_direction.x, light_direction.y, light_direction.z, 0.0],
            light_color: [
                LIGHT_COLOR[0],
                LIGHT_COLOR[1],
                LIGHT_COLOR[2],
                LIGHT_INTENSITY,
            ],
        };
        self.queue.write_buffer(
            &self.scene_uniform_buffer,
            0,
            bytemuck::bytes_of(&scene_uniform),
        );

        let mut instances = Vec::new();
        for render_box in scene.render_boxes() {
            let scale = render_box.half_extents / HALF_EXTENT;
            let model = Mat4::from_trs(render_box.orientation, render_box.center, scale);
            let normal_matrix = Mat4::normal_matrix(render_box.orientation, scale);
            let albedo = render_box.albedo_srgb.map(srgb_u8_to_linear);
            instances.push(InstanceRaw {
                model: model.to_cols_array(),
                normal_matrix: normal_matrix.to_cols_array(),
                albedo: [albedo[0], albedo[1], albedo[2], 1.0],
            });
        }
        let instance_count = instances.len();
        if instance_count > 0 {
            self.ensure_instance_capacity(instance_count);
            self.queue
                .write_buffer(&self.instance_buffer, 0, bytemuck::cast_slice(&instances));
        }

        let ui_vertices = build_fps_vertices(
            fps,
            self.config.width,
            self.config.height,
            scale_factor,
            self.fps_text_linear,
            self.fps_shadow_linear,
        );
        let ui_vertex_count = ui_vertices.len();
        if ui_vertex_count > 0 {
            self.ensure_ui_vertex_capacity(ui_vertex_count);
            self.queue.write_buffer(
                &self.ui_vertex_buffer,
                0,
                bytemuck::cast_slice(&ui_vertices),
            );
        }

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("SIMP frame encoder"),
            });

        {
            let mut render_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("World pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &output_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(self.clear_color),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        // Depth is cleared again next frame, so there is no need to write it back.
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });

            if instance_count > 0 {
                render_pass.set_pipeline(&self.world_pipeline);
                render_pass.set_bind_group(0, &self.scene_bind_group, &[]);
                render_pass.set_vertex_buffer(0, self.vertex_buffer.slice(..));
                render_pass.set_vertex_buffer(1, self.instance_buffer.slice(..));
                render_pass
                    .set_index_buffer(self.index_buffer.slice(..), wgpu::IndexFormat::Uint16);
                render_pass.draw_indexed(0..INDEX_COUNT, 0, 0..instance_count as u32);
            }
        }

        if ui_vertex_count > 0 {
            let mut render_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("HUD pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &output_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            render_pass.set_pipeline(&self.ui_pipeline);
            render_pass.set_vertex_buffer(0, self.ui_vertex_buffer.slice(..));
            render_pass.draw(0..ui_vertex_count as u32, 0..1);
        }

        self.queue.submit(Some(encoder.finish()));
        frame.present();
        Ok(())
    }

    /// Draws the particle demo: optional static boxes, instanced sphere grains and the HUD.
    ///
    /// CPU particles are uploaded into a renderer-owned storage buffer. GPU particles are
    /// already in the compute storage buffer, so the same buffer is bound read-only for the
    /// vertex stage and no readback or per-frame instance upload is needed.
    pub fn render_particles(
        &mut self,
        source: ParticleRenderSource<'_>,
        boxes: &[RenderBox],
        fps: Option<u32>,
        scale_factor: f64,
    ) -> Result<(), wgpu::SurfaceError> {
        let frame = self.surface.get_current_texture()?;
        let output_view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        let aspect_ratio = self.config.width as f32 / self.config.height as f32;
        let projection = Mat4::perspective_rh(VERTICAL_FOV_RADIANS, aspect_ratio, Z_NEAR, Z_FAR);
        let view = Mat4::look_at_rh(PARTICLE_CAMERA_EYE, PARTICLE_CAMERA_TARGET, CAMERA_UP);
        let view_proj = projection * view;
        let light_direction = LIGHT_DIRECTION.normalized();
        let scene_uniform = SceneUniform {
            view_proj: view_proj.to_cols_array(),
            light_direction: [light_direction.x, light_direction.y, light_direction.z, 0.0],
            light_color: [
                LIGHT_COLOR[0],
                LIGHT_COLOR[1],
                LIGHT_COLOR[2],
                LIGHT_INTENSITY,
            ],
        };
        self.queue.write_buffer(
            &self.scene_uniform_buffer,
            0,
            bytemuck::bytes_of(&scene_uniform),
        );

        let instances = box_instances(boxes);
        let instance_count = instances.len();
        if instance_count > 0 {
            self.ensure_instance_capacity(instance_count);
            self.queue
                .write_buffer(&self.instance_buffer, 0, bytemuck::cast_slice(&instances));
        }

        let particle_bind_group = match source {
            ParticleRenderSource::Cpu(particles) => {
                let count = particles.len() as u32;
                if !particles.is_empty() {
                    self.ensure_cpu_particle_capacity(particles.len());
                    self.queue.write_buffer(
                        &self.cpu_particle_buffer,
                        0,
                        bytemuck::cast_slice(particles),
                    );
                }
                let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("CPU particle storage bind group"),
                    layout: &self.particle_bind_group_layout,
                    entries: &[wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.cpu_particle_buffer.as_entire_binding(),
                    }],
                });
                (bind_group, count)
            }
            ParticleRenderSource::Gpu { buffer, count } => {
                let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("GPU particle storage bind group"),
                    layout: &self.particle_bind_group_layout,
                    entries: &[wgpu::BindGroupEntry {
                        binding: 0,
                        resource: buffer.as_entire_binding(),
                    }],
                });
                (bind_group, count)
            }
        };

        let ui_vertices = build_fps_vertices(
            fps,
            self.config.width,
            self.config.height,
            scale_factor,
            self.fps_text_linear,
            self.fps_shadow_linear,
        );
        let ui_vertex_count = ui_vertices.len();
        if ui_vertex_count > 0 {
            self.ensure_ui_vertex_capacity(ui_vertex_count);
            self.queue.write_buffer(
                &self.ui_vertex_buffer,
                0,
                bytemuck::cast_slice(&ui_vertices),
            );
        }

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("SIMP particle frame encoder"),
            });
        {
            let mut render_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Particle world pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &output_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(self.clear_color),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });

            if instance_count > 0 {
                render_pass.set_pipeline(&self.world_pipeline);
                render_pass.set_bind_group(0, &self.scene_bind_group, &[]);
                render_pass.set_vertex_buffer(0, self.vertex_buffer.slice(..));
                render_pass.set_vertex_buffer(1, self.instance_buffer.slice(..));
                render_pass
                    .set_index_buffer(self.index_buffer.slice(..), wgpu::IndexFormat::Uint16);
                render_pass.draw_indexed(0..INDEX_COUNT, 0, 0..instance_count as u32);
            }

            if particle_bind_group.1 > 0 {
                render_pass.set_pipeline(&self.particle_pipeline);
                render_pass.set_bind_group(0, &self.scene_bind_group, &[]);
                render_pass.set_bind_group(1, &particle_bind_group.0, &[]);
                render_pass.set_vertex_buffer(0, self.sphere_vertex_buffer.slice(..));
                render_pass.set_index_buffer(
                    self.sphere_index_buffer.slice(..),
                    wgpu::IndexFormat::Uint16,
                );
                render_pass.draw_indexed(0..self.sphere_index_count, 0, 0..particle_bind_group.1);
            }
        }

        if ui_vertex_count > 0 {
            let mut render_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Particle HUD pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &output_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            render_pass.set_pipeline(&self.ui_pipeline);
            render_pass.set_vertex_buffer(0, self.ui_vertex_buffer.slice(..));
            render_pass.draw(0..ui_vertex_count as u32, 0..1);
        }

        self.queue.submit(Some(encoder.finish()));
        frame.present();
        Ok(())
    }

    fn ensure_instance_capacity(&mut self, required: usize) {
        if required <= self.instance_capacity {
            return;
        }
        let new_capacity = required.next_power_of_two().max(INITIAL_INSTANCE_CAPACITY);
        self.instance_buffer = create_dynamic_vertex_buffer(
            &self.device,
            "Instance buffer",
            new_capacity,
            size_of::<InstanceRaw>() as u64,
        );
        self.instance_capacity = new_capacity;
    }

    fn ensure_ui_vertex_capacity(&mut self, required: usize) {
        if required <= self.ui_vertex_capacity {
            return;
        }
        let new_capacity = required.next_power_of_two().max(INITIAL_UI_VERTEX_CAPACITY);
        self.ui_vertex_buffer = create_dynamic_vertex_buffer(
            &self.device,
            "HUD vertex buffer",
            new_capacity,
            size_of::<UiVertex>() as u64,
        );
        self.ui_vertex_capacity = new_capacity;
    }

    fn ensure_cpu_particle_capacity(&mut self, required: usize) {
        if required <= self.cpu_particle_capacity {
            return;
        }
        let new_capacity = required
            .next_power_of_two()
            .max(INITIAL_CPU_PARTICLE_CAPACITY);
        self.cpu_particle_buffer = create_dynamic_storage_buffer(
            &self.device,
            "CPU particle storage buffer",
            new_capacity,
            size_of::<Particle>() as u64,
        );
        self.cpu_particle_capacity = new_capacity;
    }
}

fn create_dynamic_vertex_buffer(
    device: &wgpu::Device,
    label: &str,
    capacity: usize,
    element_size: u64,
) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: (capacity as u64) * element_size,
        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn create_dynamic_storage_buffer(
    device: &wgpu::Device,
    label: &str,
    capacity: usize,
    element_size: u64,
) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: (capacity as u64) * element_size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn box_instances(boxes: &[RenderBox]) -> Vec<InstanceRaw> {
    boxes
        .iter()
        .map(|render_box| {
            let scale = render_box.half_extents / HALF_EXTENT;
            let model = Mat4::from_trs(render_box.orientation, render_box.center, scale);
            let normal_matrix = Mat4::normal_matrix(render_box.orientation, scale);
            let albedo = render_box.albedo_srgb.map(srgb_u8_to_linear);
            InstanceRaw {
                model: model.to_cols_array(),
                normal_matrix: normal_matrix.to_cols_array(),
                albedo: [albedo[0], albedo[1], albedo[2], 1.0],
            }
        })
        .collect()
}

fn request_adapter(
    instance: &wgpu::Instance,
    surface: &wgpu::Surface<'_>,
) -> Result<wgpu::Adapter, RendererInitError> {
    let high_performance = wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        force_fallback_adapter: false,
        compatible_surface: Some(surface),
    };

    match pollster::block_on(instance.request_adapter(&high_performance)) {
        Ok(adapter) => Ok(adapter),
        Err(hardware_error) => {
            let software_fallback = wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::LowPower,
                force_fallback_adapter: true,
                compatible_surface: Some(surface),
            };
            pollster::block_on(instance.request_adapter(&software_fallback)).map_err(
                |fallback_error| {
                    init_error(format!(
                        "no suitable graphics adapter (hardware: {hardware_error}; software fallback: {fallback_error})"
                    ))
                },
            )
        }
    }
}

fn create_depth_target(
    device: &wgpu::Device,
    width: u32,
    height: u32,
) -> (wgpu::Texture, wgpu::TextureView) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("Scene depth buffer"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: DEPTH_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    (texture, view)
}

fn preferred_surface_format(formats: &[wgpu::TextureFormat]) -> Option<wgpu::TextureFormat> {
    use wgpu::TextureFormat::{Bgra8UnormSrgb, Rgba8UnormSrgb};

    [Bgra8UnormSrgb, Rgba8UnormSrgb]
        .into_iter()
        .find(|preferred| formats.contains(preferred))
        .or_else(|| formats.iter().copied().find(wgpu::TextureFormat::is_srgb))
}

fn srgb_u8_to_linear(channel: u8) -> f32 {
    let encoded = f32::from(channel) / 255.0;
    if encoded <= 0.040_45 {
        encoded / 12.92
    } else {
        ((encoded + 0.055) / 1.055).powf(2.4)
    }
}

fn init_error(message: impl Into<String>) -> RendererInitError {
    Box::new(std::io::Error::other(message.into()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use wgpu::TextureFormat;

    #[test]
    fn srgb_conversion_matches_the_iec_61966_2_1_transfer_function() {
        assert!((srgb_u8_to_linear(0x00) - 0.0).abs() < 1.0e-7);
        assert!((srgb_u8_to_linear(0xFF) - 1.0).abs() < 1.0e-7);
        assert!((srgb_u8_to_linear(0x20) - 0.014_443_844).abs() < 1.0e-7);
        assert!((srgb_u8_to_linear(0xC0) - 0.527_115_1).abs() < 1.0e-6);
    }

    #[test]
    fn surface_format_selection_requires_an_srgb_target() {
        assert_eq!(
            preferred_surface_format(&[TextureFormat::Bgra8Unorm, TextureFormat::Rgba8UnormSrgb]),
            Some(TextureFormat::Rgba8UnormSrgb)
        );
        assert_eq!(
            preferred_surface_format(&[
                TextureFormat::Rgba8UnormSrgb,
                TextureFormat::Bgra8UnormSrgb
            ]),
            Some(TextureFormat::Bgra8UnormSrgb)
        );
        assert_eq!(preferred_surface_format(&[TextureFormat::Bgra8Unorm]), None);
    }

    #[test]
    fn gpu_vertex_and_uniform_layouts_have_the_expected_packed_sizes() {
        assert_eq!(size_of::<SceneUniform>(), 96);
        assert_eq!(size_of::<InstanceRaw>(), 144);
        assert_eq!(size_of::<CubeVertex>(), 24);
        assert_eq!(size_of::<UiVertex>(), 24);
        assert_eq!(CUBE_VERTEX_ATTRIBUTES[1].offset, 12);
        assert_eq!(INSTANCE_ATTRIBUTES[0].offset, 0);
        assert_eq!(INSTANCE_ATTRIBUTES[8].offset, 128);
        assert_eq!(UI_VERTEX_ATTRIBUTES[1].offset, 8);
    }
}
