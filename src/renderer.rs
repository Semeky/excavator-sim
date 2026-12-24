//! wgpu renderer: one cube, one Lambert directional light, one depth-tested pass.

use crate::cube::{cube_geometry, CubeVertex, INDEX_COUNT};
use crate::math::{Mat4, Vec3};
use bytemuck::{Pod, Zeroable};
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
const CUBE_ALBEDO_SRGB: u8 = 0xC0;

// Camera and light setup for the single static scene.
const CAMERA_EYE: Vec3 = Vec3::new(3.2, 2.35, 4.65);
const CAMERA_TARGET: Vec3 = Vec3::new(0.0, 0.0, 0.0);
const CAMERA_UP: Vec3 = Vec3::new(0.0, 1.0, 0.0);
const VERTICAL_FOV_RADIANS: f32 = 40.0 * std::f32::consts::PI / 180.0;
const Z_NEAR: f32 = 0.1;
const Z_FAR: f32 = 100.0;
const BASE_TILT_RADIANS: f32 = 0.30;

/// Direction from the scene toward the light (not the direction light rays travel).
const LIGHT_DIRECTION: Vec3 = Vec3::new(0.45, 0.90, 0.80);
const LIGHT_COLOR: [f32; 3] = [1.0, 1.0, 1.0];
const LIGHT_INTENSITY: f32 = 1.6;

/// Uniform block shared with `src/shaders/cube.wgsl`.
/// Two matrices (128 bytes) plus three vec4 values (48 bytes), 16-byte aligned.
#[repr(C, align(16))]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SceneUniform {
    view_proj: [[f32; 4]; 4],
    model: [[f32; 4]; 4],
    light_direction: [f32; 4],
    light_color: [f32; 4],
    albedo: [f32; 4],
}

// Keep these offsets in sync with the WGSL `Scene` struct.
const _: () = {
    assert!(size_of::<SceneUniform>() == 176);
    assert!(std::mem::offset_of!(SceneUniform, view_proj) == 0);
    assert!(std::mem::offset_of!(SceneUniform, model) == 64);
    assert!(std::mem::offset_of!(SceneUniform, light_direction) == 128);
    assert!(std::mem::offset_of!(SceneUniform, light_color) == 144);
    assert!(std::mem::offset_of!(SceneUniform, albedo) == 160);
};
const _: () = assert!(size_of::<CubeVertex>() == 24);

const VERTEX_ATTRIBUTES: [wgpu::VertexAttribute; 2] =
    wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3];

pub struct Renderer {
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    pipeline: wgpu::RenderPipeline,
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    uniform_buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    depth_view: wgpu::TextureView,
    _depth_texture: wgpu::Texture,
    clear_color: wgpu::Color,
    albedo_linear: f32,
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

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Cube Lambert shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/cube.wgsl").into()),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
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

        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Scene uniforms"),
            size: size_of::<SceneUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Scene bind group"),
            layout: &bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Cube pipeline layout"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });

        let vertex_buffer_layout = wgpu::VertexBufferLayout {
            array_stride: size_of::<CubeVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &VERTEX_ATTRIBUTES,
        };

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Cube pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[vertex_buffer_layout],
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
                module: &shader,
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

        let background = srgb_u8_to_linear(BACKGROUND_SRGB);
        let clear_color = wgpu::Color {
            r: f64::from(background),
            g: f64::from(background),
            b: f64::from(background),
            a: 1.0,
        };

        Ok(Self {
            surface,
            device,
            queue,
            config,
            pipeline,
            vertex_buffer,
            index_buffer,
            uniform_buffer,
            bind_group,
            depth_view,
            _depth_texture: depth_texture,
            clear_color,
            albedo_linear: srgb_u8_to_linear(CUBE_ALBEDO_SRGB),
        })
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

    /// Draws one frame. `rotation_radians` rotates the cube around the world Y axis.
    pub fn render(&mut self, rotation_radians: f32) -> Result<(), wgpu::SurfaceError> {
        let frame = self.surface.get_current_texture()?;
        let output_view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        let aspect_ratio = self.config.width as f32 / self.config.height as f32;
        let projection = Mat4::perspective_rh(VERTICAL_FOV_RADIANS, aspect_ratio, Z_NEAR, Z_FAR);
        let view = Mat4::look_at_rh(CAMERA_EYE, CAMERA_TARGET, CAMERA_UP);
        let view_proj = projection * view;
        let model = Mat4::rotation_y(rotation_radians) * Mat4::rotation_x(BASE_TILT_RADIANS);

        let light_direction = LIGHT_DIRECTION.normalized();
        let scene = SceneUniform {
            view_proj: view_proj.to_cols_array(),
            model: model.to_cols_array(),
            light_direction: [light_direction.x, light_direction.y, light_direction.z, 0.0],
            light_color: [
                LIGHT_COLOR[0],
                LIGHT_COLOR[1],
                LIGHT_COLOR[2],
                LIGHT_INTENSITY,
            ],
            albedo: [
                self.albedo_linear,
                self.albedo_linear,
                self.albedo_linear,
                1.0,
            ],
        };
        self.queue
            .write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&scene));

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("SIMP frame encoder"),
            });

        {
            let mut render_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Cube pass"),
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

            render_pass.set_pipeline(&self.pipeline);
            render_pass.set_bind_group(0, &self.bind_group, &[]);
            render_pass.set_vertex_buffer(0, self.vertex_buffer.slice(..));
            render_pass.set_index_buffer(self.index_buffer.slice(..), wgpu::IndexFormat::Uint16);
            render_pass.draw_indexed(0..INDEX_COUNT, 0, 0..1);
        }

        self.queue.submit(Some(encoder.finish()));
        frame.present();
        Ok(())
    }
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
            pollster::block_on(instance.request_adapter(&software_fallback)).map_err(|fallback_error| {
                init_error(format!(
                    "no suitable graphics adapter (hardware: {hardware_error}; software fallback: {fallback_error})"
                ))
            })
        }
    }
}

fn create_depth_target(
    device: &wgpu::Device,
    width: u32,
    height: u32,
) -> (wgpu::Texture, wgpu::TextureView) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("Cube depth buffer"),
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
}
