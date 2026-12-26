//! GPU renderer for the physically simulated ground particles.
//!
//! The particle renderer only reads the DEM storage buffer. It owns the visual material
//! palette, per-particle appearance records, screen-space LOD compaction, shadows and dust.
//! Physics and rendering therefore stay independent: the DEM solver never sees a material,
//! mesh, light or dust particle, and the renderer never advances or mutates simulation state.

use crate::cube::{CubeVertex, INDEX_COUNT};
use crate::math::{Mat4, Vec3};
use crate::particle_visuals::{
    appearance_for_particle, particle_materials_gpu, ParticleAppearance, ParticleLodSettings,
    ParticleMaterialGpu, DEFAULT_PARTICLE_LOD, DUST_CAPACITY, MAX_DUST_EMISSIONS_PER_FRAME,
    PARTICLE_BUCKET_COUNT, PARTICLE_LOD_COUNT, PARTICLE_MATERIAL_COUNT, PARTICLE_MESH_FAMILY_COUNT,
};
use crate::particles::ParticleRenderSource;
use crate::renderer::{box_instances, InstanceRaw, CUBE_VERTEX_ATTRIBUTES, INSTANCE_ATTRIBUTES};
use crate::scene::RenderBox;
use crate::sphere::{rock_geometry, sphere_geometry_with};
use bytemuck::{Pod, Zeroable};
use simp_particles::Particle;
use std::mem::size_of;
use std::num::NonZeroU64;
use std::time::Instant;
use wgpu::util::{DeviceExt, DrawIndexedIndirectArgs};

const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
const SHADOW_MAP_SIZE: u32 = 2_048;
const SHADOW_HALF_EXTENT: f32 = 6.5;
const SHADOW_TARGET_Y: f32 = 1.55;
const SHADOW_DISTANCE: f32 = 20.0;
const SHADOW_NEAR: f32 = 0.5;
const SHADOW_FAR: f32 = 40.0;
const SHADOW_DEPTH_BIAS: f32 = 0.0018;

const PARTICLE_CAMERA_EYE: Vec3 = Vec3::new(5.2, 4.1, 7.2);
const PARTICLE_CAMERA_TARGET: Vec3 = Vec3::new(0.0, 1.3, 0.0);
const CAMERA_UP: Vec3 = Vec3::new(0.0, 1.0, 0.0);
const VERTICAL_FOV_RADIANS: f32 = 40.0 * std::f32::consts::PI / 180.0;
const Z_NEAR: f32 = 0.1;
const Z_FAR: f32 = 100.0;
const SOFT_DEPTH_FADE: f32 = 0.22;

/// Direction from the scene toward the directional light.
const LIGHT_DIRECTION: Vec3 = Vec3::new(-0.45, 0.88, 0.42);
const LIGHT_INTENSITY: f32 = 1.75;
const LIGHT_AMBIENT: f32 = 1.0;

const INITIAL_CPU_PARTICLE_CAPACITY: usize = 4_096;
const INITIAL_APPEARANCE_CAPACITY: usize = 4_096;
const INITIAL_BUCKET_INSTANCE_CAPACITY: usize = 1_024;
const INITIAL_PREVIOUS_VELOCITY_CAPACITY: usize = 4_096;
const INITIAL_GROUND_INSTANCE_CAPACITY: usize = 8;
const DUST_WORKGROUP_SIZE: u32 = 64;
const CULL_WORKGROUP_SIZE: u32 = 64;
const MAX_EFFECT_FRAME_SECONDS: f32 = 0.05;
/// Coarse renderer-owned visual soil skin. The physical DEM particles are unchanged.
const SOIL_SURFACE_GRID_SIZE: u32 = 192;
const SOIL_SURFACE_HALF_EXTENT: f32 = 4.6;
const SOIL_SURFACE_CELL_SIZE: f32 =
    (SOIL_SURFACE_HALF_EXTENT * 2.0) / SOIL_SURFACE_GRID_SIZE as f32;
const SOIL_SURFACE_SPLAT_RADIUS: f32 = 0.105;
const SOIL_SURFACE_TOP_FRACTION: f32 = 0.15;
const SOIL_SURFACE_MAX_SPEED: f32 = 0.5;
/// The renderer-only soil skin waits for the clod to come down from its 2 m start. During
/// the fall and the first moments of breakup some grains are momentarily slow above the
/// heap; splatting them would draw floating sheet-like spires over the scene.
const SOIL_SURFACE_SETTLE_SECONDS: f32 = 1.25;
const SOIL_SURFACE_VERTEX_COUNT: u32 = SOIL_SURFACE_GRID_SIZE * SOIL_SURFACE_GRID_SIZE * 6;

fn soil_surface_ready(effect_time: f32) -> bool {
    effect_time >= SOIL_SURFACE_SETTLE_SECONDS
}

/// One LOD level is a pair of smooth-sphere segments; level 0 is the full mesh.
const SPHERE_LOD_SEGMENTS: [(u32, u32); PARTICLE_LOD_COUNT] = [(20, 10), (12, 6), (8, 4)];

/// Uniform block shared with the particle, culling, ground, shadow and dust WGSL files.
///
/// `materials` starts at byte 272 after ten 16-byte-aligned values (two mat4s and eight vec4s).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct ParticleFrameUniform {
    view_proj: [[f32; 4]; 4],
    shadow_view_proj: [[f32; 4]; 4],
    camera_position: [f32; 4],
    camera_right: [f32; 4],
    camera_up: [f32; 4],
    light_direction: [f32; 4],
    light_color: [f32; 4],
    viewport: [f32; 4],
    lod: [f32; 4],
    counts: [f32; 4],
    projection: [f32; 4],
    materials: [ParticleMaterialGpu; PARTICLE_MATERIAL_COUNT],
}

/// Parameters shared by the soil-surface splat compute shader and its Rust setup.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct SoilSurfaceParams {
    grid: [f32; 4],
    surface: [f32; 4],
}

const _: () = {
    assert!(size_of::<ParticleFrameUniform>() == 592);
    assert!(size_of::<ParticleMaterialGpu>() == 80);
    assert!(std::mem::offset_of!(ParticleFrameUniform, shadow_view_proj) == 64);
    assert!(std::mem::offset_of!(ParticleFrameUniform, materials) == 272);
    assert!(std::mem::size_of::<Particle>() == 64);
    assert!(std::mem::size_of::<ParticleAppearance>() == 16);
    assert!(std::mem::size_of::<DrawIndexedIndirectArgs>() == 20);
    assert!(std::mem::size_of::<DustParticleGpu>() == 64);
    assert!(std::mem::size_of::<SoilSurfaceParams>() == 32);
};

/// Four `vec4<f32>` values matching `DustParticle` in `dust.wgsl` (64 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct DustParticleGpu {
    position_and_age: [f32; 4],
    velocity_and_life: [f32; 4],
    size_opacity_seed: [f32; 4],
    tint: [f32; 4],
}

const BUCKET_INDEX_ATTRIBUTES: [wgpu::VertexAttribute; 1] = wgpu::vertex_attr_array![2 => Uint32];

struct MeshGpu {
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    index_count: u32,
}

/// Renderer-owned GPU state for the particle scene. `Renderer` owns this type and the
/// swap-chain/HUD wiring; DEM worlds only supply a read-only particle buffer.
pub struct ParticleGpuRenderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    gpu_materials: [ParticleMaterialGpu; PARTICLE_MATERIAL_COUNT],
    lod_settings: ParticleLodSettings,

    frame_uniform_buffer: wgpu::Buffer,
    frame_bind_group: wgpu::BindGroup,
    particle_bind_group_layout: wgpu::BindGroupLayout,
    cull_bind_group_layout: wgpu::BindGroupLayout,
    dust_emit_bind_group_layout: wgpu::BindGroupLayout,
    dust_integrate_bind_group_layout: wgpu::BindGroupLayout,
    dust_draw_bind_group_layout: wgpu::BindGroupLayout,
    scene_depth_bind_group_layout: wgpu::BindGroupLayout,
    soil_surface_compute_bind_group_layout: wgpu::BindGroupLayout,
    soil_surface_draw_bind_group: wgpu::BindGroup,

    particle_pipeline: wgpu::RenderPipeline,
    ground_pipeline: wgpu::RenderPipeline,
    soil_surface_pipeline: wgpu::RenderPipeline,
    shadow_pipeline: wgpu::RenderPipeline,
    dust_pipeline: wgpu::RenderPipeline,
    cull_pipeline: wgpu::ComputePipeline,
    dust_emit_pipeline: wgpu::ComputePipeline,
    dust_integrate_pipeline: wgpu::ComputePipeline,
    soil_surface_splat_pipeline: wgpu::ComputePipeline,
    soil_surface_params_buffer: wgpu::Buffer,
    soil_surface_params_bind_group: wgpu::BindGroup,

    cube_vertex_buffer: wgpu::Buffer,
    cube_index_buffer: wgpu::Buffer,
    ground_instance_buffer: wgpu::Buffer,
    ground_instance_capacity: usize,
    mesh_buffers: Vec<MeshGpu>,

    bucket_indirect_buffer: wgpu::Buffer,
    indirect_template: Vec<DrawIndexedIndirectArgs>,
    bucket_instances_buffer: wgpu::Buffer,
    bucket_instance_capacity: usize,
    appearance_buffer: wgpu::Buffer,
    appearance_capacity: usize,
    cpu_particle_buffer: wgpu::Buffer,
    cpu_particle_capacity: usize,

    _shadow_texture: wgpu::Texture,
    shadow_view: wgpu::TextureView,
    shadow_only_bind_group: wgpu::BindGroup,

    previous_velocity_buffer: wgpu::Buffer,
    previous_velocity_capacity: usize,
    dust_particles_buffer: wgpu::Buffer,
    dust_state_buffer: wgpu::Buffer,
    soil_surface_heights_buffer: wgpu::Buffer,
    soil_surface_density_buffer: wgpu::Buffer,
    last_particle_count: Option<usize>,
    pending_reset: bool,
    frame_counter: u32,
    effect_time: f32,
    last_effect_instant: Option<Instant>,
}

impl ParticleGpuRenderer {
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        surface_format: wgpu::TextureFormat,
    ) -> Self {
        let device = device.clone();
        let queue = queue.clone();
        let gpu_materials = particle_materials_gpu();
        let lod_settings = DEFAULT_PARTICLE_LOD;
        lod_settings.validate();

        let particle_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Instanced PBR ground-particle shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/particle.wgsl").into()),
        });
        let cull_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Particle culling and LOD shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/particle_cull.wgsl").into()),
        });
        let ground_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Shadowed particle-ground shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/particle_ground.wgsl").into()),
        });
        let dust_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("GPU dust simulation shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/dust.wgsl").into()),
        });
        let dust_render_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("GPU dust billboard shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/dust_render.wgsl").into()),
        });
        let soil_surface_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Continuous visual soil-surface shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/soil_surface.wgsl").into()),
        });
        let soil_surface_compute_shader =
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("Visual soil-surface splat shader"),
                source: wgpu::ShaderSource::Wgsl(
                    include_str!("shaders/soil_surface_compute.wgsl").into(),
                ),
            });

        let frame_layout = bind_group_layout(
            &device,
            "Particle frame layout",
            &[uniform_entry(
                0,
                wgpu::ShaderStages::VERTEX_FRAGMENT | wgpu::ShaderStages::COMPUTE,
                size_of::<ParticleFrameUniform>() as u64,
            )],
        );
        let particle_layout = bind_group_layout(
            &device,
            "Particle storage layout",
            &[
                storage_entry(0, wgpu::ShaderStages::VERTEX, true),
                storage_entry(1, wgpu::ShaderStages::VERTEX, true),
            ],
        );
        let shadow_layout = bind_group_layout(
            &device,
            "Shadow sampling layout",
            &[
                shadow_texture_entry(0, wgpu::ShaderStages::FRAGMENT),
                shadow_sampler_entry(1, wgpu::ShaderStages::FRAGMENT),
            ],
        );
        let cull_layout = bind_group_layout(
            &device,
            "Particle culling layout",
            &[
                storage_entry(0, wgpu::ShaderStages::COMPUTE, true),
                storage_entry(1, wgpu::ShaderStages::COMPUTE, true),
                storage_entry(2, wgpu::ShaderStages::COMPUTE, false),
                storage_entry(3, wgpu::ShaderStages::COMPUTE, false),
            ],
        );
        let dust_emit_layout = bind_group_layout(
            &device,
            "Dust emission layout",
            &[
                storage_entry(0, wgpu::ShaderStages::COMPUTE, true),
                storage_entry(1, wgpu::ShaderStages::COMPUTE, false),
                storage_entry(2, wgpu::ShaderStages::COMPUTE, false),
                storage_entry(3, wgpu::ShaderStages::COMPUTE, false),
            ],
        );
        let dust_integrate_layout = bind_group_layout(
            &device,
            "Dust integration layout",
            &[storage_entry(3, wgpu::ShaderStages::COMPUTE, false)],
        );
        let dust_draw_layout = bind_group_layout(
            &device,
            "Dust draw layout",
            &[storage_entry(0, wgpu::ShaderStages::VERTEX, true)],
        );
        let scene_depth_layout = bind_group_layout(
            &device,
            "Scene depth sampling layout",
            &[shadow_texture_entry(0, wgpu::ShaderStages::FRAGMENT)],
        );
        let soil_surface_params_layout = bind_group_layout(
            &device,
            "Soil surface params layout",
            &[uniform_entry(
                0,
                wgpu::ShaderStages::COMPUTE,
                size_of::<SoilSurfaceParams>() as u64,
            )],
        );
        let soil_surface_compute_storage_layout = bind_group_layout(
            &device,
            "Soil surface splat storage layout",
            &[
                storage_entry(0, wgpu::ShaderStages::COMPUTE, true),
                storage_entry(1, wgpu::ShaderStages::COMPUTE, false),
                storage_entry(2, wgpu::ShaderStages::COMPUTE, false),
            ],
        );
        let soil_surface_draw_layout = bind_group_layout(
            &device,
            "Soil surface draw storage layout",
            &[
                storage_entry(0, wgpu::ShaderStages::VERTEX, true),
                storage_entry(1, wgpu::ShaderStages::VERTEX, true),
            ],
        );

        let particle_pipeline_layout = pipeline_layout(
            &device,
            "Particle PBR pipeline layout",
            &[&frame_layout, &particle_layout, &shadow_layout],
        );
        let shadow_pipeline_layout = pipeline_layout(
            &device,
            "Particle shadow pipeline layout",
            &[&frame_layout, &particle_layout],
        );
        let ground_pipeline_layout = pipeline_layout(
            &device,
            "Particle ground pipeline layout",
            &[&frame_layout, &shadow_layout],
        );
        let cull_pipeline_layout = pipeline_layout(
            &device,
            "Particle culling pipeline layout",
            &[&frame_layout, &cull_layout],
        );
        let dust_emit_pipeline_layout = pipeline_layout(
            &device,
            "Dust emission pipeline layout",
            &[&frame_layout, &dust_emit_layout],
        );
        let dust_integrate_pipeline_layout = pipeline_layout(
            &device,
            "Dust integration pipeline layout",
            &[&frame_layout, &dust_integrate_layout],
        );
        let dust_draw_pipeline_layout = pipeline_layout(
            &device,
            "Dust draw pipeline layout",
            &[&frame_layout, &dust_draw_layout, &scene_depth_layout],
        );
        let soil_surface_pipeline_layout = pipeline_layout(
            &device,
            "Continuous visual soil-surface pipeline layout",
            &[&frame_layout, &soil_surface_draw_layout, &shadow_layout],
        );
        let soil_surface_splat_pipeline_layout = pipeline_layout(
            &device,
            "Soil surface splat pipeline layout",
            &[
                &soil_surface_params_layout,
                &soil_surface_compute_storage_layout,
            ],
        );

        let opaque_target = [Some(wgpu::ColorTargetState {
            format: surface_format,
            blend: None,
            write_mask: wgpu::ColorWrites::ALL,
        })];
        let dust_target = [Some(wgpu::ColorTargetState {
            format: surface_format,
            blend: Some(wgpu::BlendState::ALPHA_BLENDING),
            write_mask: wgpu::ColorWrites::ALL,
        })];

        let particle_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Instanced PBR particle pipeline"),
            layout: Some(&particle_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &particle_shader,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[mesh_vertex_layout(), bucket_index_layout()],
            },
            primitive: primitive_state(Some(wgpu::Face::Back)),
            depth_stencil: Some(depth_stencil_state(
                true,
                wgpu::CompareFunction::Less,
                wgpu::DepthBiasState::default(),
            )),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &particle_shader,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &opaque_target,
            }),
            multiview: None,
            cache: None,
        });

        let ground_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Shadowed particle ground pipeline"),
            layout: Some(&ground_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &ground_shader,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[mesh_vertex_layout(), ground_instance_layout()],
            },
            primitive: primitive_state(Some(wgpu::Face::Back)),
            depth_stencil: Some(depth_stencil_state(
                true,
                wgpu::CompareFunction::Less,
                wgpu::DepthBiasState::default(),
            )),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &ground_shader,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &opaque_target,
            }),
            multiview: None,
            cache: None,
        });

        let soil_surface_pipeline =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("Continuous visual soil-surface pipeline"),
                layout: Some(&soil_surface_pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &soil_surface_shader,
                    entry_point: Some("vs_main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[],
                },
                primitive: primitive_state(Some(wgpu::Face::Back)),
                depth_stencil: Some(depth_stencil_state(
                    true,
                    wgpu::CompareFunction::Less,
                    wgpu::DepthBiasState::default(),
                )),
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &soil_surface_shader,
                    entry_point: Some("fs_main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &opaque_target,
                }),
                multiview: None,
                cache: None,
            });

        let shadow_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Particle shadow-map pipeline"),
            layout: Some(&shadow_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &particle_shader,
                entry_point: Some("vs_shadow"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[mesh_vertex_layout(), bucket_index_layout()],
            },
            primitive: primitive_state(Some(wgpu::Face::Back)),
            depth_stencil: Some(depth_stencil_state(
                true,
                wgpu::CompareFunction::Less,
                wgpu::DepthBiasState {
                    constant: 2,
                    slope_scale: 1.5,
                    clamp: 0.0,
                },
            )),
            multisample: wgpu::MultisampleState::default(),
            fragment: None,
            multiview: None,
            cache: None,
        });

        let dust_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Soft dust billboard pipeline"),
            layout: Some(&dust_draw_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &dust_render_shader,
                entry_point: Some("vs_dust"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            primitive: primitive_state(None),
            depth_stencil: Some(depth_stencil_state(
                false,
                wgpu::CompareFunction::LessEqual,
                wgpu::DepthBiasState::default(),
            )),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &dust_render_shader,
                entry_point: Some("fs_dust"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &dust_target,
            }),
            multiview: None,
            cache: None,
        });

        let cull_pipeline = compute_pipeline(
            &device,
            "Particle culling and LOD compute pipeline",
            &cull_pipeline_layout,
            &cull_shader,
            "cull_particles",
        );
        let dust_emit_pipeline = compute_pipeline(
            &device,
            "Dust emission compute pipeline",
            &dust_emit_pipeline_layout,
            &dust_shader,
            "emit_dust",
        );
        let dust_integrate_pipeline = compute_pipeline(
            &device,
            "Dust integration compute pipeline",
            &dust_integrate_pipeline_layout,
            &dust_shader,
            "integrate_dust",
        );
        let soil_surface_splat_pipeline = compute_pipeline(
            &device,
            "Soil surface splat compute pipeline",
            &soil_surface_splat_pipeline_layout,
            &soil_surface_compute_shader,
            "splat_surface",
        );

        let frame_uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Particle frame uniforms"),
            contents: bytemuck::bytes_of(&ParticleFrameUniform::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let frame_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Particle frame bind group"),
            layout: &frame_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: frame_uniform_buffer.as_entire_binding(),
            }],
        });

        let (cube_vertices, cube_indices) = crate::cube::cube_geometry();
        let cube_vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Particle ground cube vertices"),
            contents: bytemuck::cast_slice(&cube_vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let cube_index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Particle ground cube indices"),
            contents: bytemuck::cast_slice(&cube_indices),
            usage: wgpu::BufferUsages::INDEX,
        });

        let mut mesh_buffers = Vec::with_capacity(PARTICLE_BUCKET_COUNT);
        for lod in 0..PARTICLE_LOD_COUNT as u32 {
            for family in 0..PARTICLE_MESH_FAMILY_COUNT as u32 {
                let (vertices, indices) = if family == 0 {
                    let (longitudes, latitudes) = SPHERE_LOD_SEGMENTS[lod as usize];
                    sphere_geometry_with(longitudes, latitudes)
                } else {
                    rock_geometry((PARTICLE_LOD_COUNT as u32 - 1) - lod)
                };
                mesh_buffers.push(create_mesh(
                    &device,
                    if family == 0 {
                        "Smooth particle LOD mesh"
                    } else {
                        "Faceted rock particle LOD mesh"
                    },
                    &vertices,
                    &indices,
                ));
            }
        }

        let indirect_template: Vec<DrawIndexedIndirectArgs> = mesh_buffers
            .iter()
            .map(|mesh| DrawIndexedIndirectArgs {
                index_count: mesh.index_count,
                instance_count: 0,
                first_index: 0,
                base_vertex: 0,
                first_instance: 0,
            })
            .collect();
        let bucket_indirect_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Particle indirect draw buckets"),
            contents: bytemuck::cast_slice(&indirect_template),
            usage: wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST,
        });

        let bucket_instances_buffer = create_dynamic_buffer(
            &device,
            "Particle LOD bucket instance indices",
            INITIAL_BUCKET_INSTANCE_CAPACITY * PARTICLE_BUCKET_COUNT,
            size_of::<u32>() as u64,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        );

        let appearance_buffer = create_appearance_buffer(&device, INITIAL_APPEARANCE_CAPACITY);
        let cpu_particle_buffer = create_dynamic_buffer(
            &device,
            "CPU DEM render particle storage",
            INITIAL_CPU_PARTICLE_CAPACITY,
            size_of::<Particle>() as u64,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );

        let shadow_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Particle directional shadow map"),
            size: wgpu::Extent3d {
                width: SHADOW_MAP_SIZE,
                height: SHADOW_MAP_SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let shadow_view = shadow_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Particle shadow comparison sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            mipmap_filter: wgpu::FilterMode::Nearest,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });
        let shadow_only_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Particle shadow sampling bind group"),
            layout: &shadow_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&shadow_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&shadow_sampler),
                },
            ],
        });

        let ground_instance_buffer =
            create_ground_instance_buffer(&device, INITIAL_GROUND_INSTANCE_CAPACITY);

        let previous_velocity_buffer = create_zero_buffer(
            &device,
            "Particle previous-frame velocity buffer",
            INITIAL_PREVIOUS_VELOCITY_CAPACITY * size_of::<[f32; 4]>(),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let dust_particles_buffer = create_zero_buffer(
            &device,
            "Renderer dust billboards",
            DUST_CAPACITY * size_of::<DustParticleGpu>(),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let dust_state_buffer = create_zero_buffer(
            &device,
            "Renderer dust emission state",
            size_of::<[u32; 4]>(),
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
        );
        let soil_surface_cells = SOIL_SURFACE_GRID_SIZE * SOIL_SURFACE_GRID_SIZE;
        let soil_surface_heights_buffer = create_zero_buffer(
            &device,
            "Visual soil-surface height columns",
            soil_surface_cells as usize * size_of::<u32>(),
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
        );
        let soil_surface_density_buffer = create_zero_buffer(
            &device,
            "Visual soil-surface column occupancy",
            soil_surface_cells as usize * size_of::<u32>(),
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
        );
        let soil_surface_params = SoilSurfaceParams {
            grid: [
                SOIL_SURFACE_HALF_EXTENT,
                SOIL_SURFACE_CELL_SIZE,
                SOIL_SURFACE_CELL_SIZE.recip(),
                SOIL_SURFACE_SPLAT_RADIUS,
            ],
            surface: [SOIL_SURFACE_TOP_FRACTION, 0.0, SOIL_SURFACE_MAX_SPEED, 0.0],
        };
        let soil_surface_params_buffer =
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Visual soil-surface splat params"),
                contents: bytemuck::bytes_of(&soil_surface_params),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
        let soil_surface_params_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Soil surface params bind group"),
            layout: &soil_surface_params_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: soil_surface_params_buffer.as_entire_binding(),
            }],
        });
        let soil_surface_draw_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Soil surface draw bind group"),
            layout: &soil_surface_draw_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: soil_surface_heights_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: soil_surface_density_buffer.as_entire_binding(),
                },
            ],
        });

        Self {
            device,
            queue,
            gpu_materials,
            lod_settings,
            frame_uniform_buffer,
            frame_bind_group,
            particle_bind_group_layout: particle_layout,
            cull_bind_group_layout: cull_layout,
            dust_emit_bind_group_layout: dust_emit_layout,
            dust_integrate_bind_group_layout: dust_integrate_layout,
            dust_draw_bind_group_layout: dust_draw_layout,
            scene_depth_bind_group_layout: scene_depth_layout,
            soil_surface_compute_bind_group_layout: soil_surface_compute_storage_layout,
            soil_surface_draw_bind_group,
            particle_pipeline,
            ground_pipeline,
            soil_surface_pipeline,
            shadow_pipeline,
            dust_pipeline,
            cull_pipeline,
            dust_emit_pipeline,
            dust_integrate_pipeline,
            soil_surface_splat_pipeline,
            soil_surface_params_buffer,
            soil_surface_params_bind_group,
            cube_vertex_buffer,
            cube_index_buffer,
            ground_instance_buffer,
            ground_instance_capacity: INITIAL_GROUND_INSTANCE_CAPACITY,
            mesh_buffers,
            bucket_indirect_buffer,
            indirect_template,
            bucket_instances_buffer,
            bucket_instance_capacity: INITIAL_BUCKET_INSTANCE_CAPACITY,
            appearance_buffer,
            appearance_capacity: INITIAL_APPEARANCE_CAPACITY,
            cpu_particle_buffer,
            cpu_particle_capacity: INITIAL_CPU_PARTICLE_CAPACITY,
            _shadow_texture: shadow_texture,
            shadow_view,
            shadow_only_bind_group,
            previous_velocity_buffer,
            previous_velocity_capacity: INITIAL_PREVIOUS_VELOCITY_CAPACITY,
            dust_particles_buffer,
            dust_state_buffer,
            soil_surface_heights_buffer,
            soil_surface_density_buffer,
            last_particle_count: None,
            pending_reset: true,
            frame_counter: 0,
            effect_time: 0.0,
            last_effect_instant: None,
        }
    }

    /// Discards transient dust and previous-velocity history. The app calls this whenever a
    /// new particle world is created, so a restart never inherits puffs from the old pile.
    pub fn reset_effects(&mut self) {
        self.pending_reset = true;
        self.last_effect_instant = None;
    }

    /// Records all particle-scene compute and render passes. HUD rendering and presentation
    /// remain the caller's responsibility.
    #[allow(clippy::too_many_arguments)]
    pub fn render_world(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        source: ParticleRenderSource<'_>,
        boxes: &[RenderBox],
        target_view: &wgpu::TextureView,
        depth_texture: &wgpu::Texture,
        depth_view: &wgpu::TextureView,
        depth_copy_texture: &wgpu::Texture,
        depth_copy_view: &wgpu::TextureView,
        width: u32,
        height: u32,
        aspect_ratio: f32,
        clear_color: wgpu::Color,
    ) {
        let (particle_buffer, particle_count) = match source {
            ParticleRenderSource::Cpu(particles) => {
                if !particles.is_empty() {
                    self.ensure_cpu_particle_capacity(particles.len());
                    self.queue.write_buffer(
                        &self.cpu_particle_buffer,
                        0,
                        bytemuck::cast_slice(particles),
                    );
                }
                (self.cpu_particle_buffer.clone(), particles.len())
            }
            ParticleRenderSource::Gpu { buffer, count } => (buffer.clone(), count as usize),
        };

        if particle_count > 0 {
            self.ensure_appearance_capacity(particle_count);
            self.ensure_bucket_instance_capacity(particle_count);
            self.ensure_previous_velocity_capacity(particle_count);
        }
        if self.last_particle_count != Some(particle_count) {
            self.last_particle_count = Some(particle_count);
            self.reset_effects();
        }
        let resetting = self.pending_reset;
        if resetting {
            self.pending_reset = false;
            self.frame_counter = 0;
            self.effect_time = 0.0;
            self.last_effect_instant = None;
        }

        let now = Instant::now();
        let delta_seconds = self
            .last_effect_instant
            .map(|last| {
                now.duration_since(last)
                    .as_secs_f32()
                    .clamp(0.0, MAX_EFFECT_FRAME_SECONDS)
            })
            .unwrap_or(0.0);
        self.last_effect_instant = Some(now);

        let frame = self.build_frame_uniform(
            width.max(1),
            height.max(1),
            aspect_ratio,
            delta_seconds,
            particle_count as u32,
        );
        self.queue
            .write_buffer(&self.frame_uniform_buffer, 0, bytemuck::bytes_of(&frame));
        let soil_surface_params = SoilSurfaceParams {
            grid: [
                SOIL_SURFACE_HALF_EXTENT,
                SOIL_SURFACE_CELL_SIZE,
                SOIL_SURFACE_CELL_SIZE.recip(),
                SOIL_SURFACE_SPLAT_RADIUS,
            ],
            surface: [
                SOIL_SURFACE_TOP_FRACTION,
                particle_count as f32,
                SOIL_SURFACE_MAX_SPEED,
                if soil_surface_ready(self.effect_time) {
                    1.0
                } else {
                    0.0
                },
            ],
        };
        self.queue.write_buffer(
            &self.soil_surface_params_buffer,
            0,
            bytemuck::bytes_of(&soil_surface_params),
        );
        self.queue.write_buffer(
            &self.bucket_indirect_buffer,
            0,
            bytemuck::cast_slice(&self.indirect_template),
        );

        let instances = box_instances(boxes);
        let ground_instance_count = instances.len();
        if ground_instance_count > 0 {
            self.ensure_ground_instance_capacity(ground_instance_count);
            self.queue.write_buffer(
                &self.ground_instance_buffer,
                0,
                bytemuck::cast_slice(&instances),
            );
        }

        // All renderer-side bind groups are rebuilt each frame; this keeps the render path
        // independent of which DEM backend supplies the read-only particle storage buffer.
        let particle_bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Particle storage bind group"),
            layout: &self.particle_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: particle_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.appearance_buffer.as_entire_binding(),
                },
            ],
        });
        let soil_surface_compute_bind_group =
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Soil surface splat storage bind group"),
                layout: &self.soil_surface_compute_bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: particle_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.soil_surface_heights_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.soil_surface_density_buffer.as_entire_binding(),
                    },
                ],
            });
        let cull_bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Particle culling bind group"),
            layout: &self.cull_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: particle_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.appearance_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.bucket_instances_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.bucket_indirect_buffer.as_entire_binding(),
                },
            ],
        });
        let dust_emit_bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Dust emission bind group"),
            layout: &self.dust_emit_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: particle_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.previous_velocity_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.dust_state_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.dust_particles_buffer.as_entire_binding(),
                },
            ],
        });
        let dust_integrate_bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Dust integration bind group"),
            layout: &self.dust_integrate_bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 3,
                resource: self.dust_particles_buffer.as_entire_binding(),
            }],
        });
        let dust_draw_bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Dust billboard bind group"),
            layout: &self.dust_draw_bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: self.dust_particles_buffer.as_entire_binding(),
            }],
        });
        let scene_depth_bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Copied opaque depth bind group"),
            layout: &self.scene_depth_bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(depth_copy_view),
            }],
        });

        if resetting {
            encoder.clear_buffer(&self.dust_state_buffer, 0, None);
            encoder.clear_buffer(&self.dust_particles_buffer, 0, None);
            encoder.clear_buffer(&self.previous_velocity_buffer, 0, None);
        }
        // The ring cursor survives between frames; only the per-frame emission budget resets.
        encoder.clear_buffer(&self.dust_state_buffer, 0, Some(size_of::<u32>() as u64));
        encoder.clear_buffer(&self.soil_surface_heights_buffer, 0, None);
        encoder.clear_buffer(&self.soil_surface_density_buffer, 0, None);

        if particle_count > 0 {
            let mut compute = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Particle dust and LOD compute pass"),
                timestamp_writes: None,
            });
            if delta_seconds > 0.0 {
                compute.set_pipeline(&self.dust_integrate_pipeline);
                compute.set_bind_group(0, &self.frame_bind_group, &[]);
                compute.set_bind_group(1, &dust_integrate_bind_group, &[]);
                compute.dispatch_workgroups(
                    (DUST_CAPACITY as u32).div_ceil(DUST_WORKGROUP_SIZE),
                    1,
                    1,
                );
            }
            let particle_workgroups = (particle_count as u32).div_ceil(CULL_WORKGROUP_SIZE);
            compute.set_pipeline(&self.dust_emit_pipeline);
            compute.set_bind_group(0, &self.frame_bind_group, &[]);
            compute.set_bind_group(1, &dust_emit_bind_group, &[]);
            compute.dispatch_workgroups(particle_workgroups, 1, 1);
            compute.set_pipeline(&self.cull_pipeline);
            compute.set_bind_group(0, &self.frame_bind_group, &[]);
            compute.set_bind_group(1, &cull_bind_group, &[]);
            compute.dispatch_workgroups(particle_workgroups, 1, 1);
            compute.set_pipeline(&self.soil_surface_splat_pipeline);
            compute.set_bind_group(0, &self.soil_surface_params_bind_group, &[]);
            compute.set_bind_group(1, &soil_surface_compute_bind_group, &[]);
            compute.dispatch_workgroups(particle_workgroups, 1, 1);
        }

        // Directional shadow map: every visible particle LOD (smooth and faceted) casts.
        {
            let mut shadow_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Particle shadow map pass"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.shadow_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            if particle_count > 0 {
                shadow_pass.set_pipeline(&self.shadow_pipeline);
                shadow_pass.set_bind_group(0, &self.frame_bind_group, &[]);
                shadow_pass.set_bind_group(1, &particle_bind_group, &[]);
                for (bucket, mesh) in self.mesh_buffers.iter().enumerate() {
                    shadow_pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
                    shadow_pass.set_vertex_buffer(
                        1,
                        bucket_instance_slice(
                            &self.bucket_instances_buffer,
                            bucket,
                            particle_count,
                        ),
                    );
                    shadow_pass
                        .set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint16);
                    shadow_pass.draw_indexed_indirect(
                        &self.bucket_indirect_buffer,
                        (bucket * size_of::<DrawIndexedIndirectArgs>()) as u64,
                    );
                }
            }
        }

        // Opaque world: shadow-receiving ground first, then instanced PBR particles. The depth
        // attachment is stored because dust performs a soft-intersection depth fade.
        {
            let mut world_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Particle opaque world pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(clear_color),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });

            if ground_instance_count > 0 {
                world_pass.set_pipeline(&self.ground_pipeline);
                world_pass.set_bind_group(0, &self.frame_bind_group, &[]);
                world_pass.set_bind_group(1, &self.shadow_only_bind_group, &[]);
                world_pass.set_vertex_buffer(0, self.cube_vertex_buffer.slice(..));
                world_pass.set_vertex_buffer(1, self.ground_instance_buffer.slice(..));
                world_pass
                    .set_index_buffer(self.cube_index_buffer.slice(..), wgpu::IndexFormat::Uint16);
                world_pass.draw_indexed(0..INDEX_COUNT, 0, 0..ground_instance_count as u32);
            }

            // A coarse renderer-owned soil skin fills the crevices between settled grains.
            // It is purely visual and never feeds back into DEM contacts or sleep.
            if particle_count > 0 {
                world_pass.set_pipeline(&self.soil_surface_pipeline);
                world_pass.set_bind_group(0, &self.frame_bind_group, &[]);
                world_pass.set_bind_group(1, &self.soil_surface_draw_bind_group, &[]);
                world_pass.set_bind_group(2, &self.shadow_only_bind_group, &[]);
                world_pass.draw(0..SOIL_SURFACE_VERTEX_COUNT, 0..1);
            }

            if particle_count > 0 {
                world_pass.set_pipeline(&self.particle_pipeline);
                world_pass.set_bind_group(0, &self.frame_bind_group, &[]);
                world_pass.set_bind_group(1, &particle_bind_group, &[]);
                world_pass.set_bind_group(2, &self.shadow_only_bind_group, &[]);
                for (bucket, mesh) in self.mesh_buffers.iter().enumerate() {
                    world_pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
                    world_pass.set_vertex_buffer(
                        1,
                        bucket_instance_slice(
                            &self.bucket_instances_buffer,
                            bucket,
                            particle_count,
                        ),
                    );
                    world_pass
                        .set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint16);
                    world_pass.draw_indexed_indirect(
                        &self.bucket_indirect_buffer,
                        (bucket * size_of::<DrawIndexedIndirectArgs>()) as u64,
                    );
                }
            }
        }

        // Depth32Float copies require the complete subresource. The copied depth is sampled
        // only by the dust fragment shader, while the original remains the depth attachment.
        encoder.copy_texture_to_texture(
            wgpu::TexelCopyTextureInfo {
                texture: depth_texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyTextureInfo {
                texture: depth_copy_texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::Extent3d {
                width: width.max(1),
                height: height.max(1),
                depth_or_array_layers: 1,
            },
        );

        {
            let mut dust_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Particle dust billboard pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            dust_pass.set_pipeline(&self.dust_pipeline);
            dust_pass.set_bind_group(0, &self.frame_bind_group, &[]);
            dust_pass.set_bind_group(1, &dust_draw_bind_group, &[]);
            dust_pass.set_bind_group(2, &scene_depth_bind_group, &[]);
            dust_pass.draw(0..6, 0..DUST_CAPACITY as u32);
        }

        self.frame_counter = self.frame_counter.wrapping_add(1);
        self.effect_time += delta_seconds;
    }

    fn build_frame_uniform(
        &self,
        width: u32,
        height: u32,
        aspect_ratio: f32,
        delta_seconds: f32,
        particle_count: u32,
    ) -> ParticleFrameUniform {
        let projection = Mat4::perspective_rh(VERTICAL_FOV_RADIANS, aspect_ratio, Z_NEAR, Z_FAR);
        let view = Mat4::look_at_rh(PARTICLE_CAMERA_EYE, PARTICLE_CAMERA_TARGET, CAMERA_UP);
        let view_proj = projection * view;

        let forward = (PARTICLE_CAMERA_TARGET - PARTICLE_CAMERA_EYE).normalized();
        let camera_right = forward.cross(CAMERA_UP).normalized();
        let camera_up = camera_right.cross(forward).normalized();

        let light_direction = LIGHT_DIRECTION.normalized();
        let shadow_target = Vec3::new(0.0, SHADOW_TARGET_Y, 0.0);
        let shadow_eye = shadow_target + light_direction * SHADOW_DISTANCE;
        let shadow_view = Mat4::look_at_rh(shadow_eye, shadow_target, CAMERA_UP);
        let shadow_projection = Mat4::orthographic_rh(
            -SHADOW_HALF_EXTENT,
            SHADOW_HALF_EXTENT,
            -SHADOW_HALF_EXTENT,
            SHADOW_HALF_EXTENT,
            SHADOW_NEAR,
            SHADOW_FAR,
        );
        let shadow_view_proj = shadow_projection * shadow_view;

        let pixels_per_radian = projection.to_cols_array()[1][1] * height as f32 * 0.5;
        ParticleFrameUniform {
            view_proj: view_proj.to_cols_array(),
            shadow_view_proj: shadow_view_proj.to_cols_array(),
            camera_position: [
                PARTICLE_CAMERA_EYE.x,
                PARTICLE_CAMERA_EYE.y,
                PARTICLE_CAMERA_EYE.z,
                self.effect_time,
            ],
            camera_right: [
                camera_right.x,
                camera_right.y,
                camera_right.z,
                delta_seconds,
            ],
            camera_up: [
                camera_up.x,
                camera_up.y,
                camera_up.z,
                self.frame_counter as f32,
            ],
            light_direction: [
                light_direction.x,
                light_direction.y,
                light_direction.z,
                LIGHT_INTENSITY,
            ],
            light_color: [1.0, 1.0, 1.0, LIGHT_AMBIENT],
            viewport: [
                width as f32,
                height as f32,
                (width as f32).recip(),
                (height as f32).recip(),
            ],
            lod: [
                self.lod_settings.near_radius_px,
                self.lod_settings.mid_radius_px,
                self.lod_settings.cull_radius_px,
                pixels_per_radian,
            ],
            counts: [
                particle_count as f32,
                MAX_DUST_EMISSIONS_PER_FRAME as f32,
                DUST_CAPACITY as f32,
                0.0,
            ],
            projection: [Z_NEAR, Z_FAR, SOFT_DEPTH_FADE, SHADOW_DEPTH_BIAS],
            materials: self.gpu_materials,
        }
    }

    fn ensure_cpu_particle_capacity(&mut self, required: usize) {
        if required <= self.cpu_particle_capacity {
            return;
        }
        let new_capacity = required
            .next_power_of_two()
            .max(INITIAL_CPU_PARTICLE_CAPACITY);
        self.cpu_particle_buffer = create_dynamic_buffer(
            &self.device,
            "CPU DEM render particle storage",
            new_capacity,
            size_of::<Particle>() as u64,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        self.cpu_particle_capacity = new_capacity;
    }

    fn ensure_appearance_capacity(&mut self, required: usize) {
        if required <= self.appearance_capacity {
            return;
        }
        let new_capacity = required
            .next_power_of_two()
            .max(INITIAL_APPEARANCE_CAPACITY);
        self.appearance_buffer = create_appearance_buffer(&self.device, new_capacity);
        self.appearance_capacity = new_capacity;
    }

    fn ensure_bucket_instance_capacity(&mut self, required: usize) {
        if required <= self.bucket_instance_capacity {
            return;
        }
        let new_capacity = required
            .next_power_of_two()
            .max(INITIAL_BUCKET_INSTANCE_CAPACITY);
        self.bucket_instances_buffer = create_dynamic_buffer(
            &self.device,
            "Particle LOD bucket instance indices",
            new_capacity * PARTICLE_BUCKET_COUNT,
            size_of::<u32>() as u64,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        );
        self.bucket_instance_capacity = new_capacity;
    }

    fn ensure_previous_velocity_capacity(&mut self, required: usize) {
        if required <= self.previous_velocity_capacity {
            return;
        }
        let new_capacity = required
            .next_power_of_two()
            .max(INITIAL_PREVIOUS_VELOCITY_CAPACITY);
        self.previous_velocity_buffer = create_zero_buffer(
            &self.device,
            "Particle previous-frame velocity buffer",
            new_capacity * size_of::<[f32; 4]>(),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        self.previous_velocity_capacity = new_capacity;
    }

    fn ensure_ground_instance_capacity(&mut self, required: usize) {
        if required <= self.ground_instance_capacity {
            return;
        }
        let new_capacity = required
            .next_power_of_two()
            .max(INITIAL_GROUND_INSTANCE_CAPACITY);
        self.ground_instance_buffer = create_ground_instance_buffer(&self.device, new_capacity);
        self.ground_instance_capacity = new_capacity;
    }
}

const _: () = {
    // Keep bucket order explicit for the indirect-draw offsets above.
    assert!(PARTICLE_MESH_FAMILY_COUNT == 2);
    assert!(PARTICLE_BUCKET_COUNT == PARTICLE_LOD_COUNT * PARTICLE_MESH_FAMILY_COUNT);
};

fn bucket_instance_slice(
    buffer: &wgpu::Buffer,
    bucket: usize,
    particle_count: usize,
) -> wgpu::BufferSlice<'_> {
    if particle_count == 0 {
        return buffer.slice(0..size_of::<u32>() as u64);
    }
    let bucket_bytes = (particle_count * size_of::<u32>()) as u64;
    let start = bucket as u64 * bucket_bytes;
    buffer.slice(start..start + bucket_bytes)
}

fn create_mesh(
    device: &wgpu::Device,
    label: &str,
    vertices: &[CubeVertex],
    indices: &[u16],
) -> MeshGpu {
    let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::cast_slice(vertices),
        usage: wgpu::BufferUsages::VERTEX,
    });
    let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::cast_slice(indices),
        usage: wgpu::BufferUsages::INDEX,
    });
    MeshGpu {
        vertex_buffer,
        index_buffer,
        index_count: u32::try_from(indices.len()).expect("mesh index count must fit u32"),
    }
}

fn create_appearance_buffer(device: &wgpu::Device, capacity: usize) -> wgpu::Buffer {
    let appearances: Vec<ParticleAppearance> =
        (0..capacity as u32).map(appearance_for_particle).collect();
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("Particle appearance records"),
        contents: bytemuck::cast_slice(&appearances),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
    })
}

fn create_dynamic_buffer(
    device: &wgpu::Device,
    label: &str,
    element_count: usize,
    element_size: u64,
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: (element_count as u64) * element_size,
        usage,
        mapped_at_creation: false,
    })
}

fn create_ground_instance_buffer(device: &wgpu::Device, capacity: usize) -> wgpu::Buffer {
    create_dynamic_buffer(
        device,
        "Particle ground instance buffer",
        capacity,
        size_of::<InstanceRaw>() as u64,
        wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
    )
}

fn create_zero_buffer(
    device: &wgpu::Device,
    label: &str,
    byte_len: usize,
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    let zeros = vec![0_u8; byte_len];
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: &zeros,
        usage,
    })
}

fn bind_group_layout(
    device: &wgpu::Device,
    label: &str,
    entries: &[wgpu::BindGroupLayoutEntry],
) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries,
    })
}

fn pipeline_layout(
    device: &wgpu::Device,
    label: &str,
    layouts: &[&wgpu::BindGroupLayout],
) -> wgpu::PipelineLayout {
    device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: layouts,
        push_constant_ranges: &[],
    })
}

fn uniform_entry(
    binding: u32,
    visibility: wgpu::ShaderStages,
    size: u64,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: NonZeroU64::new(size),
        },
        count: None,
    }
}

fn storage_entry(
    binding: u32,
    visibility: wgpu::ShaderStages,
    read_only: bool,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn shadow_texture_entry(
    binding: u32,
    visibility: wgpu::ShaderStages,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Depth,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn shadow_sampler_entry(
    binding: u32,
    visibility: wgpu::ShaderStages,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
        count: None,
    }
}

fn compute_pipeline(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    entry_point: &str,
) -> wgpu::ComputePipeline {
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        module,
        entry_point: Some(entry_point),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    })
}

fn primitive_state(cull_mode: Option<wgpu::Face>) -> wgpu::PrimitiveState {
    wgpu::PrimitiveState {
        topology: wgpu::PrimitiveTopology::TriangleList,
        strip_index_format: None,
        front_face: wgpu::FrontFace::Ccw,
        cull_mode,
        unclipped_depth: false,
        polygon_mode: wgpu::PolygonMode::Fill,
        conservative: false,
    }
}

fn depth_stencil_state(
    depth_write_enabled: bool,
    depth_compare: wgpu::CompareFunction,
    bias: wgpu::DepthBiasState,
) -> wgpu::DepthStencilState {
    wgpu::DepthStencilState {
        format: DEPTH_FORMAT,
        depth_write_enabled,
        depth_compare,
        stencil: wgpu::StencilState::default(),
        bias,
    }
}

fn mesh_vertex_layout() -> wgpu::VertexBufferLayout<'static> {
    wgpu::VertexBufferLayout {
        array_stride: size_of::<CubeVertex>() as u64,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &CUBE_VERTEX_ATTRIBUTES,
    }
}

fn bucket_index_layout() -> wgpu::VertexBufferLayout<'static> {
    wgpu::VertexBufferLayout {
        array_stride: size_of::<u32>() as u64,
        step_mode: wgpu::VertexStepMode::Instance,
        attributes: &BUCKET_INDEX_ATTRIBUTES,
    }
}

fn ground_instance_layout() -> wgpu::VertexBufferLayout<'static> {
    wgpu::VertexBufferLayout {
        array_stride: size_of::<InstanceRaw>() as u64,
        step_mode: wgpu::VertexStepMode::Instance,
        attributes: &INSTANCE_ATTRIBUTES,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn soil_surface_waits_for_the_short_settle_delay() {
        assert!(!soil_surface_ready(0.0));
        assert!(!soil_surface_ready(SOIL_SURFACE_SETTLE_SECONDS - 0.01));
        assert!(soil_surface_ready(SOIL_SURFACE_SETTLE_SECONDS));
        const {
            assert!(
                SOIL_SURFACE_SETTLE_SECONDS <= 1.5,
                "the soil skin should appear soon after impact, not after a multi-second pause"
            );
        }
    }

    fn test_device() -> Option<(wgpu::Device, wgpu::Queue)> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::from_env_or_default());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: None,
        }))
        .ok()?;
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("SIMP Engine visual-surface test device"),
            required_features: wgpu::Features::empty(),
            required_limits: simp_particles::gpu::compute_device_limits(&adapter),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        }))
        .ok()
    }

    fn read_u32(device: &wgpu::Device, queue: &wgpu::Queue, source: &wgpu::Buffer) -> Vec<u32> {
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Visual soil-surface test readback"),
            size: source.size(),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        encoder.copy_buffer_to_buffer(source, 0, &staging, 0, source.size());
        queue.submit(Some(encoder.finish()));
        let slice = staging.slice(..);
        let (sender, receiver) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        device
            .poll(wgpu::PollType::Wait)
            .expect("failed to wait for visual-surface readback");
        receiver
            .recv()
            .expect("visual-surface map callback dropped")
            .expect("failed to map visual-surface buffer");
        let pixels = bytemuck::cast_slice::<u8, u32>(&slice.get_mapped_range()).to_vec();
        staging.unmap();
        pixels
    }

    #[test]
    fn visual_soil_surface_is_populated_by_slow_settled_grains() {
        let Some((device, queue)) = test_device() else {
            eprintln!("no compute adapter; skipping visual soil-surface test");
            return;
        };
        let mut renderer =
            ParticleGpuRenderer::new(&device, &queue, wgpu::TextureFormat::Bgra8UnormSrgb);
        let mut particles =
            simp_particles::pour_pile(1_024, 0.065, &simp_particles::SoilMaterial::default(), 0.0);
        // Freeze a near-floor cloud so this visual-only test does not depend on DEM timing.
        for (index, particle) in particles.iter_mut().enumerate() {
            particle.position = [
                (index % 32) as f32 * 0.105 - 1.6,
                0.065,
                (index / 32) as f32 * 0.105 - 1.6,
            ];
            particle.velocity = [0.0; 3];
        }
        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Visual soil test target"),
            size: wgpu::Extent3d {
                width: 256,
                height: 256,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Bgra8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let target_view = target.create_view(&wgpu::TextureViewDescriptor::default());
        let make_depth = |label| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: 256,
                    height: 256,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: DEPTH_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC
                    | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            })
        };
        let depth = make_depth("Visual soil test depth");
        let depth_copy = make_depth("Visual soil test depth copy");
        let depth_view = depth.create_view(&wgpu::TextureViewDescriptor::default());
        let depth_copy_view = depth_copy.create_view(&wgpu::TextureViewDescriptor::default());
        // The test renders one frozen frame without going through the reset frame first.
        renderer.last_particle_count = Some(particles.len());
        renderer.pending_reset = false;
        renderer.effect_time = SOIL_SURFACE_SETTLE_SECONDS + 0.1;
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        renderer.render_world(
            &mut encoder,
            ParticleRenderSource::Cpu(&particles),
            &[],
            &target_view,
            &depth,
            &depth_view,
            &depth_copy,
            &depth_copy_view,
            256,
            256,
            1.0,
            wgpu::Color::BLACK,
        );
        queue.submit(Some(encoder.finish()));
        device.poll(wgpu::PollType::Wait).expect("GPU wait failed");

        let density = read_u32(&device, &queue, &renderer.soil_surface_density_buffer);
        let heights = read_u32(&device, &queue, &renderer.soil_surface_heights_buffer);
        let occupied = density.iter().filter(|value| **value > 0).count();
        let visible = density.iter().filter(|value| **value >= 4).count();
        let max_height = heights
            .iter()
            .map(|bits| f32::from_bits(*bits))
            .fold(0.0_f32, f32::max);
        eprintln!(
            "visual soil surface: occupied={occupied}, dense={visible}, max_height={max_height}"
        );
        assert!(
            occupied > 1_500,
            "soil surface splat did not cover the pile"
        );
        assert!(
            visible > 500,
            "no column reached the visual visibility threshold"
        );
        assert!(max_height > 0.04, "soil surface lies below the grains");
    }
}
