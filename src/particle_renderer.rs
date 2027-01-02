//! GPU renderer for the physically simulated ground particles.
//!
//! The particle renderer only reads the DEM storage buffer. It owns the visual material
//! palette, per-particle appearance records, screen-space LOD compaction, shadows and dust.
//! Physics and rendering therefore stay independent: the DEM solver never sees a material,
//! mesh, light or dust particle, and the renderer never advances or mutates simulation state.

use crate::cube::{CubeVertex, INDEX_COUNT};
use crate::math::{Mat4, Vec3};
use crate::particle_view::ParticleDisplayMode;
use crate::particle_visuals::{
    appearance_for_particle, particle_materials_gpu, ParticleAppearance, ParticleLodSettings,
    ParticleMaterialGpu, ParticleVisualPreset, CRUMB_CAPACITY, DEFAULT_PARTICLE_LOD, DUST_CAPACITY,
    MAX_CRUMB_EMISSIONS_PER_FRAME, MAX_DUST_EMISSIONS_PER_FRAME, PARTICLE_BUCKET_COUNT,
    PARTICLE_LOD_COUNT, PARTICLE_MATERIAL_COUNT, PARTICLE_MESH_FAMILY_COUNT,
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
const SHADOW_MAP_SIZE: u32 = 1_024;
const SHADOW_HALF_EXTENT: f32 =
    crate::excavator::WORK_ZONE_HALF_EXTENT * std::f32::consts::SQRT_2 + 0.1;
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
const SOIL_SURFACE_HALF_EXTENT: f32 = crate::excavator::WORK_ZONE_HALF_EXTENT;
const SOIL_SURFACE_CELL_SIZE: f32 =
    (SOIL_SURFACE_HALF_EXTENT * 2.0) / SOIL_SURFACE_GRID_SIZE as f32;
const SOIL_SURFACE_SPLAT_RADIUS: f32 = 0.105;
const SOIL_SURFACE_TOP_FRACTION: f32 = 0.15;
const SOIL_SURFACE_MAX_SPEED: f32 = 0.5;
/// Short start-up guard so the initial rest pose of the airborne clod cannot splat itself a
/// floating skin. After that the skin follows every newly slowed grain immediately and its
/// history buffer eases the height in over a few frames instead of popping into place. This
/// stays below the flight time of the lowest configurable 0.5 m drop (~0.32 s), so even that
/// clod has a ready soil layer on the frame it touches the floor.
const SOIL_SURFACE_SETTLE_SECONDS: f32 = 0.20;
/// Temporal response of the renderer-only soil skin (1/s). Rising columns grow faster than
/// abandoned columns retreat, which lets a collapsing heap stay connected between frames.
const SOIL_SURFACE_RISE_RATE: f32 = 8.0;
const SOIL_SURFACE_FALL_RATE: f32 = 2.5;
const SOIL_SURFACE_INDEX_COUNT: u32 = SOIL_SURFACE_GRID_SIZE * SOIL_SURFACE_GRID_SIZE * 6;

fn soil_surface_ready(effect_time: f32) -> bool {
    effect_time >= SOIL_SURFACE_SETTLE_SECONDS
}

/// Snaps the tracking focus to world-aligned soil cells so a moving field never samples
/// cells that are offset relative to the fixed world lattice.
fn align_soil_focus(focus: [f32; 2]) -> [f32; 2] {
    let cell = SOIL_SURFACE_CELL_SIZE;
    [
        (focus[0] / cell).round() * cell,
        (focus[1] / cell).round() * cell,
    ]
}

fn shadow_view_projection(focus: [f32; 2]) -> Mat4 {
    let light_direction = LIGHT_DIRECTION.normalized();
    let shadow_target = Vec3::new(focus[0], SHADOW_TARGET_Y, focus[1]);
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
    shadow_projection * shadow_view
}

/// GPU hybrid soil classification (see `hybrid_compute.wgsl`).
///
/// The neighbourhood radii are expressed in the nominal grain radius of the demo world. The
/// classifier itself only reads actual DEM positions and radii from the particle buffer; it
/// always runs on the current frame, so dense clods and sparse billboards are correct from
/// the very first rendered frame (in flight, long before the optional soil skin appears).
const HYBRID_INITIAL_CAPACITY: usize = 4_096;
const HYBRID_NOMINAL_RADIUS: f32 = 0.065;
/// Neighbours inside this radius contribute to the local density count (about 2.6 radii,
/// which covers the 12 nearest grains of a close-packed soil cluster).
const HYBRID_DENSITY_RADIUS: f32 = HYBRID_NOMINAL_RADIUS * 2.6;
/// Dense grains claim the nearest seed grain within this radius (also the hash cell size).
const HYBRID_CLAIM_RADIUS: f32 = HYBRID_NOMINAL_RADIUS * 5.5;
/// Fraction of grains that are clod-centre candidates.
const HYBRID_SEED_FRACTION: f32 = 0.065;
/// A grain is "dense" when it has at least this many neighbours inside the density radius.
const HYBRID_MIN_DENSE_NEIGHBORS: u32 = 3;
/// Extra clod semi-axis in grain radii; overlapping fitted clods read as one bulky mass.
const HYBRID_CLOD_PADDING: f32 = 0.80;
/// A dense clod that has been airborne becomes soil as soon as it touches the floor, or when
/// its average speed drops below this threshold near the floor. Its fitted clod mesh is
/// hidden on that frame; the grains continue as billboards and the soil heightfield.
const HYBRID_LAND_SPEED: f32 = 0.95;
const HYBRID_LAND_DEPTH: f32 = 0.75;
const HYBRID_SEED_SALT: u32 = 0x68bc_21eb;
const HYBRID_WORKGROUP_SIZE: u32 = 64;
/// Impact-debris tuning (renderer-owned crumbs, see `emit_crumbs`/`integrate_crumbs`).
const CRUMB_IMPACT_THRESHOLD: f32 = 0.8;
const CRUMB_EMISSION_GAIN: f32 = 0.02;
const CRUMB_GRAVITY: f32 = 7.5;
const CRUMB_DRAG: f32 = 0.9;
const CRUMB_RESTITUTION: f32 = 0.32;
const CRUMB_FLOOR_FRICTION: f32 = 0.28;
const CRUMB_VERTEX_COUNT: u32 = 24;
/// Sparse grains reuse the coarsest indexed rock mesh (20 triangles).
const SPARSE_GRAIN_MESH: usize = PARTICLE_BUCKET_COUNT - 1;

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
    /// Grain count, dust emission budget, dust capacity, selected visual material.
    counts: [f32; 4],
    projection: [f32; 4],
    materials: [ParticleMaterialGpu; PARTICLE_MATERIAL_COUNT],
}

/// Parameters shared by the soil-surface splat compute shader and its Rust setup.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct SoilSurfaceParams {
    grid: [f32; 4],
    /// World-space x/z centre of the cell-aligned soil field and shadow orthobox.
    origin: [f32; 4],
    surface: [f32; 4],
    /// x = frame delta seconds, y = rise rate, z = retreat rate, w = reversible soil.
    motion: [f32; 4],
}

/// Hybrid classification and debris parameters shared with `hybrid_compute.wgsl` (464 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct HybridParamsGpu {
    /// x = claim radius (m, hash cell size), y = 1 / claim radius, z = density radius (m),
    /// w = seed fraction.
    grid: [f32; 4],
    /// x = minimum dense neighbours, y = clod padding in grain radii, z = landing speed,
    /// w = landing height above the floor.
    clods: [f32; 4],
    /// x = hash table size, y = hash mask, z = seed salt, w = reversible landing.
    hash: [u32; 4],
    /// x = crumb capacity, y = maximum emissions per frame, z = impact threshold,
    /// w = emission probability gain.
    crumbs: [f32; 4],
    /// x = gravity, y = drag, z = floor restitution, w = floor friction.
    crumb_dynamics: [f32; 4],
    barriers: [[[f32; 4]; 3]; 8],
}

/// Per-grain classification result written by `classify_particles` (24 bytes).
///
/// Fields are read by the GPU tests; the render path only ever touches this buffer on the
/// GPU, never through a CPU readback.
#[allow(dead_code)]
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct HybridNodeGpu {
    cluster: u32,
    density: u32,
    flags: u32,
    seed: u32,
    material: u32,
    reserved: u32,
}

/// One fitted clod ellipsoid per dense seed grain (96 bytes), also checked by GPU tests.
#[allow(dead_code)]
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct ClodInstanceGpu {
    center: [f32; 4],
    axis_x: [f32; 4],
    axis_y: [f32; 4],
    axis_z: [f32; 4],
    identity: [u32; 4],
    anchor: [f32; 4],
}

/// One renderer-owned impact crumb (80 bytes), also checked by GPU tests.
#[allow(dead_code)]
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct CrumbGpu {
    position_and_size: [f32; 4],
    velocity_and_life: [f32; 4],
    orientation: [f32; 4],
    angular_and_seed: [f32; 4],
    age_and_material: [f32; 4],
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
    assert!(std::mem::size_of::<SoilSurfaceParams>() == 64);
    assert!(std::mem::size_of::<HybridParamsGpu>() == 464);
    assert!(std::mem::size_of::<HybridNodeGpu>() == 24);
    assert!(std::mem::size_of::<ClodInstanceGpu>() == 96);
    assert!(std::mem::size_of::<CrumbGpu>() == 80);
    assert!(std::mem::offset_of!(HybridParamsGpu, hash) == 32);
    assert!(std::mem::offset_of!(HybridParamsGpu, crumbs) == 48);
    assert!(std::mem::offset_of!(HybridParamsGpu, crumb_dynamics) == 64);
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
    hybrid_params_buffer: wgpu::Buffer,
    hybrid_params_bind_group: wgpu::BindGroup,
    hybrid_storage_layout: wgpu::BindGroupLayout,
    hybrid_aux_layout: wgpu::BindGroupLayout,
    hybrid_crumb_layout: wgpu::BindGroupLayout,
    clod_render_layout: wgpu::BindGroupLayout,
    billboard_render_layout: wgpu::BindGroupLayout,
    crumb_render_layout: wgpu::BindGroupLayout,

    particle_pipeline: wgpu::RenderPipeline,
    ground_pipeline: wgpu::RenderPipeline,
    soil_surface_index_buffer: wgpu::Buffer,
    soil_surface_pipeline: wgpu::RenderPipeline,
    shadow_pipeline: wgpu::RenderPipeline,
    dust_pipeline: wgpu::RenderPipeline,
    clod_pipeline: wgpu::RenderPipeline,
    clod_shadow_pipeline: wgpu::RenderPipeline,
    billboard_pipeline: wgpu::RenderPipeline,
    billboard_shadow_pipeline: wgpu::RenderPipeline,
    crumb_pipeline: wgpu::RenderPipeline,
    cull_pipeline: wgpu::ComputePipeline,
    dust_emit_pipeline: wgpu::ComputePipeline,
    dust_integrate_pipeline: wgpu::ComputePipeline,
    soil_surface_splat_pipeline: wgpu::ComputePipeline,
    hybrid_hash_pipeline: wgpu::ComputePipeline,
    hybrid_classify_pipeline: wgpu::ComputePipeline,
    hybrid_fit_pipeline: wgpu::ComputePipeline,
    hybrid_compact_pipeline: wgpu::ComputePipeline,
    billboard_cull_pipeline: wgpu::ComputePipeline,
    crumb_emit_pipeline: wgpu::ComputePipeline,
    crumb_integrate_pipeline: wgpu::ComputePipeline,
    soil_surface_params_buffer: wgpu::Buffer,
    soil_surface_params_bind_group: wgpu::BindGroup,
    soil_surface_settle_pipeline: wgpu::ComputePipeline,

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
    visual_preset: ParticleVisualPreset,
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
    soil_surface_state_buffer: wgpu::Buffer,
    hybrid_hash_buffer: wgpu::Buffer,
    hybrid_nodes_buffer: wgpu::Buffer,
    clod_instances_buffer: wgpu::Buffer,
    clod_list_buffer: wgpu::Buffer,
    clod_indirect_buffer: wgpu::Buffer,
    billboard_list_buffer: wgpu::Buffer,
    billboard_indirect_buffer: wgpu::Buffer,
    crumb_state_buffer: wgpu::Buffer,
    crumb_particles_buffer: wgpu::Buffer,
    hybrid_capacity: usize,
    hybrid_hash_table_size: usize,
    last_particle_count: Option<usize>,
    pending_reset: bool,
    frame_counter: u32,
    effect_time: f32,
    last_effect_instant: Option<Instant>,
    camera_override: Option<(Vec3, Vec3)>,
    soil_focus: [f32; 2],
    soil_state_focus: [f32; 2],
    excavatable_soil: bool,
    soil_barriers: [[[f32; 4]; 3]; 8],
}

impl ParticleGpuRenderer {
    pub fn set_camera(&mut self, camera: Option<(Vec3, Vec3)>) {
        self.camera_override = camera;
    }

    pub fn set_soil_barriers(&mut self, machine: Option<&crate::excavator::Excavator>) {
        self.soil_barriers = [[[0.0; 4]; 3]; 8];
        let focus = machine
            .map(|machine| [machine.position.x, machine.position.z])
            .unwrap_or([0.0, 0.0]);
        self.soil_focus = align_soil_focus(focus);
        if let Some(machine) = machine {
            for (out, (pose, half)) in self.soil_barriers.iter_mut().zip(machine.contact_boxes()) {
                let c = pose.translation;
                let q = pose.rotation;
                *out = [
                    [c.x, c.y, c.z, half.length()],
                    [half.x, half.y, half.z, 0.0],
                    [q.x, q.y, q.z, q.w],
                ];
            }
        }
    }

    pub fn set_excavatable_soil(&mut self, enabled: bool) {
        self.excavatable_soil = enabled;
    }

    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        surface_format: wgpu::TextureFormat,
    ) -> Self {
        let device = device.clone();
        let queue = queue.clone();
        // Shared grid vertices: the post-transform cache avoids six height samples per cell.
        let mut surface_indices = Vec::<u16>::with_capacity(SOIL_SURFACE_INDEX_COUNT as usize);
        for z in 0..SOIL_SURFACE_GRID_SIZE {
            for x in 0..SOIL_SURFACE_GRID_SIZE {
                let a = (z * (SOIL_SURFACE_GRID_SIZE + 1) + x) as u16;
                let b = a + (SOIL_SURFACE_GRID_SIZE + 1) as u16;
                surface_indices.extend_from_slice(&[a, b, a + 1, a + 1, b, b + 1]);
            }
        }
        let soil_surface_index_buffer =
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Shared soil heightfield indices"),
                contents: bytemuck::cast_slice(&surface_indices),
                usage: wgpu::BufferUsages::INDEX,
            });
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
                    [
                        include_str!("shaders/soil_barrier.wgsl"),
                        include_str!("shaders/soil_surface_compute.wgsl"),
                    ]
                    .concat()
                    .into(),
                ),
            });
        let hybrid_compute_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Hybrid soil classification and crumb compute shader"),
            source: wgpu::ShaderSource::Wgsl(
                [
                    include_str!("shaders/soil_barrier.wgsl"),
                    include_str!("shaders/hybrid_compute.wgsl"),
                ]
                .concat()
                .into(),
            ),
        });
        let hybrid_clod_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Hybrid volumetric soil clod shader"),
            source: wgpu::ShaderSource::Wgsl(
                [
                    include_str!("shaders/soil_barrier.wgsl"),
                    include_str!("shaders/hybrid_clod.wgsl"),
                ]
                .concat()
                .into(),
            ),
        });
        let hybrid_billboard_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Hybrid sparse 3D grain shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/hybrid_billboard.wgsl").into()),
        });
        let hybrid_crumb_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Hybrid impact crumb shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/hybrid_crumbs.wgsl").into()),
        });

        let frame_layout = bind_group_layout(
            &device,
            "Particle frame layout",
            &[
                uniform_entry(
                    0,
                    wgpu::ShaderStages::VERTEX_FRAGMENT | wgpu::ShaderStages::COMPUTE,
                    size_of::<ParticleFrameUniform>() as u64,
                ),
                uniform_entry(
                    1,
                    wgpu::ShaderStages::VERTEX,
                    size_of::<HybridParamsGpu>() as u64,
                ),
            ],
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
            &[
                uniform_entry(
                    0,
                    wgpu::ShaderStages::COMPUTE,
                    size_of::<SoilSurfaceParams>() as u64,
                ),
                uniform_entry(
                    1,
                    wgpu::ShaderStages::COMPUTE,
                    size_of::<HybridParamsGpu>() as u64,
                ),
            ],
        );
        let soil_surface_compute_storage_layout = bind_group_layout(
            &device,
            "Soil surface splat storage layout",
            &[
                storage_entry(0, wgpu::ShaderStages::COMPUTE, true),
                storage_entry(1, wgpu::ShaderStages::COMPUTE, false),
                storage_entry(2, wgpu::ShaderStages::COMPUTE, false),
                storage_entry(3, wgpu::ShaderStages::COMPUTE, false),
                storage_entry(4, wgpu::ShaderStages::COMPUTE, true),
            ],
        );
        let soil_surface_draw_layout = bind_group_layout(
            &device,
            "Soil surface draw storage layout",
            &[
                storage_entry(0, wgpu::ShaderStages::VERTEX, true),
                uniform_entry(
                    1,
                    wgpu::ShaderStages::VERTEX,
                    size_of::<SoilSurfaceParams>() as u64,
                ),
            ],
        );
        // Hybrid compute layouts. Every entry point uses at most five storage buffers,
        // which fits the device limits requested by the DEM compute path.
        let hybrid_uniform_layout = bind_group_layout(
            &device,
            "Hybrid compute uniform layout",
            &[
                uniform_entry(
                    0,
                    wgpu::ShaderStages::COMPUTE,
                    size_of::<ParticleFrameUniform>() as u64,
                ),
                uniform_entry(
                    1,
                    wgpu::ShaderStages::COMPUTE,
                    size_of::<HybridParamsGpu>() as u64,
                ),
            ],
        );
        // Hybrid compute storage is split across three groups: the device requests the
        // downlevel limits (four bind groups, five storage bindings per layout and stage).
        // Every hybrid entry point statically uses at most five storage buffers.
        let hybrid_storage_layout = bind_group_layout(
            &device,
            "Hybrid classification, compaction and crumb storage layout",
            &[
                storage_entry(0, wgpu::ShaderStages::COMPUTE, true),
                storage_entry(1, wgpu::ShaderStages::COMPUTE, false),
                storage_entry(2, wgpu::ShaderStages::COMPUTE, false),
                storage_entry(3, wgpu::ShaderStages::COMPUTE, true),
                storage_entry(4, wgpu::ShaderStages::COMPUTE, false),
            ],
        );
        let hybrid_aux_layout = bind_group_layout(
            &device,
            "Hybrid draw-counter storage layout",
            &[
                storage_entry(0, wgpu::ShaderStages::COMPUTE, false),
                storage_entry(1, wgpu::ShaderStages::COMPUTE, false),
                storage_entry(2, wgpu::ShaderStages::COMPUTE, false),
                storage_entry(3, wgpu::ShaderStages::COMPUTE, false),
            ],
        );
        let hybrid_crumb_layout = bind_group_layout(
            &device,
            "Hybrid crumb simulation storage layout",
            &[
                storage_entry(0, wgpu::ShaderStages::COMPUTE, true),
                storage_entry(1, wgpu::ShaderStages::COMPUTE, false),
                storage_entry(2, wgpu::ShaderStages::COMPUTE, false),
            ],
        );
        let clod_render_layout = bind_group_layout(
            &device,
            "Hybrid clod draw storage layout",
            &[
                storage_entry(0, wgpu::ShaderStages::VERTEX, true),
                storage_entry(1, wgpu::ShaderStages::VERTEX, true),
                storage_entry(2, wgpu::ShaderStages::VERTEX, true),
            ],
        );
        let billboard_render_layout = bind_group_layout(
            &device,
            "Hybrid billboard draw storage layout",
            &[
                storage_entry(0, wgpu::ShaderStages::VERTEX, true),
                storage_entry(1, wgpu::ShaderStages::VERTEX, true),
                storage_entry(2, wgpu::ShaderStages::VERTEX, true),
            ],
        );
        let crumb_render_layout = bind_group_layout(
            &device,
            "Hybrid crumb draw storage layout",
            &[storage_entry(0, wgpu::ShaderStages::VERTEX, true)],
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
        let hybrid_compute_pipeline_layout = pipeline_layout(
            &device,
            "Hybrid compute pipeline layout",
            &[
                &hybrid_uniform_layout,
                &hybrid_storage_layout,
                &hybrid_aux_layout,
                &hybrid_crumb_layout,
            ],
        );
        let clod_pipeline_layout = pipeline_layout(
            &device,
            "Hybrid clod PBR pipeline layout",
            &[&frame_layout, &clod_render_layout, &shadow_layout],
        );
        let clod_shadow_pipeline_layout = pipeline_layout(
            &device,
            "Hybrid clod shadow pipeline layout",
            &[&frame_layout, &clod_render_layout],
        );
        let billboard_pipeline_layout = pipeline_layout(
            &device,
            "Hybrid billboard PBR pipeline layout",
            &[&frame_layout, &billboard_render_layout, &shadow_layout],
        );
        let billboard_shadow_pipeline_layout = pipeline_layout(
            &device,
            "Hybrid billboard shadow pipeline layout",
            &[&frame_layout, &billboard_render_layout],
        );
        let crumb_pipeline_layout = pipeline_layout(
            &device,
            "Hybrid crumb PBR pipeline layout",
            &[&frame_layout, &crumb_render_layout, &shadow_layout],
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
        let clod_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Hybrid volumetric soil clod pipeline"),
            layout: Some(&clod_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &hybrid_clod_shader,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[mesh_vertex_layout()],
            },
            primitive: primitive_state(Some(wgpu::Face::Back)),
            depth_stencil: Some(depth_stencil_state(
                true,
                wgpu::CompareFunction::Less,
                wgpu::DepthBiasState::default(),
            )),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &hybrid_clod_shader,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &opaque_target,
            }),
            multiview: None,
            cache: None,
        });
        let clod_shadow_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Hybrid soil clod shadow-map pipeline"),
            layout: Some(&clod_shadow_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &hybrid_clod_shader,
                entry_point: Some("vs_shadow"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[mesh_vertex_layout()],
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
        let billboard_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Hybrid sparse 3D grain pipeline"),
            layout: Some(&billboard_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &hybrid_billboard_shader,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[mesh_vertex_layout()],
            },
            primitive: primitive_state(Some(wgpu::Face::Back)),
            depth_stencil: Some(depth_stencil_state(
                true,
                wgpu::CompareFunction::Less,
                wgpu::DepthBiasState::default(),
            )),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &hybrid_billboard_shader,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &opaque_target,
            }),
            multiview: None,
            cache: None,
        });
        let billboard_shadow_pipeline =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("Hybrid sparse 3D grain shadow-map pipeline"),
                layout: Some(&billboard_shadow_pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &hybrid_billboard_shader,
                    entry_point: Some("vs_shadow"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[mesh_vertex_layout()],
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
        let crumb_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Hybrid impact crumb pipeline"),
            layout: Some(&crumb_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &hybrid_crumb_shader,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            primitive: primitive_state(None),
            depth_stencil: Some(depth_stencil_state(
                true,
                wgpu::CompareFunction::Less,
                wgpu::DepthBiasState::default(),
            )),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &hybrid_crumb_shader,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &opaque_target,
            }),
            multiview: None,
            cache: None,
        });
        let hybrid_hash_pipeline = compute_pipeline(
            &device,
            "Hybrid spatial hash build pipeline",
            &hybrid_compute_pipeline_layout,
            &hybrid_compute_shader,
            "build_hash",
        );
        let hybrid_classify_pipeline = compute_pipeline(
            &device,
            "Hybrid density classification pipeline",
            &hybrid_compute_pipeline_layout,
            &hybrid_compute_shader,
            "classify_particles",
        );
        let hybrid_fit_pipeline = compute_pipeline(
            &device,
            "Hybrid clod fitting pipeline",
            &hybrid_compute_pipeline_layout,
            &hybrid_compute_shader,
            "fit_clods",
        );
        let hybrid_compact_pipeline = compute_pipeline(
            &device,
            "Hybrid clod compaction pipeline",
            &hybrid_compute_pipeline_layout,
            &hybrid_compute_shader,
            "compact_clods",
        );
        let billboard_cull_pipeline = compute_pipeline(
            &device,
            "Hybrid billboard culling pipeline",
            &hybrid_compute_pipeline_layout,
            &hybrid_compute_shader,
            "cull_billboards",
        );
        let crumb_emit_pipeline = compute_pipeline(
            &device,
            "Hybrid crumb emission pipeline",
            &hybrid_compute_pipeline_layout,
            &hybrid_compute_shader,
            "emit_crumbs",
        );
        let crumb_integrate_pipeline = compute_pipeline(
            &device,
            "Hybrid crumb integration pipeline",
            &hybrid_compute_pipeline_layout,
            &hybrid_compute_shader,
            "integrate_crumbs",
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
        let soil_surface_settle_pipeline = compute_pipeline(
            &device,
            "Soil surface temporal settle pipeline",
            &soil_surface_splat_pipeline_layout,
            &soil_surface_compute_shader,
            "settle_surface",
        );

        let frame_uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Particle frame uniforms"),
            contents: bytemuck::bytes_of(&ParticleFrameUniform::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let hybrid_params_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Hybrid soil classification params"),
            contents: bytemuck::bytes_of(&HybridParamsGpu::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let frame_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Particle frame bind group"),
            layout: &frame_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: frame_uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: hybrid_params_buffer.as_entire_binding(),
                },
            ],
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
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
        });

        let bucket_instances_buffer = create_dynamic_buffer(
            &device,
            "Particle LOD bucket instance indices",
            INITIAL_BUCKET_INSTANCE_CAPACITY * PARTICLE_BUCKET_COUNT,
            size_of::<u32>() as u64,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        );

        let appearance_buffer = create_appearance_buffer(
            &device,
            INITIAL_APPEARANCE_CAPACITY,
            ParticleVisualPreset::Soil,
        );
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
        let soil_surface_state_buffer = create_zero_buffer(
            &device,
            "Visual soil-surface smoothed height and coverage history",
            soil_surface_cells as usize * size_of::<[f32; 4]>(),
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
            origin: [0.0; 4],
            surface: [SOIL_SURFACE_TOP_FRACTION, 0.0, SOIL_SURFACE_MAX_SPEED, 0.0],
            motion: [0.0, SOIL_SURFACE_RISE_RATE, SOIL_SURFACE_FALL_RATE, 0.0],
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
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: soil_surface_params_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: hybrid_params_buffer.as_entire_binding(),
                },
            ],
        });
        let soil_surface_draw_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Soil surface draw bind group"),
            layout: &soil_surface_draw_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: soil_surface_state_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: soil_surface_params_buffer.as_entire_binding(),
                },
            ],
        });

        let hybrid_params_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Hybrid compute uniform bind group"),
            layout: &hybrid_uniform_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: frame_uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: hybrid_params_buffer.as_entire_binding(),
                },
            ],
        });
        let hybrid_capacity = HYBRID_INITIAL_CAPACITY;
        let hybrid_hash_table_size = (hybrid_capacity * 4).next_power_of_two().max(64);
        let hybrid_hash_buffer = create_zero_buffer(
            &device,
            "Hybrid soil spatial hash heads and links",
            (hybrid_hash_table_size + hybrid_capacity) * size_of::<u32>(),
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
        );
        let hybrid_nodes_buffer = create_zero_buffer(
            &device,
            "Hybrid soil classification nodes",
            hybrid_capacity * size_of::<HybridNodeGpu>(),
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
        );
        let clod_instances_buffer = create_zero_buffer(
            &device,
            "Hybrid soil clod instances",
            hybrid_capacity * size_of::<ClodInstanceGpu>(),
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
        );
        let clod_list_buffer = create_dynamic_buffer(
            &device,
            "Hybrid clod instance list",
            hybrid_capacity,
            size_of::<u32>() as u64,
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
        );
        let billboard_list_buffer = create_dynamic_buffer(
            &device,
            "Hybrid billboard instance list",
            hybrid_capacity,
            size_of::<u32>() as u64,
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
        );
        let clod_indirect_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Hybrid clod indirect draw counter"),
            contents: bytemuck::bytes_of(&indirect_template[0]),
            usage: wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
        });
        let billboard_indirect_buffer =
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Hybrid billboard indirect draw counter"),
                contents: bytemuck::bytes_of(&DrawIndexedIndirectArgs {
                    index_count: indirect_template[SPARSE_GRAIN_MESH].index_count,
                    instance_count: 0,
                    first_index: 0,
                    base_vertex: 0,
                    first_instance: 0,
                }),
                usage: wgpu::BufferUsages::INDIRECT
                    | wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
            });
        let crumb_state_buffer = create_zero_buffer(
            &device,
            "Hybrid impact crumb emission state",
            size_of::<[u32; 2]>(),
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
        );
        let crumb_particles_buffer = create_zero_buffer(
            &device,
            "Hybrid impact crumb pool",
            CRUMB_CAPACITY * size_of::<CrumbGpu>(),
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
        );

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
            hybrid_params_buffer,
            hybrid_params_bind_group,
            hybrid_storage_layout,
            hybrid_aux_layout,
            hybrid_crumb_layout,
            clod_render_layout,
            billboard_render_layout,
            crumb_render_layout,
            particle_pipeline,
            ground_pipeline,
            soil_surface_index_buffer,
            soil_surface_pipeline,
            shadow_pipeline,
            dust_pipeline,
            clod_pipeline,
            clod_shadow_pipeline,
            billboard_pipeline,
            billboard_shadow_pipeline,
            crumb_pipeline,
            cull_pipeline,
            dust_emit_pipeline,
            dust_integrate_pipeline,
            soil_surface_splat_pipeline,
            hybrid_hash_pipeline,
            hybrid_classify_pipeline,
            hybrid_fit_pipeline,
            hybrid_compact_pipeline,
            billboard_cull_pipeline,
            crumb_emit_pipeline,
            crumb_integrate_pipeline,
            soil_surface_params_buffer,
            soil_surface_params_bind_group,
            soil_surface_settle_pipeline,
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
            visual_preset: ParticleVisualPreset::Soil,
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
            soil_surface_state_buffer,
            hybrid_hash_buffer,
            hybrid_nodes_buffer,
            clod_instances_buffer,
            clod_list_buffer,
            clod_indirect_buffer,
            billboard_list_buffer,
            billboard_indirect_buffer,
            crumb_state_buffer,
            crumb_particles_buffer,
            hybrid_capacity,
            hybrid_hash_table_size,
            last_particle_count: None,
            pending_reset: true,
            frame_counter: 0,
            effect_time: 0.0,
            last_effect_instant: None,
            camera_override: None,
            soil_focus: [0.0, 0.0],
            soil_state_focus: [0.0, 0.0],
            excavatable_soil: false,
            soil_barriers: [[[0.0; 4]; 3]; 8],
        }
    }

    /// Discards transient dust and previous-velocity history. The app calls this whenever a
    /// new particle world is created, so a restart never inherits puffs from the old pile.
    pub fn set_visual_preset(&mut self, preset: ParticleVisualPreset) {
        if self.visual_preset == preset {
            return;
        }
        self.visual_preset = preset;
        self.appearance_buffer =
            create_appearance_buffer(&self.device, self.appearance_capacity, preset);
        self.reset_effects();
    }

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
        display_mode: ParticleDisplayMode,
    ) {
        let hybrid_enabled = display_mode.shows_soil();
        let spheres_enabled = display_mode.shows_spheres();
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
            self.ensure_hybrid_capacity(particle_count);
        }
        if self.last_particle_count.is_none()
            || self
                .last_particle_count
                .is_some_and(|previous| particle_count < previous)
        {
            self.last_particle_count = Some(particle_count);
            self.reset_effects();
        }
        self.last_particle_count = Some(particle_count);
        let resetting = self.pending_reset;
        let soil_focus_changed = self.soil_focus != self.soil_state_focus;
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
            origin: [self.soil_focus[0], self.soil_focus[1], 0.0, 0.0],
            surface: [
                SOIL_SURFACE_TOP_FRACTION,
                particle_count as f32,
                SOIL_SURFACE_MAX_SPEED,
                if soil_surface_ready(self.effect_time)
                    && self.visual_preset != ParticleVisualPreset::Gravel
                {
                    1.0
                } else {
                    0.0
                },
            ],
            motion: [
                delta_seconds,
                SOIL_SURFACE_RISE_RATE,
                SOIL_SURFACE_FALL_RATE,
                f32::from(self.excavatable_soil),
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
        // Hybrid draw counters: zero instances until the classification computes fill them.
        self.queue.write_buffer(
            &self.clod_indirect_buffer,
            0,
            bytemuck::bytes_of(&self.indirect_template[0]),
        );
        let billboard_indirect_template = DrawIndexedIndirectArgs {
            // Indexed draw uses the shared coarsest rock mesh.
            index_count: self.indirect_template[SPARSE_GRAIN_MESH].index_count,
            instance_count: 0,
            first_index: 0,
            base_vertex: 0,
            first_instance: 0,
        };
        self.queue.write_buffer(
            &self.billboard_indirect_buffer,
            0,
            bytemuck::bytes_of(&billboard_indirect_template),
        );
        let mut hybrid_params = self.hybrid_params();
        // Excavation re-evaluates landing instead of permanently hiding lifted clods.
        hybrid_params.hash[3] = u32::from(self.excavatable_soil);
        hybrid_params.barriers = self.soil_barriers;
        self.queue.write_buffer(
            &self.hybrid_params_buffer,
            0,
            bytemuck::bytes_of(&hybrid_params),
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
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: self.soil_surface_state_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: self.hybrid_nodes_buffer.as_entire_binding(),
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
        let hybrid_storage_bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Hybrid compute storage bind group"),
            layout: &self.hybrid_storage_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: particle_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.hybrid_hash_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.hybrid_nodes_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.appearance_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.clod_instances_buffer.as_entire_binding(),
                },
            ],
        });
        let hybrid_aux_bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Hybrid compute draw-counter bind group"),
            layout: &self.hybrid_aux_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.clod_list_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.clod_indirect_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.billboard_list_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.billboard_indirect_buffer.as_entire_binding(),
                },
            ],
        });
        let hybrid_crumb_bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Hybrid compute crumb bind group"),
            layout: &self.hybrid_crumb_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.previous_velocity_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.crumb_state_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.crumb_particles_buffer.as_entire_binding(),
                },
            ],
        });
        let clod_render_bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Hybrid clod draw bind group"),
            layout: &self.clod_render_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.clod_instances_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.clod_list_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.hybrid_nodes_buffer.as_entire_binding(),
                },
            ],
        });
        let billboard_render_bind_group =
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Hybrid billboard draw bind group"),
                layout: &self.billboard_render_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.billboard_list_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: particle_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.appearance_buffer.as_entire_binding(),
                    },
                ],
            });
        let crumb_render_bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Hybrid crumb draw bind group"),
            layout: &self.crumb_render_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: self.crumb_particles_buffer.as_entire_binding(),
            }],
        });

        if resetting {
            encoder.clear_buffer(&self.dust_state_buffer, 0, None);
            encoder.clear_buffer(&self.dust_particles_buffer, 0, None);
            encoder.clear_buffer(&self.previous_velocity_buffer, 0, None);
            encoder.clear_buffer(&self.crumb_state_buffer, 0, None);
            encoder.clear_buffer(&self.crumb_particles_buffer, 0, None);
            encoder.clear_buffer(&self.hybrid_nodes_buffer, 0, None);
        }
        // The ring cursor survives between frames; only the per-frame emission budget resets.
        encoder.clear_buffer(&self.dust_state_buffer, 0, Some(size_of::<u32>() as u64));
        encoder.clear_buffer(&self.crumb_state_buffer, 0, Some(size_of::<u32>() as u64));
        // Hybrid hash heads are rebuilt from scratch every frame from live DEM positions.
        encoder.clear_buffer(
            &self.hybrid_hash_buffer,
            0,
            Some((self.hybrid_hash_table_size * size_of::<u32>()) as u64),
        );
        encoder.clear_buffer(&self.soil_surface_heights_buffer, 0, None);
        encoder.clear_buffer(&self.soil_surface_density_buffer, 0, None);
        if resetting || !hybrid_enabled || soil_focus_changed {
            encoder.clear_buffer(&self.soil_surface_state_buffer, 0, None);
        }
        self.soil_state_focus = self.soil_focus;

        if particle_count > 0 {
            let mut compute = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Particle dust, hybrid soil and LOD compute pass"),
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
                if hybrid_enabled {
                    compute.set_pipeline(&self.crumb_integrate_pipeline);
                    compute.set_bind_group(0, &self.hybrid_params_bind_group, &[]);
                    compute.set_bind_group(1, &hybrid_storage_bind_group, &[]);
                    compute.set_bind_group(2, &hybrid_aux_bind_group, &[]);
                    compute.set_bind_group(3, &hybrid_crumb_bind_group, &[]);
                    compute.dispatch_workgroups(
                        (CRUMB_CAPACITY as u32).div_ceil(HYBRID_WORKGROUP_SIZE),
                        1,
                        1,
                    );
                }
            }
            let particle_workgroups = (particle_count as u32).div_ceil(CULL_WORKGROUP_SIZE);
            if hybrid_enabled {
                // 1. Rebuild the spatial hash from current DEM positions.
                compute.set_pipeline(&self.hybrid_hash_pipeline);
                compute.set_bind_group(0, &self.hybrid_params_bind_group, &[]);
                compute.set_bind_group(1, &hybrid_storage_bind_group, &[]);
                compute.set_bind_group(2, &hybrid_aux_bind_group, &[]);
                compute.set_bind_group(3, &hybrid_crumb_bind_group, &[]);
                compute.dispatch_workgroups(particle_workgroups, 1, 1);
                // 2. Reclassify density: dense clod members vs sparse billboards.
                compute.set_pipeline(&self.hybrid_classify_pipeline);
                compute.set_bind_group(0, &self.hybrid_params_bind_group, &[]);
                compute.set_bind_group(1, &hybrid_storage_bind_group, &[]);
                compute.set_bind_group(2, &hybrid_aux_bind_group, &[]);
                compute.set_bind_group(3, &hybrid_crumb_bind_group, &[]);
                compute.dispatch_workgroups(particle_workgroups, 1, 1);
                // 3. Fit one ellipsoid per dense seed grain.
                compute.set_pipeline(&self.hybrid_fit_pipeline);
                compute.set_bind_group(0, &self.hybrid_params_bind_group, &[]);
                compute.set_bind_group(1, &hybrid_storage_bind_group, &[]);
                compute.set_bind_group(2, &hybrid_aux_bind_group, &[]);
                compute.set_bind_group(3, &hybrid_crumb_bind_group, &[]);
                compute.dispatch_workgroups(particle_workgroups, 1, 1);
                // 4. Compact active clods into the indirect draw counter.
                compute.set_pipeline(&self.hybrid_compact_pipeline);
                compute.set_bind_group(0, &self.hybrid_params_bind_group, &[]);
                compute.set_bind_group(1, &hybrid_storage_bind_group, &[]);
                compute.set_bind_group(2, &hybrid_aux_bind_group, &[]);
                compute.set_bind_group(3, &hybrid_crumb_bind_group, &[]);
                compute.dispatch_workgroups(particle_workgroups, 1, 1);
                // 5. Compact the remaining sparse grains into the billboard counter.
                compute.set_pipeline(&self.billboard_cull_pipeline);
                compute.set_bind_group(0, &self.hybrid_params_bind_group, &[]);
                compute.set_bind_group(1, &hybrid_storage_bind_group, &[]);
                compute.set_bind_group(2, &hybrid_aux_bind_group, &[]);
                compute.set_bind_group(3, &hybrid_crumb_bind_group, &[]);
                compute.dispatch_workgroups(particle_workgroups, 1, 1);
                // 6. Emit impact crumbs from the previous-frame velocity delta. This must run
                // before emit_dust overwrites the previous velocities.
                compute.set_pipeline(&self.crumb_emit_pipeline);
                compute.set_bind_group(0, &self.hybrid_params_bind_group, &[]);
                compute.set_bind_group(1, &hybrid_storage_bind_group, &[]);
                compute.set_bind_group(2, &hybrid_aux_bind_group, &[]);
                compute.set_bind_group(3, &hybrid_crumb_bind_group, &[]);
                compute.dispatch_workgroups(particle_workgroups, 1, 1);
            }
            compute.set_pipeline(&self.dust_emit_pipeline);
            compute.set_bind_group(0, &self.frame_bind_group, &[]);
            compute.set_bind_group(1, &dust_emit_bind_group, &[]);
            compute.dispatch_workgroups(particle_workgroups, 1, 1);
            if spheres_enabled {
                compute.set_pipeline(&self.cull_pipeline);
                compute.set_bind_group(0, &self.frame_bind_group, &[]);
                compute.set_bind_group(1, &cull_bind_group, &[]);
                compute.dispatch_workgroups(particle_workgroups, 1, 1);
            }
            if hybrid_enabled {
                compute.set_pipeline(&self.soil_surface_splat_pipeline);
                compute.set_bind_group(0, &self.soil_surface_params_bind_group, &[]);
                compute.set_bind_group(1, &soil_surface_compute_bind_group, &[]);
                compute.dispatch_workgroups(particle_workgroups, 1, 1);
                compute.set_pipeline(&self.soil_surface_settle_pipeline);
                compute.set_bind_group(0, &self.soil_surface_params_bind_group, &[]);
                compute.set_bind_group(1, &soil_surface_compute_bind_group, &[]);
                compute.dispatch_workgroups(
                    (SOIL_SURFACE_GRID_SIZE * SOIL_SURFACE_GRID_SIZE).div_ceil(CULL_WORKGROUP_SIZE),
                    1,
                    1,
                );
            }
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
                if hybrid_enabled {
                    // Hybrid casters: volumetric clods (sphere mesh deformed in the vertex
                    // shader) and the opaque sparse-grain billboards.
                    let clod_mesh = &self.mesh_buffers[0];
                    shadow_pass.set_pipeline(&self.clod_shadow_pipeline);
                    shadow_pass.set_bind_group(0, &self.frame_bind_group, &[]);
                    shadow_pass.set_bind_group(1, &clod_render_bind_group, &[]);
                    shadow_pass.set_vertex_buffer(0, clod_mesh.vertex_buffer.slice(..));
                    shadow_pass.set_index_buffer(
                        clod_mesh.index_buffer.slice(..),
                        wgpu::IndexFormat::Uint16,
                    );
                    shadow_pass.draw_indexed_indirect(&self.clod_indirect_buffer, 0);

                    shadow_pass.set_pipeline(&self.billboard_shadow_pipeline);
                    shadow_pass.set_bind_group(0, &self.frame_bind_group, &[]);
                    shadow_pass.set_bind_group(1, &billboard_render_bind_group, &[]);
                    let grain_mesh = &self.mesh_buffers[SPARSE_GRAIN_MESH];
                    shadow_pass.set_vertex_buffer(0, grain_mesh.vertex_buffer.slice(..));
                    shadow_pass.set_index_buffer(
                        grain_mesh.index_buffer.slice(..),
                        wgpu::IndexFormat::Uint16,
                    );
                    shadow_pass.draw_indexed_indirect(&self.billboard_indirect_buffer, 0);
                }
                if spheres_enabled {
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
                        shadow_pass.set_index_buffer(
                            mesh.index_buffer.slice(..),
                            wgpu::IndexFormat::Uint16,
                        );
                        shadow_pass.draw_indexed_indirect(
                            &self.bucket_indirect_buffer,
                            (bucket * size_of::<DrawIndexedIndirectArgs>()) as u64,
                        );
                    }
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
            if particle_count > 0 && hybrid_enabled {
                world_pass.set_pipeline(&self.soil_surface_pipeline);
                world_pass.set_bind_group(0, &self.frame_bind_group, &[]);
                world_pass.set_bind_group(1, &self.soil_surface_draw_bind_group, &[]);
                world_pass.set_bind_group(2, &self.shadow_only_bind_group, &[]);
                world_pass.set_index_buffer(
                    self.soil_surface_index_buffer.slice(..),
                    wgpu::IndexFormat::Uint16,
                );
                world_pass.draw_indexed(0..SOIL_SURFACE_INDEX_COUNT, 0, 0..1);
            }

            if particle_count > 0 && hybrid_enabled {
                // Hybrid soil representation. All three passes are opaque with depth writes,
                // so draw order does not matter and no sorting/blending is involved.
                let clod_mesh = &self.mesh_buffers[0];
                world_pass.set_pipeline(&self.clod_pipeline);
                world_pass.set_bind_group(0, &self.frame_bind_group, &[]);
                world_pass.set_bind_group(1, &clod_render_bind_group, &[]);
                world_pass.set_bind_group(2, &self.shadow_only_bind_group, &[]);
                world_pass.set_vertex_buffer(0, clod_mesh.vertex_buffer.slice(..));
                world_pass
                    .set_index_buffer(clod_mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint16);
                world_pass.draw_indexed_indirect(&self.clod_indirect_buffer, 0);

                world_pass.set_pipeline(&self.billboard_pipeline);
                world_pass.set_bind_group(0, &self.frame_bind_group, &[]);
                world_pass.set_bind_group(1, &billboard_render_bind_group, &[]);
                world_pass.set_bind_group(2, &self.shadow_only_bind_group, &[]);
                let grain_mesh = &self.mesh_buffers[SPARSE_GRAIN_MESH];
                world_pass.set_vertex_buffer(0, grain_mesh.vertex_buffer.slice(..));
                world_pass
                    .set_index_buffer(grain_mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint16);
                world_pass.draw_indexed_indirect(&self.billboard_indirect_buffer, 0);

                world_pass.set_pipeline(&self.crumb_pipeline);
                world_pass.set_bind_group(0, &self.frame_bind_group, &[]);
                world_pass.set_bind_group(1, &crumb_render_bind_group, &[]);
                world_pass.set_bind_group(2, &self.shadow_only_bind_group, &[]);
                world_pass.draw(0..CRUMB_VERTEX_COUNT, 0..CRUMB_CAPACITY as u32);
            }

            if particle_count > 0 && spheres_enabled {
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

        // Dust is part of the soil presentation. Spheres-only must be a clean debug view of
        // the physical meshes, without the ground skin or a ground-dust overlay.
        if hybrid_enabled {
            // Depth32Float copies require the complete subresource. The copied depth is
            // sampled only by the dust fragment shader, while the original remains the depth
            // attachment.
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
                        store: wgpu::StoreOp::Store,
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
        let (camera_eye, camera_target) = self
            .camera_override
            .unwrap_or((PARTICLE_CAMERA_EYE, PARTICLE_CAMERA_TARGET));
        let view = Mat4::look_at_rh(camera_eye, camera_target, CAMERA_UP);
        let view_proj = projection * view;

        let forward = (camera_target - camera_eye).normalized();
        let camera_right = forward.cross(CAMERA_UP).normalized();
        let camera_up = camera_right.cross(forward).normalized();

        let light_direction = LIGHT_DIRECTION.normalized();
        let shadow_view_proj = shadow_view_projection(self.soil_focus);

        let pixels_per_radian = projection.to_cols_array()[1][1] * height as f32 * 0.5;
        ParticleFrameUniform {
            view_proj: view_proj.to_cols_array(),
            shadow_view_proj: shadow_view_proj.to_cols_array(),
            camera_position: [camera_eye.x, camera_eye.y, camera_eye.z, self.effect_time],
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
                self.visual_preset.material() as f32,
            ],
            projection: [Z_NEAR, Z_FAR, SOFT_DEPTH_FADE, SHADOW_DEPTH_BIAS],
            materials: self.gpu_materials,
        }
    }

    /// Parameters for the hybrid classification and crumb dispatches. They only depend on
    /// renderer constants and the current hash table size, so no DEM data is read on the CPU.
    fn hybrid_params(&self) -> HybridParamsGpu {
        hybrid_params_for(self.hybrid_hash_table_size)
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
        self.appearance_buffer =
            create_appearance_buffer(&self.device, new_capacity, self.visual_preset);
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

    /// Grows the renderer-owned hybrid buffers together. The spatial hash holds the bucket
    /// heads followed by one next link per grain slot; its table size is a power of two so
    /// the WGSL bucket mask stays a bitwise AND.
    fn ensure_hybrid_capacity(&mut self, required: usize) {
        if required <= self.hybrid_capacity {
            return;
        }
        let new_capacity = required.next_power_of_two().max(HYBRID_INITIAL_CAPACITY);
        let new_table_size = (new_capacity * 4).next_power_of_two().max(64);
        self.hybrid_hash_buffer = create_zero_buffer(
            &self.device,
            "Hybrid soil spatial hash heads and links",
            (new_table_size + new_capacity) * size_of::<u32>(),
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
        );
        self.hybrid_nodes_buffer = create_zero_buffer(
            &self.device,
            "Hybrid soil classification nodes",
            new_capacity * size_of::<HybridNodeGpu>(),
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
        );
        self.clod_instances_buffer = create_zero_buffer(
            &self.device,
            "Hybrid soil clod instances",
            new_capacity * size_of::<ClodInstanceGpu>(),
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
        );
        self.clod_list_buffer = create_dynamic_buffer(
            &self.device,
            "Hybrid clod instance list",
            new_capacity,
            size_of::<u32>() as u64,
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
        );
        self.billboard_list_buffer = create_dynamic_buffer(
            &self.device,
            "Hybrid billboard instance list",
            new_capacity,
            size_of::<u32>() as u64,
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
        );
        self.hybrid_hash_table_size = new_table_size;
        self.hybrid_capacity = new_capacity;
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

/// Builds the hybrid classification/debris uniforms from the renderer constants and the
/// current power-of-two hash table size. Kept free-standing so unit tests can validate the
/// tuning without a GPU adapter.
fn hybrid_params_for(table_size: usize) -> HybridParamsGpu {
    let table_size = table_size as u32;
    HybridParamsGpu {
        grid: [
            HYBRID_CLAIM_RADIUS,
            HYBRID_CLAIM_RADIUS.recip(),
            HYBRID_DENSITY_RADIUS,
            HYBRID_SEED_FRACTION,
        ],
        clods: [
            HYBRID_MIN_DENSE_NEIGHBORS as f32,
            HYBRID_CLOD_PADDING,
            HYBRID_LAND_SPEED,
            HYBRID_LAND_DEPTH,
        ],
        hash: [table_size, table_size - 1, HYBRID_SEED_SALT, 0],
        crumbs: [
            CRUMB_CAPACITY as f32,
            MAX_CRUMB_EMISSIONS_PER_FRAME as f32,
            CRUMB_IMPACT_THRESHOLD,
            CRUMB_EMISSION_GAIN,
        ],
        barriers: [[[0.0; 4]; 3]; 8],
        crumb_dynamics: [
            CRUMB_GRAVITY,
            CRUMB_DRAG,
            CRUMB_RESTITUTION,
            CRUMB_FLOOR_FRICTION,
        ],
    }
}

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

fn create_appearance_buffer(
    device: &wgpu::Device,
    capacity: usize,
    preset: ParticleVisualPreset,
) -> wgpu::Buffer {
    let appearances: Vec<ParticleAppearance> = (0..capacity as u32)
        .map(|index| appearance_for_particle(index, preset))
        .collect();
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("Particle appearance records"),
        contents: bytemuck::cast_slice(&appearances),
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | if cfg!(test) {
                wgpu::BufferUsages::COPY_SRC
            } else {
                wgpu::BufferUsages::empty()
            },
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

    /// Full excavator frame, including kinematic updates, DEM and both renderers.
    #[test]
    #[ignore = "manual excavator plus DEM 1280x720 benchmark; requires GPU"]
    fn profile_excavator_scene() {
        use crate::excavator::Excavator;
        use crate::excavator_renderer::ExcavatorRenderer;
        let (device, queue) =
            test_device("full excavator DEM+render benchmark").expect("benchmark needs a GPU");
        let format = wgpu::TextureFormat::Bgra8UnormSrgb;
        let mut renderer = ParticleGpuRenderer::new(&device, &queue, format);
        let frame = offscreen_frame(&device, 1280, 720);
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Excavator benchmark scene layout"),
            entries: &[uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT, 96)],
        });
        let uniforms = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Excavator benchmark camera"),
            size: 96,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniforms.as_entire_binding(),
            }],
        });
        let mesh = ExcavatorRenderer::new(&device, format, &layout);
        let mut machine = Excavator::default();
        let mut demo = crate::particles::ParticleDemo::gpu(
            &device,
            &queue,
            crate::editor::SimulationConfig {
                drop_height: 0.5,
                ..crate::editor::SimulationConfig::DEFAULT
            },
        );
        let mut times = Vec::new();
        let schedule: Vec<_> = crate::excavator::SCOOP_CYCLE
            .iter()
            .flat_map(|&(stage, seconds, keys)| {
                std::iter::repeat_n((stage, keys), (seconds * 60.0).round() as usize)
            })
            .collect();
        for (index, &(stage, keys)) in schedule.iter().enumerate() {
            let start = Instant::now();
            machine.keys = keys.iter().copied().collect();
            for _ in 0..2 {
                let old = machine.clone();
                machine.step(1.0 / 120.0);
                demo.step_with_bodies(&machine.contact_bodies(&old, 1.0 / 120.0), 1.0 / 480.0, 4);
            }
            let (eye, target) = machine.camera();
            renderer.set_camera(Some((eye, target)));
            renderer.set_excavatable_soil(true);
            renderer.set_soil_barriers(Some(&machine));
            mesh.update(&queue, &machine);
            let matrix = Mat4::perspective_rh(VERTICAL_FOV_RADIANS, 1280.0 / 720.0, Z_NEAR, Z_FAR)
                * Mat4::look_at_rh(eye, target, CAMERA_UP);
            let light = LIGHT_DIRECTION.normalized();
            let mut raw = matrix.to_cols_array().to_vec();
            raw.extend([
                [light.x, light.y, light.z, 0.0],
                [1.0, 1.0, 1.0, LIGHT_INTENSITY],
            ]);
            queue.write_buffer(&uniforms, 0, bytemuck::cast_slice(&raw));
            renderer.last_effect_instant =
                Some(Instant::now() - std::time::Duration::from_secs_f32(1.0 / 60.0));
            let mut encoder = device.create_command_encoder(&Default::default());
            renderer.render_world(
                &mut encoder,
                demo.render_source(),
                demo.render_boxes(),
                &frame.target_view,
                &frame.depth,
                &frame.depth_view,
                &frame.depth_copy,
                &frame.depth_copy_view,
                1280,
                720,
                1280.0 / 720.0,
                wgpu::Color {
                    r: 0.01444,
                    g: 0.01444,
                    b: 0.01444,
                    a: 1.0,
                },
                ParticleDisplayMode::Soil,
            );
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("Excavator benchmark mesh pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &frame.target_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &frame.depth_view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                mesh.draw(&mut pass, &bind);
            }
            queue.submit(Some(encoder.finish()));
            device.poll(wgpu::PollType::Wait).unwrap();
            if index > 10 {
                times.push(start.elapsed().as_secs_f64() * 1000.0);
            }
            if schedule.get(index + 1).is_none_or(|next| next.0 != stage) {
                let capture = match stage {
                    "settled" => Some(4059),
                    "held" => Some(4359),
                    "carried" => Some(4360),
                    "dumped" => Some(4361),
                    _ => None,
                };
                if let Some(number) = capture {
                    save_profile_frame(&device, &queue, &frame, number);
                }
            }
        }
        times.sort_by(f64::total_cmp);
        eprintln!(
            "EXCAVATOR DEM+render 2048, 1280x720: median {:.3}ms p95 {:.3}ms",
            times[times.len() / 2],
            times[times.len() * 95 / 100]
        );
        let particles = demo.snapshot();
        assert!(particles.iter().all(|p| p
            .position
            .iter()
            .chain(&p.velocity)
            .all(|v| v.is_finite())));
        assert!(particles.iter().all(|p| p.position[1] > -0.15));
        assert!(
            machine.position.x > -3.2,
            "scripted drive did not move the excavator"
        );
        let surface: Vec<[f32; 4]> =
            read_typed(&device, &queue, &renderer.soil_surface_state_buffer);
        assert!(
            surface.iter().any(|cell| cell[1] > 0.5),
            "excavator scene lost realistic soil surface"
        );
    }

    /// Explicit local benchmark, excluded from the regular correctness suite.
    #[test]
    #[ignore = "8192 live GPU deposition plus renderer benchmark"]
    fn profile_gpu_deposition_8192() {
        let (device, queue) = test_device("8192-grain deposition benchmark").expect("GPU required");
        let mut renderer =
            ParticleGpuRenderer::new(&device, &queue, wgpu::TextureFormat::Bgra8UnormSrgb);
        let frame = offscreen_frame(&device, 1280, 720);
        let mut demo = crate::particles::ParticleDemo::gpu_pouring(
            &device,
            &queue,
            crate::editor::SimulationConfig {
                particle_count: 8192,
                ..crate::editor::SimulationConfig::DEFAULT
            },
        );
        let mut times = Vec::new();
        let mut settled_start = Vec::new();
        for index in 0..6600 {
            let start = Instant::now();
            demo.step_many(simp_particles::DEFAULT_STEP_SECONDS, 8);
            renderer.last_effect_instant =
                Some(Instant::now() - std::time::Duration::from_secs_f32(1.0 / 60.0));
            let mut encoder =
                device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            renderer.render_world(
                &mut encoder,
                demo.render_source(),
                demo.render_boxes(),
                &frame.target_view,
                &frame.depth,
                &frame.depth_view,
                &frame.depth_copy,
                &frame.depth_copy_view,
                1280,
                720,
                1280.0 / 720.0,
                wgpu::Color::BLACK,
                ParticleDisplayMode::Soil,
            );
            queue.submit(Some(encoder.finish()));
            device.poll(wgpu::PollType::Wait).unwrap();
            times.push(start.elapsed().as_secs_f64() * 1000.0);
            if index == 6000 {
                settled_start = demo.snapshot();
            }
            if index == 6599 {
                save_profile_frame(&device, &queue, &frame, 8192);
            }
        }
        let particles = demo.snapshot();
        let bounds = |axis: usize| {
            let lo = particles
                .iter()
                .map(|p| p.position[axis])
                .fold(f32::INFINITY, f32::min);
            let hi = particles
                .iter()
                .map(|p| p.position[axis])
                .fold(f32::NEG_INFINITY, f32::max);
            (lo, hi)
        };
        let vmax = particles
            .iter()
            .map(Particle::speed)
            .fold(0.0_f32, f32::max);
        eprintln!(
            "DEPOSITION count={} x={:?} y={:?} z={:?} vmax={vmax}",
            particles.len(),
            bounds(0),
            bounds(1),
            bounds(2)
        );
        for (name, range) in [("feeding", 1800..4800), ("settled", 6000..6600)] {
            let mut values = times[range].to_vec();
            values.sort_by(f64::total_cmp);
            eprintln!(
                "{name}: median {:.3}ms p95 {:.3}ms",
                values[values.len() / 2],
                values[values.len() * 95 / 100]
            );
        }
        let mut movement: Vec<f32> = particles
            .iter()
            .zip(&settled_start)
            .map(|(a, b)| {
                a.position
                    .iter()
                    .zip(b.position)
                    .map(|(x, y)| (x - y).powi(2))
                    .sum::<f32>()
                    .sqrt()
            })
            .collect();
        movement.sort_by(f32::total_cmp);
        eprintln!(
            "settled displacement 10s: p95={}m max={}m",
            movement[movement.len() * 95 / 100],
            movement.last().unwrap()
        );
        assert!(
            movement[movement.len() * 95 / 100] < 0.02,
            "bulk pile keeps flowing after deposition"
        );
        assert_eq!(particles.len(), 8192);
        assert!(particles.iter().all(|p| p
            .position
            .iter()
            .chain(&p.velocity)
            .all(|v| v.is_finite())));
        assert!(bounds(1).1 > 1.0, "pile did not grow vertically");
    }

    #[test]
    #[ignore = "manual 1280x720 render benchmark; run release with --nocapture"]
    fn profile_sparse_grain_render() {
        let (device, queue) =
            test_device("sparse-grain render benchmark").expect("benchmark needs a GPU");
        let mut renderer =
            ParticleGpuRenderer::new(&device, &queue, wgpu::TextureFormat::Bgra8UnormSrgb);
        let frame = offscreen_frame(&device, 1280, 720);
        let material = simp_particles::SoilMaterial::DRY_SOIL;
        let mut particles = simp_particles::cohesive_clod(2048, 0.065, &material, 0.0).particles;
        // A sparse cloud is the worst case for the new grain mesh, without DEM cost.
        for (i, p) in particles.iter_mut().enumerate() {
            p.position = [
                (i % 64) as f32 * 0.17 - 5.4,
                0.2 + ((i / 64) % 4) as f32 * 0.20,
                (i / 256) as f32 * 0.42 - 1.5,
            ];
            p.velocity = [0.0; 3];
        }
        let boxes = [RenderBox {
            center: Vec3::new(0.0, -0.22, 0.0),
            orientation: crate::math::Quat::IDENTITY,
            half_extents: Vec3::new(12.0, 0.22, 12.0),
            albedo_srgb: crate::particles::GROUND_ALBEDO_SRGB,
        }];
        let mut samples = Vec::new();
        for index in 0..100 {
            let start = Instant::now();
            let mut encoder =
                device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            renderer.render_world(
                &mut encoder,
                ParticleRenderSource::Cpu(&particles),
                &boxes,
                &frame.target_view,
                &frame.depth,
                &frame.depth_view,
                &frame.depth_copy,
                &frame.depth_copy_view,
                1280,
                720,
                1280.0 / 720.0,
                wgpu::Color::BLACK,
                ParticleDisplayMode::Soil,
            );
            queue.submit(Some(encoder.finish()));
            device.poll(wgpu::PollType::Wait).expect("GPU wait failed");
            if index >= 20 {
                samples.push(start.elapsed().as_secs_f64() * 1000.0);
            }
        }
        samples.sort_by(f64::total_cmp);
        eprintln!(
            "1280x720 sparse 2048 render: median={:.3}ms p95={:.3}ms",
            samples[samples.len() / 2],
            samples[samples.len() * 95 / 100]
        );

        // End-to-end workload: real GPU DEM (8 x 480 Hz steps) and the actual renderer.
        let clod = simp_particles::cohesive_clod(2048, 0.065, &material, 0.0);
        let mut world = simp_particles::gpu::GpuParticleWorld::new_with_bonds(
            &device,
            &queue,
            &clod.particles,
            &clod.bonds,
            &material,
            &[simp_particles::ground(0.0)],
        );
        renderer.reset_effects();
        let mut frame_times = Vec::new();
        for index in 0..360 {
            let start = Instant::now();
            world.step_many(simp_particles::DEFAULT_STEP_SECONDS, 8);
            renderer.last_effect_instant =
                Some(Instant::now() - std::time::Duration::from_secs_f32(1.0 / 60.0));
            let mut encoder =
                device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            renderer.render_world(
                &mut encoder,
                ParticleRenderSource::Gpu {
                    buffer: world.particle_buffer(),
                    count: 2048,
                },
                &boxes,
                &frame.target_view,
                &frame.depth,
                &frame.depth_view,
                &frame.depth_copy,
                &frame.depth_copy_view,
                1280,
                720,
                1280.0 / 720.0,
                wgpu::Color::BLACK,
                ParticleDisplayMode::Soil,
            );
            queue.submit(Some(encoder.finish()));
            device.poll(wgpu::PollType::Wait).expect("GPU wait failed");
            frame_times.push(start.elapsed().as_secs_f64() * 1000.0);
            if [25, 55, 359].contains(&index) {
                save_profile_frame(&device, &queue, &frame, index);
            }
        }
        for (phase, range) in [("fall", 5..35), ("impact", 35..95), ("settled", 300..360)] {
            let mut times = frame_times[range].to_vec();
            times.sort_by(f64::total_cmp);
            eprintln!(
                "GPU DEM + render {phase}: median={:.3}ms p95={:.3}ms",
                times[times.len() / 2],
                times[times.len() * 95 / 100]
            );
        }
        eprintln!(
            "settled sleeping={}/2048 active_bonds={}",
            world.sleeping_count(),
            world.active_bond_count()
        );
    }

    fn save_profile_frame(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        frame: &OffscreenFrame,
        index: usize,
    ) {
        let row = 1280 * 4;
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Profile screenshot"),
            size: (row * 720) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        encoder.copy_texture_to_buffer(
            frame._target.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row),
                    rows_per_image: Some(720),
                },
            },
            wgpu::Extent3d {
                width: 1280,
                height: 720,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(Some(encoder.finish()));
        let (sender, receiver) = std::sync::mpsc::channel();
        staging.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            sender.send(r).unwrap();
        });
        device.poll(wgpu::PollType::Wait).unwrap();
        receiver.recv().unwrap().unwrap();
        let pixels = staging.slice(..).get_mapped_range();
        let mut bmp = vec![0u8; 54];
        bmp[0..2].copy_from_slice(b"BM");
        bmp[2..6].copy_from_slice(&(54 + row * 720).to_le_bytes());
        bmp[10..14].copy_from_slice(&54u32.to_le_bytes());
        bmp[14..18].copy_from_slice(&40u32.to_le_bytes());
        bmp[18..22].copy_from_slice(&1280i32.to_le_bytes());
        bmp[22..26].copy_from_slice(&(-720i32).to_le_bytes());
        bmp[26..28].copy_from_slice(&1u16.to_le_bytes());
        bmp[28..30].copy_from_slice(&32u16.to_le_bytes());
        bmp.extend_from_slice(&pixels);
        std::fs::write(format!("target/profile-soil-{index}.bmp"), bmp).unwrap();
    }

    #[test]
    fn soil_surface_starts_before_impact_instead_of_popping_in_later() {
        assert!(!soil_surface_ready(0.0));
        assert!(!soil_surface_ready(SOIL_SURFACE_SETTLE_SECONDS - 0.01));
        assert!(soil_surface_ready(SOIL_SURFACE_SETTLE_SECONDS));
        const {
            assert!(
                SOIL_SURFACE_SETTLE_SECONDS < 0.30,
                "the soil skin must already be tracking impact before even a 0.5 m drop lands"
            );
            assert!(SOIL_SURFACE_RISE_RATE > SOIL_SURFACE_FALL_RATE);
        }
    }

    fn test_device(label: &str) -> Option<(wgpu::Device, wgpu::Queue)> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::from_env_or_default());
        let Some(adapter) =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                compatible_surface: None,
            }))
            .ok()
        else {
            simp_particles::gpu::test_support::allow_skip(label, "no compute adapter");
            return None;
        };
        let Some(device) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("SIMP Engine visual-surface test device"),
            required_features: wgpu::Features::empty(),
            required_limits: simp_particles::gpu::compute_device_limits(&adapter),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        }))
        .ok() else {
            simp_particles::gpu::test_support::allow_skip(label, "no compute device");
            return None;
        };
        Some(device)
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
        let Some((device, queue)) = test_device("visual soil-surface test") else {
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
            crate::particle_view::ParticleDisplayMode::Soil,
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

    #[test]
    fn gpu_soil_surface_follows_machine_focus_and_discards_old_history() {
        use crate::excavator::Excavator;

        let Some((device, queue)) = test_device("moving soil-surface focus test") else {
            return;
        };
        let mut renderer =
            ParticleGpuRenderer::new(&device, &queue, wgpu::TextureFormat::Bgra8UnormSrgb);
        let frame = offscreen_frame(&device, 256, 256);
        let mut particles =
            simp_particles::pour_pile(1_024, 0.065, &simp_particles::SoilMaterial::default(), 0.0);
        let place = |particles: &mut [Particle], center: Vec3, spacing: f32| {
            for (index, particle) in particles.iter_mut().enumerate() {
                particle.position = [
                    center.x + (index % 32) as f32 * spacing - 16.0 * spacing,
                    0.065,
                    center.z + (index / 32) as f32 * spacing - 16.0 * spacing,
                ];
                particle.velocity = [0.0; 3];
            }
        };

        let mut machine = Excavator {
            position: Vec3::new(6.0, 0.0, -5.0),
            ..Excavator::default()
        };
        let old_focus = align_soil_focus([machine.position.x, machine.position.z]);
        place(&mut particles, machine.position, 0.105);
        renderer.set_excavatable_soil(true);
        renderer.set_soil_barriers(Some(&machine));
        renderer.last_particle_count = Some(particles.len());
        renderer.pending_reset = false;
        renderer.effect_time = SOIL_SURFACE_SETTLE_SECONDS + 0.1;
        render_test_frame(
            &device,
            &queue,
            &mut renderer,
            &particles,
            &frame,
            ParticleDisplayMode::Soil,
        );
        let density = read_u32(&device, &queue, &renderer.soil_surface_density_buffer);
        let occupied_first = density.iter().filter(|value| **value > 0).count();
        assert!(
            occupied_first > 1_500,
            "the tracked field did not follow the machine to its far work position"
        );
        let state = read_typed::<[f32; 4]>(&device, &queue, &renderer.soil_surface_state_buffer);
        let stale_slot = state
            .iter()
            .enumerate()
            .find_map(|(slot, cell)| {
                let col = (slot % SOIL_SURFACE_GRID_SIZE as usize) as i32;
                let row = (slot / SOIL_SURFACE_GRID_SIZE as usize) as i32;
                (cell[1] > 0.5 && ((col - 96).abs() > 8 || (row - 96).abs() > 8)).then_some(slot)
            })
            .expect("the first focus did not build soil history away from the centre");
        assert!(
            state[stale_slot][1] > 0.5,
            "the first focus did not build soil history to discard"
        );

        machine.position.x += 2.0;
        let new_focus = align_soil_focus([machine.position.x, machine.position.z]);
        assert_ne!(old_focus, new_focus);
        place(&mut particles, machine.position, 0.01);
        renderer.set_soil_barriers(Some(&machine));
        // This test isolates the visual heightfield; bucket/chassis occlusion is covered by
        // the dedicated steel-barrier regression.
        renderer.soil_barriers = [[[0.0; 4]; 3]; 8];
        render_test_frame(
            &device,
            &queue,
            &mut renderer,
            &particles,
            &frame,
            ParticleDisplayMode::Soil,
        );
        let state = read_typed::<[f32; 4]>(&device, &queue, &renderer.soil_surface_state_buffer);
        assert!(
            state[stale_slot][1] < 0.01,
            "soil history survived a focus shift at a cell that no grain occupies"
        );
        let center_slot = 96 * SOIL_SURFACE_GRID_SIZE as usize + 96;
        assert!(
            state[center_slot][1] > 0.5,
            "the new focus did not start empty and fill from current grains"
        );
    }

    // ------------------------------------------------------------------------------------
    // Hybrid soil classification and impact-debris tests.
    // ------------------------------------------------------------------------------------

    fn test_particle_at(position: [f32; 3], velocity: [f32; 3], index: u32) -> Particle {
        let mut particle = Particle::new(position, velocity, HYBRID_NOMINAL_RADIUS, 1.0);
        particle.clump_seed = simp_particles::clump_seed_for_index(index);
        particle
    }

    fn read_bytes(device: &wgpu::Device, queue: &wgpu::Queue, source: &wgpu::Buffer) -> Vec<u8> {
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Hybrid test readback"),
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
            .expect("failed to wait for hybrid readback");
        receiver
            .recv()
            .expect("hybrid map callback dropped")
            .expect("failed to map hybrid buffer");
        let bytes = slice.get_mapped_range().to_vec();
        staging.unmap();
        bytes
    }

    fn read_typed<T: Pod>(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        source: &wgpu::Buffer,
    ) -> Vec<T> {
        bytemuck::cast_slice::<u8, T>(&read_bytes(device, queue, source)).to_vec()
    }

    struct OffscreenFrame {
        _target: wgpu::Texture,
        target_view: wgpu::TextureView,
        depth: wgpu::Texture,
        depth_view: wgpu::TextureView,
        depth_copy: wgpu::Texture,
        depth_copy_view: wgpu::TextureView,
    }

    fn offscreen_frame(device: &wgpu::Device, width: u32, height: u32) -> OffscreenFrame {
        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Hybrid test target"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Bgra8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let target_view = target.create_view(&wgpu::TextureViewDescriptor::default());
        let make_depth = |label| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width,
                    height,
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
        let depth = make_depth("Hybrid test depth");
        let depth_copy = make_depth("Hybrid test depth copy");
        let depth_view = depth.create_view(&wgpu::TextureViewDescriptor::default());
        let depth_copy_view = depth_copy.create_view(&wgpu::TextureViewDescriptor::default());
        OffscreenFrame {
            _target: target,
            target_view,
            depth,
            depth_view,
            depth_copy,
            depth_copy_view,
        }
    }

    fn render_test_frame(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        renderer: &mut ParticleGpuRenderer,
        particles: &[Particle],
        frame: &OffscreenFrame,
        mode: ParticleDisplayMode,
    ) {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        renderer.render_world(
            &mut encoder,
            ParticleRenderSource::Cpu(particles),
            &[],
            &frame.target_view,
            &frame.depth,
            &frame.depth_view,
            &frame.depth_copy,
            &frame.depth_copy_view,
            256,
            256,
            1.0,
            wgpu::Color::BLACK,
            mode,
        );
        queue.submit(Some(encoder.finish()));
        device.poll(wgpu::PollType::Wait).expect("GPU wait failed");
    }

    fn read_instance_count(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        buffer: &wgpu::Buffer,
    ) -> u32 {
        read_u32(device, queue, buffer)[1]
    }

    const NORMAL_PROBE_PARTICLE: &str = r#"
struct NormalProbe {
    position: vec4<f32>,
    normal: vec4<f32>,
};
@group(0) @binding(2) var<storage, read_write> normal_probe: array<NormalProbe>;

@compute @workgroup_size(1)
fn probe_particle_normals() {
    let axes = array<vec3<f32>, 6>(
        vec3<f32>(1.0, 0.0, 0.0),
        vec3<f32>(-1.0, 0.0, 0.0),
        vec3<f32>(0.0, 1.0, 0.0),
        vec3<f32>(0.0, -1.0, 0.0),
        vec3<f32>(0.0, 0.0, 1.0),
        vec3<f32>(0.0, 0.0, -1.0),
    );
    let tilts = array<vec3<f32>, 4>(
        vec3<f32>(0.0, 0.0, 0.0),
        vec3<f32>(0.03, 0.04, 0.05),
        vec3<f32>(-0.06, 0.02, -0.03),
        vec3<f32>(0.01, -0.07, 0.02),
    );
    let particle = Particle(
        vec3<f32>(0.0),
        1.0,
        vec3<f32>(0.0),
        1.0,
        vec4<f32>(0.0, 0.0, 0.0, 1.0),
        vec3<f32>(0.0),
        7u,
    );
    var output = 0u;
    for (var sample = 0u; sample < 2u; sample = sample + 1u) {
        let appearance = Appearance(
            0x12345678u + sample * 0x1000u,
            sample * 2u,
            1.0,
            1.0,
        );
        for (var a = 0u; a < 6u; a = a + 1u) {
            for (var t = 0u; t < 4u; t = t + 1u) {
                let unit = normalize(axes[a] + tilts[t]);
                let local = particle_local_position(unit, particle.clump_seed, appearance);
                let world = particle_world_position(local, particle, appearance);
                let normal = particle_world_normal(unit, unit, particle, appearance);
                normal_probe[output] = NormalProbe(
                    vec4<f32>(world, length(world)),
                    vec4<f32>(normal, length(normal)),
                );
                output = output + 1u;
            }
        }
    }
}
"#;

    const NORMAL_PROBE_CLOD: &str = r#"
struct NormalProbe {
    position: vec4<f32>,
    normal: vec4<f32>,
};
@group(0) @binding(2) var<storage, read_write> normal_probe: array<NormalProbe>;

@compute @workgroup_size(1)
fn probe_clod_normals() {
    let axes = array<vec3<f32>, 6>(
        vec3<f32>(1.0, 0.0, 0.0),
        vec3<f32>(-1.0, 0.0, 0.0),
        vec3<f32>(0.0, 1.0, 0.0),
        vec3<f32>(0.0, -1.0, 0.0),
        vec3<f32>(0.0, 0.0, 1.0),
        vec3<f32>(0.0, 0.0, -1.0),
    );
    let tilts = array<vec3<f32>, 4>(
        vec3<f32>(0.0, 0.0, 0.0),
        vec3<f32>(0.03, 0.04, 0.05),
        vec3<f32>(-0.06, 0.02, -0.03),
        vec3<f32>(0.01, -0.07, 0.02),
    );
    let instance = ClodInstance(
        vec4<f32>(0.0, 0.0, 0.0, 1.0),
        vec4<f32>(1.0, 0.0, 0.0, 1.0),
        vec4<f32>(0.0, 1.0, 0.0, 1.0),
        vec4<f32>(0.0, 0.0, 1.0, 1.0),
        vec4<u32>(7u, 0u, 0u, 0u),
        vec4<f32>(0.0),
    );
    var output = 0u;
    for (var a = 0u; a < 6u; a = a + 1u) {
        for (var t = 0u; t < 4u; t = t + 1u) {
            let unit = normalize(axes[a] + tilts[t]);
            let surface = clod_surface(unit, instance, 7u);
            let world = clod_world_position(surface.local, instance);
            let normal = clod_world_normal(surface.normal, instance);
            normal_probe[output] = NormalProbe(
                vec4<f32>(world, length(world)),
                vec4<f32>(normal, length(normal)),
            );
            output = output + 1u;
        }
    }
}
"#;

    fn run_normal_probe(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        source: String,
        entry_point: &str,
        output_count: usize,
    ) -> Vec<[f32; 8]> {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Normal-basis probe"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let output_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Normal-basis probe output layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Normal-basis probe pipeline layout"),
            bind_group_layouts: &[&output_layout],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Normal-basis probe pipeline"),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some(entry_point),
            compilation_options: Default::default(),
            cache: None,
        });
        let output = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Normal-basis probe output"),
            size: (output_count * size_of::<[f32; 8]>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Normal-basis probe bind group"),
            layout: &output_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 2,
                resource: output.as_entire_binding(),
            }],
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        queue.submit(Some(encoder.finish()));
        device.poll(wgpu::PollType::Wait).expect("GPU wait failed");
        read_typed::<[f32; 8]>(device, queue, &output)
    }

    #[test]
    fn work_zone_field_and_shadow_follow_machine_and_cover_contact_boxes() {
        use crate::excavator::{Excavator, DRIVE_LIMIT, WORK_ZONE_HALF_EXTENT};
        let positions = [
            [0.0, 0.0],
            [DRIVE_LIMIT, DRIVE_LIMIT],
            [-DRIVE_LIMIT, DRIVE_LIMIT],
            [DRIVE_LIMIT, -DRIVE_LIMIT],
            [-DRIVE_LIMIT, -DRIVE_LIMIT],
        ];
        let headings = [
            0.0,
            std::f32::consts::FRAC_PI_2,
            std::f32::consts::PI,
            3.0 * std::f32::consts::FRAC_PI_2,
        ];
        for [x, z] in positions {
            for heading in headings {
                for boom in 0..=6 {
                    for stick in 0..=6 {
                        for bucket in 0..=6 {
                            let machine = Excavator {
                                position: Vec3::new(x, 0.0, z),
                                heading,
                                boom: -0.9 + 1.45 * boom as f32 / 6.0,
                                stick: -1.3 + 1.85 * stick as f32 / 6.0,
                                bucket: -1.35 + 2.5 * bucket as f32 / 6.0,
                                ..Excavator::default()
                            };
                            let focus = align_soil_focus([machine.position.x, machine.position.z]);
                            let shadow = shadow_view_projection(focus);
                            for (pose, half) in machine.contact_boxes() {
                                for sx in [-1.0, 1.0] {
                                    for sy in [-1.0, 1.0] {
                                        for sz in [-1.0, 1.0] {
                                            let world = pose.point(Vec3::new(
                                                half.x * sx,
                                                half.y * sy,
                                                half.z * sz,
                                            ));
                                            assert!(
                                                (world.x - focus[0]).abs()
                                                    <= WORK_ZONE_HALF_EXTENT + 1.0e-4
                                                    && (world.z - focus[1]).abs()
                                                        <= WORK_ZONE_HALF_EXTENT + 1.0e-4,
                                                "contact box left the soil field at position {:?}, heading {heading}: {world:?}",
                                                [x, z]
                                            );
                                            let clip = shadow * [world.x, world.y, world.z, 1.0];
                                            let ndc = [
                                                clip[0] / clip[3],
                                                clip[1] / clip[3],
                                                clip[2] / clip[3],
                                            ];
                                            assert!(
                                                clip[3] > 0.0
                                                    && ndc[0].abs() <= 1.0 + 1.0e-4
                                                    && ndc[1].abs() <= 1.0 + 1.0e-4
                                                    && (-1.0e-4..=1.0 + 1.0e-4).contains(&ndc[2]),
                                                "contact box left the shadow orthobox at position {:?}, heading {heading}: ndc {ndc:?}",
                                                [x, z]
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn gpu_normals_are_finite_and_outward_at_every_pole() {
        let Some((device, queue)) = test_device("normal-basis GPU test") else {
            return;
        };
        let particle_source = format!(
            "{}\n{}",
            include_str!("shaders/particle.wgsl"),
            NORMAL_PROBE_PARTICLE
        );
        let particle_samples = run_normal_probe(
            &device,
            &queue,
            particle_source,
            "probe_particle_normals",
            48,
        );
        for (index, sample) in particle_samples.iter().enumerate() {
            let position = [sample[0], sample[1], sample[2]];
            let normal = [sample[4], sample[5], sample[6]];
            assert!(
                sample.iter().all(|value| value.is_finite()),
                "particle sample {index} produced a non-finite position or normal: {sample:?}"
            );
            assert!(
                (0.40..=1.02).contains(&sample[3]),
                "particle sample {index} collapsed or escaped its contact-proxy silhouette: radius {}",
                sample[3]
            );
            assert!(
                (sample[7] - 1.0).abs() < 1.0e-3,
                "particle sample {index} is not a unit normal: {}",
                sample[7]
            );
            let outward =
                position[0] * normal[0] + position[1] * normal[1] + position[2] * normal[2];
            assert!(
                outward > 0.0,
                "particle sample {index} normal points into the grain: {outward}"
            );
        }

        let clod_source = format!(
            "{}\n{}\n{}",
            include_str!("shaders/soil_barrier.wgsl"),
            include_str!("shaders/hybrid_clod.wgsl"),
            NORMAL_PROBE_CLOD
        );
        let clod_samples = run_normal_probe(&device, &queue, clod_source, "probe_clod_normals", 24);
        for (index, sample) in clod_samples.iter().enumerate() {
            let position = [sample[0], sample[1], sample[2]];
            let normal = [sample[4], sample[5], sample[6]];
            assert!(
                sample.iter().all(|value| value.is_finite()),
                "clod sample {index} produced a non-finite position or normal: {sample:?}"
            );
            assert!(
                (0.75..=1.25).contains(&sample[3]),
                "clod sample {index} collapsed or inflated the silhouette: radius {}",
                sample[3]
            );
            assert!(
                (sample[7] - 1.0).abs() < 1.0e-3,
                "clod sample {index} is not a unit normal: {}",
                sample[7]
            );
            let outward =
                position[0] * normal[0] + position[1] * normal[1] + position[2] * normal[2];
            assert!(
                outward > 0.0,
                "clod sample {index} normal points into the clod: {outward}"
            );
        }
    }

    #[test]
    fn hybrid_parameters_are_consistent_with_the_shader_contract() {
        let params = hybrid_params_for(16_384);
        assert!(params.grid[0] > HYBRID_DENSITY_RADIUS);
        assert!(params.grid[2] > 0.0 && params.grid[2] < params.grid[0]);
        assert!((params.grid[1] * params.grid[0] - 1.0).abs() < 1.0e-6);
        assert!(params.grid[3] > 0.0 && params.grid[3] < 1.0);
        assert!(params.clods[0] >= 1.0 && params.clods[1] >= 0.0);
        assert_eq!(params.clods[2], HYBRID_LAND_SPEED);
        assert_eq!(params.clods[3], HYBRID_LAND_DEPTH);
        assert_eq!(params.hash[0], 16_384);
        assert_eq!(params.hash[1], 16_383);
        assert_ne!(params.hash[2], 0);
        assert_eq!(params.crumbs[0], CRUMB_CAPACITY as f32);
        assert_eq!(params.crumbs[1], MAX_CRUMB_EMISSIONS_PER_FRAME as f32);
        assert!(params.crumbs[2] > 0.0 && params.crumbs[3] > 0.0);
        assert!(params.crumb_dynamics[0] > 0.0 && params.crumb_dynamics[1] > 0.0);
        assert!(params.crumb_dynamics[2] > 0.0 && params.crumb_dynamics[2] < 1.0);
        // The table size used by the renderer is always a power of two so the shader can
        // mask bucket indices, and the hash buffer holds heads followed by one link per slot.
        for capacity in [HYBRID_INITIAL_CAPACITY, 8_192, 16_384] {
            let table = (capacity * 4).next_power_of_two().max(64);
            assert!(table.is_power_of_two());
            assert!(table > capacity);
            let params = hybrid_params_for(table);
            assert_eq!(params.hash[0] as usize, table);
            assert_eq!(params.hash[1] as usize, table - 1);
        }
    }

    #[test]
    fn gpu_display_modes_render_only_their_selected_layers() {
        let Some((device, queue)) = test_device("display-mode layer test") else {
            return;
        };
        let mut renderer =
            ParticleGpuRenderer::new(&device, &queue, wgpu::TextureFormat::Bgra8UnormSrgb);
        let frame = offscreen_frame(&device, 256, 256);
        let mut particles = Vec::new();
        for iz in 0..4u32 {
            for iy in 0..5u32 {
                for ix in 0..6u32 {
                    let index = particles.len() as u32;
                    particles.push(test_particle_at(
                        [
                            -1.0 + ix as f32 * 0.125,
                            0.4 + iy as f32 * 0.125,
                            -0.2 + iz as f32 * 0.125,
                        ],
                        [0.0; 3],
                        index,
                    ));
                }
            }
        }
        for sparse in 0..16u32 {
            let index = particles.len() as u32;
            particles.push(test_particle_at(
                [
                    0.2 + (sparse % 4) as f32 * 0.42,
                    0.4 + (sparse / 4) as f32 * 0.42,
                    0.9,
                ],
                [0.0; 3],
                index,
            ));
        }

        // Skip the in-flight skin delay and the first-frame effect reset so every layer is
        // eligible. The mode itself must be the only thing that selects the layers.
        renderer.last_particle_count = Some(particles.len());
        renderer.pending_reset = false;
        renderer.effect_time = SOIL_SURFACE_SETTLE_SECONDS + 0.1;

        let render_mode = |renderer: &mut ParticleGpuRenderer,
                           mode: ParticleDisplayMode|
         -> (u32, u32, u32, u32, u32) {
            render_test_frame(&device, &queue, renderer, &particles, &frame, mode);
            let heights = read_u32(&device, &queue, &renderer.soil_surface_heights_buffer);
            let density = read_u32(&device, &queue, &renderer.soil_surface_density_buffer);
            let populated_cells = heights.iter().filter(|height| **height != 0).count() as u32;
            let occupied_cells = density.iter().filter(|value| **value != 0).count() as u32;
            let sphere_instances = read_u32(&device, &queue, &renderer.bucket_indirect_buffer)
                .chunks_exact(5)
                .map(|args| args[1])
                .sum();
            (
                populated_cells,
                occupied_cells,
                sphere_instances,
                read_instance_count(&device, &queue, &renderer.clod_indirect_buffer),
                read_instance_count(&device, &queue, &renderer.billboard_indirect_buffer),
            )
        };

        // Mode 1: only the soil layer. It has volumetric clods, sparse billboards and the
        // settled heightfield skin, but no physical sphere instances.
        let (height_cells, density_cells, spheres, clods, billboards) =
            render_mode(&mut renderer, ParticleDisplayMode::Soil);
        assert!(height_cells > 0, "Soil mode must draw its heightfield skin");
        assert!(density_cells > 0, "Soil mode must populate skin occupancy");
        assert_eq!(spheres, 0, "Soil mode must hide the physical spheres");
        assert!(clods > 0, "Soil mode must draw clods");
        assert!(billboards > 0, "Soil mode must draw sparse billboards");

        // Mode 2: only the physical spheres. Rendering this frame clears the renderer-owned
        // soil buffers and must not splat or classify them again, and the dust/skin draws are
        // gated off in the render passes as well.
        let (height_cells, density_cells, spheres, clods, billboards) =
            render_mode(&mut renderer, ParticleDisplayMode::Spheres);
        assert_eq!(
            height_cells, 0,
            "Spheres mode must not populate the soil skin"
        );
        assert_eq!(
            density_cells, 0,
            "Spheres mode must not populate soil occupancy"
        );
        assert!(spheres > 0, "Spheres mode must draw physical spheres");
        assert_eq!(clods, 0, "Spheres mode must hide clods");
        assert_eq!(billboards, 0, "Spheres mode must hide billboards");

        // Mode 3: both layers together.
        let (height_cells, density_cells, spheres, clods, billboards) =
            render_mode(&mut renderer, ParticleDisplayMode::Both);
        assert!(height_cells > 0, "Both mode must draw the soil skin");
        assert!(density_cells > 0, "Both mode must populate skin occupancy");
        assert!(spheres > 0, "Both mode must draw physical spheres");
        assert!(clods > 0, "Both mode must draw clods");
        assert!(billboards > 0, "Both mode must draw sparse billboards");
        for preset in [
            ParticleVisualPreset::Sand,
            ParticleVisualPreset::WetSand,
            ParticleVisualPreset::Gravel,
            ParticleVisualPreset::Soil,
        ] {
            renderer.set_visual_preset(preset);
            let (_, _, _, clods, grains) = render_mode(&mut renderer, ParticleDisplayMode::Soil);
            let appearances: Vec<ParticleAppearance> =
                read_typed(&device, &queue, &renderer.appearance_buffer);
            assert!(appearances.iter().all(|a| a.material == preset.material()));
            let frame = renderer.build_frame_uniform(
                1280,
                720,
                1280.0 / 720.0,
                0.0,
                particles.len() as u32,
            );
            assert_eq!(frame.counts[3], preset.material() as f32);
            if preset == ParticleVisualPreset::Gravel {
                assert_eq!(clods, 0, "gravel must stay discrete");
                assert!(grains > 0);
            }
        }
    }

    #[test]
    fn hybrid_gpu_classifies_dense_clods_and_sparse_billboards_from_live_positions() {
        let Some((device, queue)) = test_device("hybrid classification test") else {
            return;
        };
        let mut renderer =
            ParticleGpuRenderer::new(&device, &queue, wgpu::TextureFormat::Bgra8UnormSrgb);
        let frame = offscreen_frame(&device, 256, 256);
        let dense_count: u32 = 6 * 5 * 4;
        let sparse_count: u32 = 16;
        // A 6x5x4 dense lattice plus isolated grains far enough apart to be sparse. The same
        // grains are later spread out, so only their current positions change.
        let build = |dense_spacing: f32| -> Vec<Particle> {
            let mut particles = Vec::new();
            for iz in 0..4u32 {
                for iy in 0..5u32 {
                    for ix in 0..6u32 {
                        let index = particles.len() as u32;
                        particles.push(test_particle_at(
                            [
                                -1.0 + ix as f32 * dense_spacing,
                                1.5 + iy as f32 * dense_spacing,
                                -0.2 + iz as f32 * dense_spacing,
                            ],
                            [0.0, 1.0, 0.0],
                            index,
                        ));
                    }
                }
            }
            for sparse in 0..sparse_count {
                let index = particles.len() as u32;
                particles.push(test_particle_at(
                    [
                        0.2 + (sparse % 4) as f32 * 0.42,
                        1.5 + (sparse / 4) as f32 * 0.42,
                        0.9,
                    ],
                    [0.0, 1.0, 0.0],
                    index,
                ));
            }
            particles
        };
        let dense_particles = build(0.125);
        let spread_particles = build(0.36);
        let total = dense_particles.len() as u32;
        assert_eq!(total, dense_count + sparse_count);

        // In-flight frame: effect_time is still zero, so the delayed soil skin is not
        // allowed to form. The hybrid representation must already be complete.
        renderer.last_particle_count = Some(dense_particles.len());
        renderer.pending_reset = false;
        renderer.effect_time = 0.0;
        render_test_frame(
            &device,
            &queue,
            &mut renderer,
            &dense_particles,
            &frame,
            ParticleDisplayMode::Soil,
        );
        assert!(!soil_surface_ready(renderer.effect_time));

        let nodes: Vec<HybridNodeGpu> = read_typed(&device, &queue, &renderer.hybrid_nodes_buffer);
        let instances: Vec<ClodInstanceGpu> =
            read_typed(&device, &queue, &renderer.clod_instances_buffer);
        let clod_count = read_instance_count(&device, &queue, &renderer.clod_indirect_buffer);
        let billboard_count =
            read_instance_count(&device, &queue, &renderer.billboard_indirect_buffer);
        let billboard_list: Vec<u32> = read_typed(&device, &queue, &renderer.billboard_list_buffer);
        let clod_list: Vec<u32> = read_typed(&device, &queue, &renderer.clod_list_buffer);
        let dense = &nodes[..dense_count as usize];
        let sparse = &nodes[dense_count as usize..total as usize];

        assert!(dense
            .iter()
            .all(|node| node.flags & 1 != 0 && node.density >= HYBRID_MIN_DENSE_NEIGHBORS));
        assert!(sparse
            .iter()
            .all(|node| node.flags == 0 && node.cluster == u32::MAX));
        assert!(
            clod_count >= 2,
            "a dense group must produce several local clods, got {clod_count}"
        );
        assert!(
            clod_count < dense_count,
            "clods must group several grains, got {clod_count} for {dense_count}"
        );
        assert!(billboard_count >= sparse_count && billboard_count < total);
        let dense_members = dense
            .iter()
            .filter(|node| node.flags & 4 != 0 && node.cluster != u32::MAX)
            .count() as u32;
        assert!(dense_members >= dense_count / 2);

        // Every grain is accounted for exactly once: either inside an active fitted clod or
        // in the compacted billboard list.
        let mut covered = vec![false; total as usize];
        let mut members_total = 0u32;
        for &clod_index in clod_list.iter().take(clod_count as usize) {
            let instance = instances[clod_index as usize];
            assert_eq!(
                instance.identity[3], 1,
                "clod list only holds active instances"
            );
            assert!(instance.identity[2] >= 1);
            assert!(instance.center[..3].iter().all(|value| value.is_finite()));
            for axis in [instance.axis_x, instance.axis_y, instance.axis_z] {
                assert!(axis[..3].iter().all(|value| value.is_finite()));
                assert!(axis[3] > 0.0 && axis[3].is_finite());
            }
            let axis_x = Vec3::new(instance.axis_x[0], instance.axis_x[1], instance.axis_x[2]);
            let axis_y = Vec3::new(instance.axis_y[0], instance.axis_y[1], instance.axis_y[2]);
            assert!((axis_x.length() - 1.0).abs() < 1.0e-3);
            assert!(axis_x.dot(axis_y).abs() < 1.0e-3);
            // Fitted clods stay close to the dense group, not to a global scene centre.
            assert!(instance.center[0] > -1.4 && instance.center[0] < -0.3);
            assert!(instance.center[1] > 1.1 && instance.center[1] < 2.5);
            members_total += instance.identity[2];
        }
        for &index in billboard_list.iter().take(billboard_count as usize) {
            assert!(!covered[index as usize]);
            covered[index as usize] = true;
        }
        for index in 0..total {
            let node = nodes[index as usize];
            let in_active_clod = node.flags & 4 != 0
                && node.cluster != u32::MAX
                && instances[node.cluster as usize].identity[3] == 1;
            assert!(
                in_active_clod || covered[index as usize],
                "grain {index} is neither in an active clod nor a billboard"
            );
        }
        // Every grain is either covered by an active clod or drawn as a billboard. Dense
        // grains without a seed inside the claim radius fall back to billboards as well.
        assert_eq!(members_total, dense_members);
        assert_eq!(members_total + billboard_count, total);

        // Same grains pushed apart: the GPU reclassifies them from current positions, so
        // clods dissolve into billboards without any CPU readback.
        render_test_frame(
            &device,
            &queue,
            &mut renderer,
            &spread_particles,
            &frame,
            ParticleDisplayMode::Soil,
        );
        let spread_nodes: Vec<HybridNodeGpu> =
            read_typed(&device, &queue, &renderer.hybrid_nodes_buffer);
        assert!(spread_nodes[..total as usize]
            .iter()
            .all(|node| node.flags == 0 && node.cluster == u32::MAX));
        assert_eq!(
            read_instance_count(&device, &queue, &renderer.clod_indirect_buffer),
            0
        );
        assert_eq!(
            read_instance_count(&device, &queue, &renderer.billboard_indirect_buffer),
            total
        );

        // Back together again: clods form immediately, still with the soil skin locked out.
        render_test_frame(
            &device,
            &queue,
            &mut renderer,
            &dense_particles,
            &frame,
            ParticleDisplayMode::Soil,
        );
        assert!(!soil_surface_ready(renderer.effect_time));
        assert!(read_instance_count(&device, &queue, &renderer.clod_indirect_buffer) >= 2);
        let reformed_billboards =
            read_instance_count(&device, &queue, &renderer.billboard_indirect_buffer);
        assert!(reformed_billboards >= sparse_count && reformed_billboards < total);

        // Spheres is the original debug view: hybrid counters stay empty.
        render_test_frame(
            &device,
            &queue,
            &mut renderer,
            &dense_particles,
            &frame,
            ParticleDisplayMode::Spheres,
        );
        assert_eq!(
            read_instance_count(&device, &queue, &renderer.clod_indirect_buffer),
            0
        );
        assert_eq!(
            read_instance_count(&device, &queue, &renderer.billboard_indirect_buffer),
            0
        );

        // Both draws the hybrid representation and the physical sphere meshes together.
        render_test_frame(
            &device,
            &queue,
            &mut renderer,
            &dense_particles,
            &frame,
            ParticleDisplayMode::Both,
        );
        assert!(read_instance_count(&device, &queue, &renderer.clod_indirect_buffer) >= 2);
        let both_billboards =
            read_instance_count(&device, &queue, &renderer.billboard_indirect_buffer);
        assert!(both_billboards >= sparse_count && both_billboards < total);
    }

    #[test]
    fn hybrid_gpu_airborne_clods_become_soil_on_contact_without_a_blended_pose() {
        let Some((device, queue)) = test_device("clod landing test") else {
            return;
        };
        let mut renderer =
            ParticleGpuRenderer::new(&device, &queue, wgpu::TextureFormat::Bgra8UnormSrgb);
        let frame = offscreen_frame(&device, 256, 256);
        let mut particles = Vec::new();
        for iz in 0..4u32 {
            for iy in 0..5u32 {
                for ix in 0..6u32 {
                    let index = particles.len() as u32;
                    particles.push(test_particle_at(
                        [
                            -1.0 + ix as f32 * 0.125,
                            1.5 + iy as f32 * 0.125,
                            -0.2 + iz as f32 * 0.125,
                        ],
                        [0.0, -6.0, 0.0],
                        index,
                    ));
                }
            }
        }
        let total = particles.len() as u32;

        renderer.last_particle_count = Some(particles.len());
        renderer.pending_reset = false;
        renderer.effect_time = SOIL_SURFACE_SETTLE_SECONDS + 0.05;
        let render_airborne =
            |renderer: &mut ParticleGpuRenderer, particles: &[simp_particles::Particle]| {
                render_test_frame(
                    &device,
                    &queue,
                    renderer,
                    particles,
                    &frame,
                    ParticleDisplayMode::Soil,
                );
            };

        // A moving dense group above the floor is a volumetric clod. The "seen fast" bit is
        // remembered, but the landing bit must stay clear while it is still in flight.
        render_airborne(&mut renderer, &particles);
        let nodes: Vec<HybridNodeGpu> = read_typed(&device, &queue, &renderer.hybrid_nodes_buffer);
        let clods_airborne = read_instance_count(&device, &queue, &renderer.clod_indirect_buffer);
        let billboards_airborne =
            read_instance_count(&device, &queue, &renderer.billboard_indirect_buffer);
        assert!(
            clods_airborne >= 2,
            "airborne dense group must render clods"
        );
        assert!(billboards_airborne < total);
        assert!(nodes.iter().any(|node| node.reserved & 2 != 0));
        assert!(nodes.iter().all(|node| node.reserved & 1 == 0));

        // Ground contact on the next frame switches the representation immediately: every
        // fitted clod disappears in the same frame it lands, so no clod is ever blended into
        // the soil bed. Its grains are absorbed by the heightfield rather than becoming a
        // heap of loose billboards.
        for particle in &mut particles {
            particle.position[1] -= 1.5 - 0.065;
            particle.velocity = [0.0; 3];
        }
        renderer.last_effect_instant = Some(Instant::now() - std::time::Duration::from_millis(50));
        render_airborne(&mut renderer, &particles);
        let landed_nodes: Vec<HybridNodeGpu> =
            read_typed(&device, &queue, &renderer.hybrid_nodes_buffer);
        assert_eq!(
            read_instance_count(&device, &queue, &renderer.clod_indirect_buffer),
            0,
            "a landed clod must not keep rendering as a volumetric object"
        );
        let orphaned_dense = landed_nodes[..total as usize]
            .iter()
            .filter(|node| node.flags & 4 == 0)
            .count() as u32;
        assert!(orphaned_dense > 0 && orphaned_dense < total);
        assert_eq!(
            read_instance_count(&device, &queue, &renderer.billboard_indirect_buffer),
            orphaned_dense,
            "landed clod members must become soil, not loose billboards; only dense grains without a clod stay billboards"
        );
        assert!(landed_nodes.iter().any(|node| node.reserved & 1 != 0));
        let state: Vec<[f32; 4]> = read_typed(&device, &queue, &renderer.soil_surface_state_buffer);
        assert!(
            state.iter().any(|cell| cell[1] > 0.0),
            "the soil heightfield must start covering the landing site"
        );
        let landed_density = read_u32(&device, &queue, &renderer.soil_surface_density_buffer);
        assert!(
            landed_density.iter().any(|value| *value > 0),
            "landed grains must feed the soil heightfield on the impact frame"
        );

        // Once a clod has become soil it stays soil; snapping it back above the floor with a
        // fast velocity must not resurrect a volumetric clod.
        for particle in &mut particles {
            particle.position[1] += 2.0;
            particle.velocity = [0.0, 6.0, 0.0];
        }
        render_airborne(&mut renderer, &particles);
        assert_eq!(
            read_instance_count(&device, &queue, &renderer.clod_indirect_buffer),
            0,
            "a clod that has become soil must not switch representation again"
        );
        assert_eq!(
            read_instance_count(&device, &queue, &renderer.billboard_indirect_buffer),
            orphaned_dense,
            "soil from a landed clod must stay in the heightfield while it moves"
        );
        let moved_density = read_u32(&device, &queue, &renderer.soil_surface_density_buffer);
        assert!(
            moved_density.iter().any(|value| *value > 0),
            "fast soil from an already-landed clod must remain in the heightfield"
        );

        // A new particle world must not inherit the landed state or its smoothed heightfield.
        for particle in &mut particles {
            particle.position[1] += 2.0;
            particle.velocity = [0.0; 3];
        }
        renderer.reset_effects();
        render_airborne(&mut renderer, &particles);
        let reset_nodes: Vec<HybridNodeGpu> =
            read_typed(&device, &queue, &renderer.hybrid_nodes_buffer);
        let reset_state: Vec<[f32; 4]> =
            read_typed(&device, &queue, &renderer.soil_surface_state_buffer);
        assert!(reset_nodes
            .iter()
            .take(particles.len())
            .all(|node| node.reserved == 0));
        assert!(reset_state.iter().all(|cell| cell[1] == 0.0));
        assert!(read_instance_count(&device, &queue, &renderer.clod_indirect_buffer) >= 2);
    }

    #[test]
    fn steel_separates_bucket_soil_from_ground_skin_and_clods() {
        let Some((device, queue)) = test_device("steel-separated soil test") else {
            return;
        };
        let mut renderer =
            ParticleGpuRenderer::new(&device, &queue, wgpu::TextureFormat::Bgra8UnormSrgb);
        renderer.set_excavatable_soil(true);
        // Thin bucket bottom between two dense, stationary layers near the floor.
        renderer.soil_barriers[0] = [
            [0.0, 0.22, 0.0, 1.0],
            [0.5, 0.015, 0.5, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let particles: Vec<_> = (0..128)
            .map(|i| {
                test_particle_at(
                    [
                        (i % 8) as f32 * 0.125 - 0.44,
                        0.07 + (i / 64) as f32 * 0.30,
                        ((i / 8) % 8) as f32 * 0.125 - 0.44,
                    ],
                    [0.0; 3],
                    i,
                )
            })
            .collect();
        renderer.last_particle_count = Some(particles.len());
        renderer.pending_reset = false;
        renderer.effect_time = SOIL_SURFACE_SETTLE_SECONDS + 0.05;
        let frame = offscreen_frame(&device, 256, 256);
        render_test_frame(
            &device,
            &queue,
            &mut renderer,
            &particles,
            &frame,
            ParticleDisplayMode::Soil,
        );
        let nodes: Vec<HybridNodeGpu> = read_typed(&device, &queue, &renderer.hybrid_nodes_buffer);
        for layer in 0..2 {
            let start = layer * 64;
            let dense = nodes[start..start + 64]
                .iter()
                .filter(|n| n.flags & 1 != 0)
                .count();
            assert!(
                dense >= 60,
                "steel must not turn dense soil into individual grains: {dense}"
            );
            for node in &nodes[start..start + 64] {
                assert_eq!(
                    node.flags & 8 != 0,
                    layer == 1,
                    "only soil above the bottom is supported by steel"
                );
                if node.cluster != u32::MAX {
                    assert_eq!(
                        node.cluster as usize / 64,
                        layer,
                        "a clod must never claim across steel"
                    );
                }
            }
        }
        let instances: Vec<ClodInstanceGpu> =
            read_typed(&device, &queue, &renderer.clod_instances_buffer);
        assert!(
            instances[64..128]
                .iter()
                .filter(|c| c.identity[3] != 0)
                .count()
                >= 2,
            "bucket contents must retain volumetric soil clods"
        );
        let density = read_u32(&device, &queue, &renderer.soil_surface_density_buffer);
        assert!(
            density.iter().any(|v| *v > 0),
            "ground below steel must retain its soil skin"
        );
        let heights: Vec<[f32; 4]> =
            read_typed(&device, &queue, &renderer.soil_surface_state_buffer);
        assert!(
            heights.iter().filter(|c| c[1] > 0.5).all(|c| c[0] < 0.22),
            "bucket contents must not be projected into the ground heightfield"
        );
        let billboards = read_instance_count(&device, &queue, &renderer.billboard_indirect_buffer);
        assert!(
            billboards < 64,
            "nearby steel must not replace the soil renderer: {billboards}"
        );

        // An inclined plate with dense soil on each side must also separate clusters.
        // Raise both layers to keep them volumetric, and rotate the real OBB and grains.
        let angle = 0.6_f32;
        let rotation = crate::math::Quat::from_axis_angle(Vec3::new(0.0, 0.0, 1.0), angle);
        renderer.soil_barriers[0] = [
            [0.0, 1.22, 0.0, 1.0],
            [0.5, 0.015, 0.5, 0.0],
            [rotation.x, rotation.y, rotation.z, rotation.w],
        ];
        let tilted: Vec<_> = particles
            .iter()
            .map(|p| {
                let local = rotation.rotate_vec(Vec3::new(
                    p.position[0],
                    p.position[1] - 0.22,
                    p.position[2],
                ));
                let mut p = *p;
                p.position = [local.x, local.y + 1.22, local.z];
                p
            })
            .collect();
        render_test_frame(
            &device,
            &queue,
            &mut renderer,
            &tilted,
            &frame,
            ParticleDisplayMode::Soil,
        );
        let tilted_nodes: Vec<HybridNodeGpu> =
            read_typed(&device, &queue, &renderer.hybrid_nodes_buffer);
        for (i, node) in tilted_nodes[..128].iter().enumerate() {
            if node.cluster != u32::MAX {
                assert_eq!(
                    node.cluster as usize / 64,
                    i / 64,
                    "tilted steel must separate clods"
                );
            }
        }
        assert!(read_instance_count(&device, &queue, &renderer.clod_indirect_buffer) >= 4);
        assert!(read_instance_count(&device, &queue, &renderer.billboard_indirect_buffer) < 64);
    }

    #[test]
    fn excavator_soil_keeps_realistic_surface_and_lifted_clods_without_ghost_columns() {
        let Some((device, queue)) = test_device("excavatable soil test") else {
            return;
        };
        let mut renderer =
            ParticleGpuRenderer::new(&device, &queue, wgpu::TextureFormat::Bgra8UnormSrgb);
        renderer.set_excavatable_soil(true);
        let frame = offscreen_frame(&device, 256, 256);
        let mut particles = Vec::new();
        for z in 0..4 {
            for y in 0..5 {
                for x in 0..6 {
                    particles.push(test_particle_at(
                        [
                            -1.0 + x as f32 * 0.125,
                            0.065 + y as f32 * 0.125,
                            -0.2 + z as f32 * 0.125,
                        ],
                        [0.0; 3],
                        particles.len() as u32,
                    ));
                }
            }
        }
        renderer.last_particle_count = Some(particles.len());
        renderer.pending_reset = false;
        renderer.effect_time = SOIL_SURFACE_SETTLE_SECONDS + 0.05;
        render_test_frame(
            &device,
            &queue,
            &mut renderer,
            &particles,
            &frame,
            ParticleDisplayMode::Soil,
        );
        let ground: Vec<[f32; 4]> =
            read_typed(&device, &queue, &renderer.soil_surface_state_buffer);
        assert!(
            ground.iter().any(|cell| cell[1] > 0.5),
            "F4 must use the realistic soil surface"
        );
        let nodes: Vec<HybridNodeGpu> = read_typed(&device, &queue, &renderer.hybrid_nodes_buffer);
        assert!(nodes[..particles.len()]
            .iter()
            .any(|node| node.reserved & 1 != 0));
        assert_eq!(
            read_instance_count(&device, &queue, &renderer.clod_indirect_buffer),
            0
        );

        // A stopped raised bucket is the difficult case: speed filtering alone would leave
        // permanent hidden grains and draw a ground-to-bucket pillar under its contents.
        for particle in &mut particles {
            particle.position[1] += 2.0;
        }
        render_test_frame(
            &device,
            &queue,
            &mut renderer,
            &particles,
            &frame,
            ParticleDisplayMode::Soil,
        );
        assert!(
            read_instance_count(&device, &queue, &renderer.clod_indirect_buffer) >= 2,
            "lifted soil must reappear as realistic volumetric clods"
        );
        let lifted: Vec<[f32; 4]> =
            read_typed(&device, &queue, &renderer.soil_surface_state_buffer);
        assert!(
            lifted.iter().all(|cell| cell[1] == 0.0),
            "excavated columns must clear immediately"
        );
        let density = read_u32(&device, &queue, &renderer.soil_surface_density_buffer);
        assert!(
            density.iter().all(|value| *value == 0),
            "suspended soil must not make a heightfield pillar"
        );

        // Soil can be dropped back onto the ground without restarting the scene.
        for particle in &mut particles {
            particle.position[1] -= 2.0;
        }
        render_test_frame(
            &device,
            &queue,
            &mut renderer,
            &particles,
            &frame,
            ParticleDisplayMode::Soil,
        );
        let returned: Vec<[f32; 4]> =
            read_typed(&device, &queue, &renderer.soil_surface_state_buffer);
        assert!(returned.iter().any(|cell| cell[1] > 0.5));
        assert_eq!(
            read_instance_count(&device, &queue, &renderer.clod_indirect_buffer),
            0
        );
        render_test_frame(
            &device,
            &queue,
            &mut renderer,
            &particles,
            &frame,
            ParticleDisplayMode::Spheres,
        );
        let debug_surface: Vec<[f32; 4]> =
            read_typed(&device, &queue, &renderer.soil_surface_state_buffer);
        assert!(debug_surface.iter().all(|cell| cell[1] == 0.0));
    }

    #[test]
    fn hybrid_gpu_impact_crumbs_emit_from_velocity_change_and_clear_on_reset() {
        let Some((device, queue)) = test_device("hybrid crumb test") else {
            return;
        };
        let mut renderer =
            ParticleGpuRenderer::new(&device, &queue, wgpu::TextureFormat::Bgra8UnormSrgb);
        let frame = offscreen_frame(&device, 256, 256);
        let build = |velocity: [f32; 3], count: u32| -> Vec<Particle> {
            (0..count)
                .map(|index| {
                    let column = index % 16;
                    let row = (index / 16) % 16;
                    let layer = index / 256;
                    test_particle_at(
                        [
                            -0.9 + column as f32 * 0.12,
                            1.3 + row as f32 * 0.12 + layer as f32 * 0.3,
                            -0.3 + (index % 3) as f32 * 0.3,
                        ],
                        velocity,
                        index,
                    )
                })
                .collect()
        };
        let falling = build([0.0, -6.0, 0.0], 512);
        let stopped = build([0.0, 0.6, 0.0], 512);

        // First rendered frame after creation: a reset frame that only records the previous
        // velocities. No debris is emitted yet.
        render_test_frame(
            &device,
            &queue,
            &mut renderer,
            &falling,
            &frame,
            ParticleDisplayMode::Soil,
        );
        assert_eq!(
            read_u32(&device, &queue, &renderer.crumb_state_buffer),
            [0, 0]
        );
        let crumbs_before: Vec<CrumbGpu> =
            read_typed(&device, &queue, &renderer.crumb_particles_buffer);
        assert!(crumbs_before
            .iter()
            .all(|crumb| crumb.velocity_and_life[3] == 0.0));

        // Next frame the grains decelerate hard: the GPU compares the new DEM velocities
        // with the previous-frame history and emits a bounded burst of impact crumbs.
        render_test_frame(
            &device,
            &queue,
            &mut renderer,
            &stopped,
            &frame,
            ParticleDisplayMode::Soil,
        );
        let state = read_u32(&device, &queue, &renderer.crumb_state_buffer);
        // `state[0]` counts every candidate reservation; only the first `state[1]` slots
        // below the per-frame emission budget are actually written to the ring pool.
        assert!(state[0] >= MAX_CRUMB_EMISSIONS_PER_FRAME);
        assert_eq!(state[1], MAX_CRUMB_EMISSIONS_PER_FRAME);
        let crumbs: Vec<CrumbGpu> = read_typed(&device, &queue, &renderer.crumb_particles_buffer);
        let active: Vec<CrumbGpu> = crumbs
            .iter()
            .copied()
            .filter(|crumb| crumb.velocity_and_life[3] > 0.0)
            .collect();
        assert_eq!(active.len(), MAX_CRUMB_EMISSIONS_PER_FRAME as usize);
        for crumb in &active {
            assert!(crumb.position_and_size[..3]
                .iter()
                .all(|value| value.is_finite()));
            assert!(crumb.velocity_and_life[..3]
                .iter()
                .all(|value| value.is_finite()));
            assert!(crumb.angular_and_seed[..3]
                .iter()
                .all(|value| value.is_finite()));
            let size = crumb.position_and_size[3];
            assert!(
                size > HYBRID_NOMINAL_RADIUS * 0.2 && size < HYBRID_NOMINAL_RADIUS * 0.8,
                "crumb radius {size} must be a small fragment of a grain"
            );
            assert!(crumb.velocity_and_life[3] >= 0.7);
            // Emission starts at the impact site of a physical grain.
            assert!(crumb.position_and_size[0] > -1.3 && crumb.position_and_size[0] < 1.3);
            assert!(crumb.position_and_size[1] > 1.0 && crumb.position_and_size[1] < 3.6);
            let orientation = crumb.orientation;
            let norm = orientation.iter().map(|value| value * value).sum::<f32>();
            assert!((norm - 1.0).abs() < 1.0e-4);
        }

        // No deceleration on the next frame: no new crumbs, only the existing pool.
        render_test_frame(
            &device,
            &queue,
            &mut renderer,
            &stopped,
            &frame,
            ParticleDisplayMode::Both,
        );
        let state = read_u32(&device, &queue, &renderer.crumb_state_buffer);
        assert_eq!(state[0], 0, "no crumbs without a deceleration event");
        assert_eq!(state[1], MAX_CRUMB_EMISSIONS_PER_FRAME);
        let crumbs_after: Vec<CrumbGpu> =
            read_typed(&device, &queue, &renderer.crumb_particles_buffer);
        assert_eq!(
            crumbs_after
                .iter()
                .filter(|crumb| crumb.velocity_and_life[3] > 0.0)
                .count(),
            MAX_CRUMB_EMISSIONS_PER_FRAME as usize
        );

        // Renderer reset (new particle world): the pool, its cursor and the emission budget
        // are cleared, and the reset frame never inherits the old debris.
        renderer.reset_effects();
        render_test_frame(
            &device,
            &queue,
            &mut renderer,
            &stopped,
            &frame,
            ParticleDisplayMode::Soil,
        );
        assert_eq!(
            read_u32(&device, &queue, &renderer.crumb_state_buffer),
            [0, 0]
        );
        let crumbs_reset: Vec<CrumbGpu> =
            read_typed(&device, &queue, &renderer.crumb_particles_buffer);
        assert!(crumbs_reset
            .iter()
            .all(|crumb| crumb.velocity_and_life[3] == 0.0 && crumb.position_and_size[3] == 0.0));

        // A larger particle count grows every renderer-owned hybrid buffer together.
        let large: Vec<Particle> = (0..5_000u32)
            .map(|index| {
                test_particle_at(
                    [
                        -3.0 + (index % 50) as f32 * 0.12,
                        0.6 + ((index / 50) % 50) as f32 * 0.12,
                        (index / 2_500) as f32 * 0.10,
                    ],
                    [0.0, 0.0, 0.0],
                    index,
                )
            })
            .collect();
        render_test_frame(
            &device,
            &queue,
            &mut renderer,
            &large,
            &frame,
            ParticleDisplayMode::Soil,
        );
        assert_eq!(renderer.hybrid_capacity, 8_192);
        assert_eq!(renderer.hybrid_hash_table_size, 32_768);
        assert_eq!(renderer.appearance_capacity, 8_192);
        let grown_nodes: Vec<HybridNodeGpu> =
            read_typed(&device, &queue, &renderer.hybrid_nodes_buffer);
        assert!(grown_nodes[..5_000].iter().any(|node| node.flags & 4 != 0));
        assert!(read_instance_count(&device, &queue, &renderer.clod_indirect_buffer) > 0);
    }
}
