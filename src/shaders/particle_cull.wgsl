// Renderer-only particle culling and LOD bucket compaction.
//
// Reads the DEM particle buffer directly (no readback), rejects off-screen or sub-pixel
// grains, assigns a screen-space LOD and appends the particle index to one of six buckets:
// three LOD levels x {smooth grain, faceted rock}. The instance counts live inside the same
// buffer later consumed by draw_indexed_indirect; the renderer resets those counts by
// uploading the index-count template before this dispatch.

struct Particle {
    position: vec3<f32>,
    radius: f32,
    velocity: vec3<f32>,
    mass: f32,
    orientation: vec4<f32>,
    angular_velocity: vec3<f32>,
    clump_seed: u32,
}

struct Appearance {
    seed: u32,
    material: u32,
    size_scale: f32,
    flatness: f32,
}

// Prefix of ParticleFrameUniform through `counts`. The remaining fields (projection and
// materials) are not needed by the culling dispatch.
struct ParticleFramePrefix {
    view_proj: mat4x4<f32>,
    shadow_view_proj: mat4x4<f32>,
    camera_position: vec4<f32>,
    camera_right: vec4<f32>,
    camera_up: vec4<f32>,
    light_direction: vec4<f32>,
    light_color: vec4<f32>,
    viewport: vec4<f32>,
    lod: vec4<f32>,
    counts: vec4<f32>,
}

// Same 20-byte layout as wgpu::util::DrawIndexedIndirectArgs. `instance_count` is atomic on
// the compute side and is read as a plain count by the indirect draw command.
struct DrawIndirect {
    index_count: u32,
    instance_count: atomic<u32>,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
}

@group(0) @binding(0) var<uniform> frame: ParticleFramePrefix;

@group(1) @binding(0) var<storage, read> particles: array<Particle>;
@group(1) @binding(1) var<storage, read> appearances: array<Appearance>;
@group(1) @binding(2) var<storage, read_write> bucket_instances: array<u32>;
@group(1) @binding(3) var<storage, read_write> indirect: array<DrawIndirect>;

@compute @workgroup_size(64)
fn cull_particles(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let index = invocation.x;
    let count = u32(frame.counts.x);
    if (index >= count) {
        return;
    }

    let particle = particles[index];
    let clip = frame.view_proj * vec4<f32>(particle.position, 1.0);
    if (clip.w <= 0.0001) {
        return;
    }

    // frame.lod.w is cot(fov/2) * viewport_height * 0.5, so this is the projected radius
    // in physical pixels. LOD thresholds are compared against that screen-space size.
    let radius_px = particle.radius * frame.lod.w / clip.w;
    if (radius_px < frame.lod.z) {
        return;
    }

    let margin = vec2<f32>(
        2.0 * radius_px * frame.viewport.z,
        2.0 * radius_px * frame.viewport.w,
    );
    if (abs(clip.x) > clip.w * (1.0 + margin.x)
        || abs(clip.y) > clip.w * (1.0 + margin.y)) {
        return;
    }

    var lod = 2u;
    if (radius_px >= frame.lod.x) {
        lod = 0u;
    } else if (radius_px >= frame.lod.y) {
        lod = 1u;
    }

    // Smooth sphere for sand/soil, faceted icosphere for gravel/stone.
    let material = appearances[index].material;
    let family = select(0u, 1u, material >= 2u);
    let bucket = lod * 2u + family;
    let slot = atomicAdd(&indirect[bucket].instance_count, 1u);
    if (slot < count) {
        bucket_instances[bucket * count + slot] = index;
    }
}
