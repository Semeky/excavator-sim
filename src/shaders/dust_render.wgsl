// Renderer-owned dust billboards. This is a separate WGSL module from dust.wgsl so the
// vertex stage can bind dust as read-only storage while the compute simulation binds it
// read-write. Billboards are camera-facing, alpha blended, depth-tested and softened against
// the copied opaque scene depth.

struct ParticleFrame {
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
    projection: vec4<f32>,
}

struct DustParticle {
    // xyz position, w age in seconds
    position_and_age: vec4<f32>,
    // xyz velocity, w lifetime; a zero lifetime marks an inactive slot
    velocity_and_life: vec4<f32>,
    // x start size, y end size, z opacity, w seed
    size_opacity_seed: vec4<f32>,
    // rgb linear dust tint, a reserved
    tint: vec4<f32>,
}

@group(0) @binding(0) var<uniform> frame: ParticleFrame;
@group(1) @binding(0) var<storage, read> dust_particles: array<DustParticle>;
@group(2) @binding(0) var scene_depth: texture_depth_2d;

struct DustVertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) tint: vec3<f32>,
    @location(2) alpha: f32,
    @location(3) seed: f32,
    @location(4) age: f32,
}

@vertex
fn vs_dust(
    @builtin(vertex_index) vertex_index: u32,
    @builtin(instance_index) instance_index: u32,
) -> DustVertexOutput {
    var output: DustVertexOutput;
    output.clip_position = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    output.uv = vec2<f32>(0.0);
    output.tint = vec3<f32>(0.0);
    output.alpha = 0.0;
    output.seed = 0.0;
    output.age = 0.0;

    let dust = dust_particles[instance_index];
    let age = dust.position_and_age.w;
    let lifetime = dust.velocity_and_life.w;
    if (lifetime <= 0.0 || age >= lifetime) {
        return output;
    }

    let normalized_age = clamp(age / lifetime, 0.0, 1.0);
    let size = mix(
        dust.size_opacity_seed.x,
        dust.size_opacity_seed.y,
        smoothstep(0.0, 1.0, normalized_age),
    );
    let corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, 1.0),
    );
    let corner = corners[vertex_index];
    let center = dust.position_and_age.xyz;
    let world_position = center
        + frame.camera_right.xyz * (corner.x * size)
        + frame.camera_up.xyz * (corner.y * size);

    output.clip_position = frame.view_proj * vec4<f32>(world_position, 1.0);
    output.uv = corner;
    output.tint = dust.tint.rgb;
    output.seed = dust.size_opacity_seed.w;
    output.age = normalized_age;
    let fade_in = smoothstep(0.0, 0.08, normalized_age);
    let fade_out = pow(max(1.0 - normalized_age, 0.0), 1.35);
    output.alpha = dust.size_opacity_seed.z * fade_in * fade_out;
    return output;
}

@fragment
fn fs_dust(input: DustVertexOutput) -> @location(0) vec4<f32> {
    if (input.alpha <= 0.001) {
        discard;
    }

    let radius = length(input.uv);
    let radial = 1.0 - smoothstep(0.08, 1.0, radius);
    let cloud = 0.72 + 0.28
        * sin(input.uv.x * 5.3 + input.seed * 0.11 + input.age * 2.4)
        * cos(input.uv.y * 4.7 - input.seed * 0.07 + input.age * 1.7);
    let alpha = input.alpha * radial * radial * clamp(cloud, 0.35, 1.0);
    if (alpha <= 0.001) {
        discard;
    }

    // Soft-particle intersection: read the opaque scene depth copied after the main pass and
    // fade the billboard over a short world-space distance where it meets the ground or grains.
    let scene_ndc = textureLoad(scene_depth, vec2<i32>(input.clip_position.xy), 0);
    let near = frame.projection.x;
    let far = frame.projection.y;
    let fragment_linear = near * far / (far - input.clip_position.z * (far - near));
    let scene_linear = near * far / (far - scene_ndc * (far - near));
    let soft = smoothstep(0.0, frame.projection.z, scene_linear - fragment_linear);
    return vec4<f32>(input.tint, alpha * soft);
}
