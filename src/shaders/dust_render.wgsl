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

fn hash21(position: vec2<f32>) -> f32 {
    return fract(sin(dot(position, vec2<f32>(127.1, 311.7))) * 43758.5453);
}

fn value_noise2(position: vec2<f32>) -> f32 {
    let cell = floor(position);
    let local = position - cell;
    let blend = local * local * (3.0 - 2.0 * local);
    let a = hash21(cell);
    let b = hash21(cell + vec2<f32>(1.0, 0.0));
    let c = hash21(cell + vec2<f32>(0.0, 1.0));
    let d = hash21(cell + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, blend.x), mix(c, d, blend.x), blend.y);
}

// Returns (alpha mask, density). Each puff gets its own rotation and domain-warped
// multi-scale density so overlapping billboards read as ragged dust rather than discs.
fn dust_shape(uv: vec2<f32>, seed: f32, age: f32) -> vec2<f32> {
    let angle = seed * 2.39996323;
    let cosine = cos(angle);
    let sine = sin(angle);
    let rotated = vec2<f32>(
        uv.x * cosine - uv.y * sine,
        uv.x * sine + uv.y * cosine,
    );
    let drift = vec2<f32>(seed * 0.137, seed * 0.071);
    let warp = vec2<f32>(
        value_noise2(rotated * 1.9 + drift) - 0.5,
        value_noise2(rotated * 1.9 + drift + vec2<f32>(5.7, 2.3)) - 0.5,
    );
    let q = rotated + warp * 0.55;
    let density = 0.58 * value_noise2(q * 2.5 + drift * 2.0)
        + 0.42 * value_noise2(q * 5.1 - drift * 1.3 + vec2<f32>(13.1, 7.7));
    let radius = length(q * vec2<f32>(1.0, mix(0.90, 1.12, age)));
    let edge = 1.0 + (density - 0.5) * 0.24;
    let silhouette = 1.0 - smoothstep(0.22, edge, radius);
    let alpha = pow(clamp(silhouette, 0.0, 1.0), 1.35)
        * (0.42 + 0.58 * smoothstep(0.25, 0.80, density));
    return vec2<f32>(alpha, density);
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

    let shape = dust_shape(input.uv, input.seed, input.age);
    let alpha = input.alpha * shape.x;
    if (alpha <= 0.001) {
        discard;
    }
    // A little directional shading gives the puffs volume while keeping the alpha pass
    // inexpensive: the upper-left side catches the key light, the underside stays muted.
    let lighting = clamp(
        0.5 + input.uv.y * 0.38 - input.uv.x * 0.18 + (shape.y - 0.5) * 0.28,
        0.0,
        1.0,
    );
    let lit_tint = input.tint * mix(0.82, 1.08, lighting);

    // Soft-particle intersection: read the opaque scene depth copied after the main pass and
    // fade the billboard over a short world-space distance where it meets the ground or grains.
    let scene_ndc = textureLoad(scene_depth, vec2<i32>(input.clip_position.xy), 0);
    let near = frame.projection.x;
    let far = frame.projection.y;
    let fragment_linear = near * far / (far - input.clip_position.z * (far - near));
    let scene_linear = near * far / (far - scene_ndc * (far - near));
    let soft = smoothstep(0.0, frame.projection.z, scene_linear - fragment_linear);
    return vec4<f32>(lit_tint, alpha * soft);
}
