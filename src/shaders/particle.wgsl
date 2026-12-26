// Instanced, PBR-shaded ground particles.
//
// Group 0: per-frame camera/light/material uniform (ParticleFrameUniform in particle_renderer.rs).
// Group 1: read-only DEM particle storage plus renderer-owned per-index appearance storage.
// Group 2: directional shadow map and comparison sampler.
//
// The vertex buffer is a unit-radius mesh selected by the LOD bucket. One per-instance u32
// comes from the renderer's compacted bucket list and indexes the DEM storage buffer. No
// particle state is copied back to the CPU or re-uploaded each frame.

struct Particle {
    position: vec3<f32>,
    radius: f32,
    velocity: vec3<f32>,
    mass: f32,
}

struct Appearance {
    seed: u32,
    material: u32,
    size_scale: f32,
    flatness: f32,
}

struct ParticleMaterial {
    color_a: vec4<f32>,
    color_b: vec4<f32>,
    pbr: vec4<f32>,
    grain: vec4<f32>,
    dust: vec4<f32>,
}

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
    materials: array<ParticleMaterial, 4>,
}

@group(0) @binding(0) var<uniform> frame: ParticleFrame;
@group(1) @binding(0) var<storage, read> particles: array<Particle>;
@group(1) @binding(1) var<storage, read> appearances: array<Appearance>;
@group(2) @binding(0) var shadow_map: texture_depth_2d;
@group(2) @binding(1) var shadow_sampler: sampler_comparison;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) particle_index: u32,
}

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_position: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) material_index: f32,
    @location(3) grain_seed: f32,
}

struct ShadowOutput {
    @builtin(position) clip_position: vec4<f32>,
}

fn rotate_axis_angle(vector: vec3<f32>, axis: vec3<f32>, angle: f32) -> vec3<f32> {
    let cosine = cos(angle);
    let sine = sin(angle);
    return vector * cosine
        + cross(axis, vector) * sine
        + axis * dot(axis, vector) * (1.0 - cosine);
}

fn shape_axes(appearance: Appearance) -> vec3<f32> {
    let elongation_a = f32((appearance.seed >> 1u) & 0xFFu) / 255.0;
    let elongation_b = f32((appearance.seed >> 9u) & 0xFFu) / 255.0;
    let stretched = vec3<f32>(
        mix(0.86, 1.0, elongation_a),
        mix(0.78, 1.0, elongation_b),
        appearance.flatness,
    );
    let flat_axis = (appearance.seed >> 16u) % 3u;
    if (flat_axis == 0u) {
        return vec3<f32>(appearance.flatness, stretched.x, stretched.y);
    }
    if (flat_axis == 1u) {
        return vec3<f32>(stretched.x, appearance.flatness, stretched.y);
    }
    return stretched;
}

fn shape_rotation_axis(seed: u32) -> vec3<f32> {
    let raw = vec3<f32>(
        f32(seed & 0x3FFu) / 1023.0,
        f32((seed >> 10u) & 0x3FFu) / 1023.0,
        f32((seed >> 20u) & 0x3FFu) / 1023.0,
    ) * 2.0 - vec3<f32>(1.0);
    let length_squared = dot(raw, raw);
    if (length_squared < 1.0e-5) {
        return vec3<f32>(0.0, 1.0, 0.0);
    }
    return raw * inverseSqrt(length_squared);
}

fn shape_rotation_angle(seed: u32) -> f32 {
    return f32((seed >> 4u) & 0x3FFu) / 1024.0 * 6.283185307;
}

fn particle_world_position(input_position: vec3<f32>, particle: Particle, appearance: Appearance) -> vec3<f32> {
    let local = input_position * shape_axes(appearance);
    let rotated = rotate_axis_angle(
        local,
        shape_rotation_axis(appearance.seed),
        shape_rotation_angle(appearance.seed),
    );
    return particle.position + rotated * (appearance.size_scale * particle.radius);
}

fn particle_world_normal(input_normal: vec3<f32>, appearance: Appearance) -> vec3<f32> {
    let local = input_normal / shape_axes(appearance);
    return normalize(rotate_axis_angle(
        local,
        shape_rotation_axis(appearance.seed),
        shape_rotation_angle(appearance.seed),
    ));
}

@vertex
fn vs_main(input: VertexInput) -> VertexOutput {
    let particle = particles[input.particle_index];
    let appearance = appearances[input.particle_index];
    let world_position = particle_world_position(input.position, particle, appearance);

    var output: VertexOutput;
    output.clip_position = frame.view_proj * vec4<f32>(world_position, 1.0);
    output.world_position = world_position;
    output.world_normal = particle_world_normal(input.normal, appearance);
    output.material_index = f32(appearance.material);
    output.grain_seed = f32(appearance.seed & 0xFFFFu) / 65535.0;
    return output;
}

@vertex
fn vs_shadow(input: VertexInput) -> ShadowOutput {
    let particle = particles[input.particle_index];
    let appearance = appearances[input.particle_index];
    let world_position = particle_world_position(input.position, particle, appearance);

    var output: ShadowOutput;
    output.clip_position = frame.shadow_view_proj * vec4<f32>(world_position, 1.0);
    return output;
}

fn shadow_visibility(world_position: vec3<f32>, normal: vec3<f32>, light_direction: vec3<f32>) -> f32 {
    // A small normal offset avoids self-shadowing on high-curvature grains. The depth bias
    // grows on grazing surfaces, and a 3x3 comparison-filtered kernel softens the edge.
    let offset_position = world_position + normal * 0.012;
    let light_clip = frame.shadow_view_proj * vec4<f32>(offset_position, 1.0);
    let inverse_w = 1.0 / max(abs(light_clip.w), 1.0e-5);
    let ndc = light_clip.xyz * inverse_w;
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    let inside = uv.x >= 0.0 && uv.x <= 1.0 && uv.y >= 0.0 && uv.y <= 1.0
        && ndc.z >= 0.0 && ndc.z <= 1.0;
    let clamped_uv = clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0));
    let ndotl = clamp(dot(normal, light_direction), 0.0, 1.0);
    let bias = frame.projection.w * (0.4 + 0.6 * (1.0 - ndotl));
    let reference = clamp(ndc.z - bias, 0.0, 1.0);
    let texel = 1.0 / vec2<f32>(textureDimensions(shadow_map));
    var visibility = 0.0;
    let offsets = array<vec2<f32>, 9>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(0.0, -1.0), vec2<f32>(1.0, -1.0),
        vec2<f32>(-1.0, 0.0), vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 0.0),
        vec2<f32>(-1.0, 1.0), vec2<f32>(0.0, 1.0), vec2<f32>(1.0, 1.0),
    );
    for (var index = 0u; index < 9u; index = index + 1u) {
        visibility += textureSampleCompareLevel(
            shadow_map,
            shadow_sampler,
            clamped_uv + offsets[index] * texel,
            reference,
        );
    }
    visibility = visibility / 9.0;
    return select(visibility, 1.0, !inside);
}

fn grain_noise(seed: f32, world_position: vec3<f32>) -> f32 {
    let coarse = 0.5 + 0.5
        * sin(world_position.x * 23.1 + seed * 4.31)
        * sin(world_position.y * 29.3 - seed * 7.17)
        * sin(world_position.z * 31.7 + seed * 2.43);
    let fine = fract(
        sin(dot(world_position, vec3<f32>(127.1, 311.7, 74.7)) + seed * 37.1) * 43758.547,
    );
    return clamp(0.68 * coarse + 0.32 * fine, 0.0, 1.0);
}

fn fresnel_schlick(cosine: f32, f0: vec3<f32>) -> vec3<f32> {
    return f0 + (vec3<f32>(1.0) - f0) * pow(clamp(1.0 - cosine, 0.0, 1.0), 5.0);
}

fn distribution_ggx(n_dot_h: f32, roughness: f32) -> f32 {
    let alpha = roughness * roughness;
    let alpha_squared = alpha * alpha;
    let denominator = n_dot_h * n_dot_h * (alpha_squared - 1.0) + 1.0;
    return alpha_squared / (3.14159265 * denominator * denominator + 1.0e-6);
}

fn geometry_schlick_ggx(n_dot_x: f32, roughness: f32) -> f32 {
    let radius = roughness + 1.0;
    let k = radius * radius / 8.0;
    return n_dot_x / (n_dot_x * (1.0 - k) + k + 1.0e-6);
}

fn geometry_smith(n_dot_v: f32, n_dot_l: f32, roughness: f32) -> f32 {
    return geometry_schlick_ggx(n_dot_v, roughness) * geometry_schlick_ggx(n_dot_l, roughness);
}

@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
    let material = frame.materials[u32(input.material_index + 0.5)];
    let variation = grain_noise(input.grain_seed, input.world_position);

    // The two authored linear colors are mixed by a per-grain, per-pixel pattern. Roughness
    // varies slightly so mineral grains catch highlights differently from soil and sand.
    let albedo = mix(material.color_a.rgb, material.color_b.rgb, variation)
        * mix(0.88, 1.06, variation);
    let roughness = clamp(
        material.pbr.x + (variation - 0.5) * 2.0 * material.pbr.z,
        0.08,
        1.0,
    );
    let metallic = clamp(material.pbr.y, 0.0, 1.0);

    let normal = normalize(input.world_normal);
    let light_direction = normalize(frame.light_direction.xyz);
    let view_direction = normalize(frame.camera_position.xyz - input.world_position);
    let half_direction = normalize(light_direction + view_direction);

    let n_dot_l = max(dot(normal, light_direction), 0.0);
    let n_dot_v = max(dot(normal, view_direction), 1.0e-4);
    let n_dot_h = clamp(dot(normal, half_direction), 0.0, 1.0);
    let h_dot_v = clamp(dot(half_direction, view_direction), 0.0, 1.0);

    let f0 = mix(vec3<f32>(0.04), albedo, metallic);
    let fresnel = fresnel_schlick(h_dot_v, f0);
    let distribution = distribution_ggx(n_dot_h, roughness);
    let geometry = geometry_smith(n_dot_v, n_dot_l, roughness);
    let specular = distribution * geometry * fresnel
        / (4.0 * n_dot_v * n_dot_l + 1.0e-4);
    let diffuse_weight = (vec3<f32>(1.0) - fresnel) * (1.0 - metallic);

    let radiance = frame.light_color.rgb * frame.light_direction.w;
    let shadow = shadow_visibility(input.world_position, normal, light_direction);
    let direct = (diffuse_weight * albedo + specular) * radiance * n_dot_l * shadow;

    // A restrained hemispherical fill keeps shadowed soil readable without flattening the
    // directional key light. No environment texture or extra pass is required.
    let sky_mask = clamp(normal.y * 0.5 + 0.5, 0.0, 1.0);
    let ambient = mix(
        vec3<f32>(0.045, 0.036, 0.028),
        vec3<f32>(0.16, 0.19, 0.24),
        sky_mask,
    ) * frame.light_color.w;
    let ambient_diffuse = diffuse_weight * albedo * ambient * 0.72;
    let ambient_specular = f0 * ambient * (1.0 - roughness) * 0.35;

    return vec4<f32>(direct + ambient_diffuse + ambient_specular, 1.0);
}
