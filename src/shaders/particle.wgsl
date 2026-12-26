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
    @location(3) @interpolate(flat) grain_seed: u32,
    @location(4) detail_position: vec3<f32>,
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

fn detail_seed_offset(seed: u32) -> vec3<f32> {
    return vec3<f32>(
        f32((seed >> 5u) & 0x3FFu) / 1023.0,
        f32((seed >> 15u) & 0x3FFu) / 1023.0,
        f32((seed >> 24u) & 0xFFu) / 255.0,
    ) * vec3<f32>(37.0, 41.0, 43.0) + vec3<f32>(1.7, 4.3, 8.9);
}

fn hash_cell(cell: vec3<i32>, salt: i32) -> f32 {
    var n = (bitcast<u32>(cell.x + salt) * 0x8da6b343u)
        ^ (bitcast<u32>(cell.y - salt * 3) * 0xd8163841u)
        ^ (bitcast<u32>(cell.z + salt * 7) * 0xcb1ab31fu);
    n = n ^ (n >> 13u);
    n = n * 0x7feb352du;
    n = n ^ (n >> 15u);
    n = n * 0x846ca68bu;
    n = n ^ (n >> 16u);
    return f32(n >> 8u) / 16777216.0;
}

fn value_noise3(position: vec3<f32>) -> f32 {
    let cell_f = floor(position);
    let cell = vec3<i32>(cell_f);
    let local = position - cell_f;
    let blend = local * local * (3.0 - 2.0 * local);

    let n000 = hash_cell(cell + vec3<i32>(0, 0, 0), 0);
    let n100 = hash_cell(cell + vec3<i32>(1, 0, 0), 0);
    let n010 = hash_cell(cell + vec3<i32>(0, 1, 0), 0);
    let n110 = hash_cell(cell + vec3<i32>(1, 1, 0), 0);
    let n001 = hash_cell(cell + vec3<i32>(0, 0, 1), 0);
    let n101 = hash_cell(cell + vec3<i32>(1, 0, 1), 0);
    let n011 = hash_cell(cell + vec3<i32>(0, 1, 1), 0);
    let n111 = hash_cell(cell + vec3<i32>(1, 1, 1), 0);

    let x00 = mix(n000, n100, blend.x);
    let x10 = mix(n010, n110, blend.x);
    let x01 = mix(n001, n101, blend.x);
    let x11 = mix(n011, n111, blend.x);
    return mix(mix(x00, x10, blend.y), mix(x01, x11, blend.y), blend.z);
}

// Sand and soil start from a sphere. Radial value-noise displacement turns that sphere into
// a subtly pitted grain or an irregular clod while every vertex stays inside the unit sphere.
fn smooth_grain_position(direction: vec3<f32>, seed: u32, material: u32) -> vec3<f32> {
    let unit = normalize(direction);
    let p = unit * 2.4 + detail_seed_offset(seed);
    let lumps = 0.62 * value_noise3(p)
        + 0.38 * value_noise3(p * 2.17 + vec3<f32>(5.3, 11.7, 2.9));
    let base_amplitude = select(select(0.0, 0.17, material == 1u), 0.055, material == 0u);
    let variation = mix(0.72, 1.18, f32((seed >> 25u) & 0x3Fu) / 63.0);
    return unit * (1.0 - base_amplitude * variation * (1.0 - lumps));
}

fn smooth_grain_normal(direction: vec3<f32>, seed: u32, material: u32) -> vec3<f32> {
    let unit = normalize(direction);
    let reference = select(
        vec3<f32>(0.0, 0.0, 1.0),
        vec3<f32>(1.0, 0.0, 0.0),
        abs(unit.z) < 0.85,
    );
    let tangent = normalize(cross(reference, unit));
    let bitangent = cross(unit, tangent);
    let epsilon = 0.045;
    let center = smooth_grain_position(unit, seed, material);
    let along_tangent = smooth_grain_position(
        normalize(unit + tangent * epsilon),
        seed,
        material,
    );
    let along_bitangent = smooth_grain_position(
        normalize(unit + bitangent * epsilon),
        seed,
        material,
    );
    return normalize(cross(along_tangent - center, along_bitangent - center));
}

fn particle_local_position(input_position: vec3<f32>, appearance: Appearance) -> vec3<f32> {
    var position = input_position;
    if appearance.material < 2u {
        position = smooth_grain_position(input_position, appearance.seed, appearance.material);
    }
    return position * shape_axes(appearance);
}

fn particle_world_position(local_position: vec3<f32>, particle: Particle, appearance: Appearance) -> vec3<f32> {
    let rotated = rotate_axis_angle(
        local_position,
        shape_rotation_axis(appearance.seed),
        shape_rotation_angle(appearance.seed),
    );
    return particle.position + rotated * (appearance.size_scale * particle.radius);
}

fn particle_world_normal(input_normal: vec3<f32>, appearance: Appearance) -> vec3<f32> {
    var local_normal = input_normal;
    if appearance.material < 2u {
        local_normal = smooth_grain_normal(input_normal, appearance.seed, appearance.material);
    }
    let local = local_normal / shape_axes(appearance);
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
    let grain_local = particle_local_position(input.position, appearance);
    let world_position = particle_world_position(grain_local, particle, appearance);

    var output: VertexOutput;
    output.clip_position = frame.view_proj * vec4<f32>(world_position, 1.0);
    output.world_position = world_position;
    output.world_normal = particle_world_normal(input.normal, appearance);
    output.material_index = f32(appearance.material);
    output.grain_seed = appearance.seed;
    output.detail_position = grain_local;
    return output;
}

@vertex
fn vs_shadow(input: VertexInput) -> ShadowOutput {
    let particle = particles[input.particle_index];
    let appearance = appearances[input.particle_index];
    let grain_local = particle_local_position(input.position, appearance);
    let world_position = particle_world_position(grain_local, particle, appearance);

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

struct GrainSurface {
    height: f32,
    mottling: f32,
    grit: f32,
    flecks: f32,
}

fn grain_flecks(local_position: vec3<f32>, seed: u32) -> f32 {
    let p = local_position * 8.5 + detail_seed_offset(seed) * 0.71;
    let cell_f = floor(p);
    let cell = vec3<i32>(cell_f);
    let local = p - cell_f;
    let center = vec3<f32>(
        hash_cell(cell, 7),
        hash_cell(cell, 11),
        hash_cell(cell, 13),
    ) * 0.36 + vec3<f32>(0.32);
    let present = step(hash_cell(cell, 17), 0.72);
    let radius = mix(0.14, 0.28, hash_cell(cell, 19));
    let distance = length(local - center) / radius;
    let mask = (1.0 - smoothstep(0.55, 1.0, distance)) * present;
    let tone = select(-1.0, 1.0, hash_cell(cell, 23) > 0.58);
    return mask * tone;
}

fn sample_grain_surface(local_position: vec3<f32>, seed: u32) -> GrainSurface {
    // Every component is a function of the grain's local position, so the mottling,
    // cavities and bump relief stay glued to a falling particle instead of swimming
    // through it in world space.
    let p = local_position * 4.4 + detail_seed_offset(seed);
    let clumps = value_noise3(p);
    let grains = value_noise3(p * 2.7 + vec3<f32>(9.2, 3.1, 5.7));
    let grit = 1.0 - abs(2.0 * value_noise3(p * 5.2 + vec3<f32>(2.3, 14.1, 8.8)) - 1.0);
    let height = 0.55 * clumps + 0.30 * grains + 0.15 * grit;
    let mottling = smoothstep(0.18, 0.86, 0.62 * clumps + 0.27 * grains + 0.11 * grit);
    return GrainSurface(height, mottling, grit, grain_flecks(local_position, seed));
}

fn perturbed_normal(
    world_position: vec3<f32>,
    geometric_normal: vec3<f32>,
    height: f32,
    relief_strength: f32,
) -> vec3<f32> {
    // Screen-space derivatives of a local-space height field give a world-space surface
    // gradient without an explicit tangent buffer or another noise evaluation per sample.
    let height_dx = dpdx(height);
    let height_dy = dpdy(height);
    let position_dx = dpdx(world_position);
    let position_dy = dpdy(world_position);
    let r1 = cross(position_dy, geometric_normal);
    let r2 = cross(geometric_normal, position_dx);
    let determinant = dot(position_dx, r1);
    if (abs(determinant) < 1.0e-9) {
        return geometric_normal;
    }
    let gradient = sign(determinant)
        * (height_dx * r1 + height_dy * r2) / abs(determinant);
    let gradient_length = length(gradient);
    let limited = gradient * (min(gradient_length, 180.0) / max(gradient_length, 1.0e-6));
    return normalize(geometric_normal - limited * relief_strength);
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
    let detail = sample_grain_surface(input.detail_position, input.grain_seed);
    let geometric_normal = normalize(input.world_normal);
    let normal = perturbed_normal(
        input.world_position,
        geometric_normal,
        detail.height,
        material.pbr.w,
    );

    // Low-frequency clumps choose between the two authored linear colors. Fine grit,
    // sparse mineral flecks and darker recesses then break up that broad distribution.
    var albedo = mix(material.color_a.rgb, material.color_b.rgb, detail.mottling)
        * mix(0.86, 1.08, detail.mottling);
    albedo *= 1.0 + detail.flecks * material.grain.w;
    let cavities = 1.0 - smoothstep(0.20, 0.52, detail.height);
    albedo *= 1.0 - cavities * 0.20;

    // A thin veil of loose dust collects on upward faces. `dust.a` already controls how
    // much dust this material emits, and here the same preset keeps the settled tint in
    // the same family as the airborne puff.
    let dust_cover = clamp(
        smoothstep(0.08, 0.85, geometric_normal.y)
            * material.dust.a
            * mix(0.55, 1.45, detail.mottling)
            * (1.0 - 0.35 * abs(detail.flecks)),
        0.0,
        0.55,
    );
    albedo = mix(albedo, material.dust.rgb, dust_cover);

    let roughness = clamp(
        material.pbr.x + (detail.mottling - 0.5) * 2.0 * material.pbr.z
            + abs(detail.flecks) * 0.05 + dust_cover * 0.18,
        0.08,
        1.0,
    );
    let metallic = clamp(material.pbr.y, 0.0, 1.0);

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
    let shadow = shadow_visibility(input.world_position, geometric_normal, light_direction);
    let occlusion = 1.0 - cavities * 0.24 - (1.0 - detail.mottling) * 0.08;
    let direct = (diffuse_weight * albedo + specular) * radiance * n_dot_l * shadow
        * mix(0.84, 1.0, occlusion);

    // A restrained hemispherical fill keeps shadowed soil readable without flattening the
    // directional key light. No environment texture or extra pass is required.
    let sky_mask = clamp(normal.y * 0.5 + 0.5, 0.0, 1.0);
    let ambient = mix(
        vec3<f32>(0.045, 0.036, 0.028),
        vec3<f32>(0.16, 0.19, 0.24),
        sky_mask,
    ) * frame.light_color.w;
    let ambient_diffuse = diffuse_weight * albedo * ambient * 0.72 * occlusion;
    let ambient_specular = f0 * ambient * (1.0 - roughness) * 0.35 * occlusion;

    return vec4<f32>(direct + ambient_diffuse + ambient_specular, 1.0);
}
