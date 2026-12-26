// Lightweight camera-facing billboards for sparse/isolated DEM grains.
//
// Every grain that the hybrid classifier could not place inside an active clod is drawn as
// one opaque, alpha-cutout camera-facing quad. The silhouette, grain mottling and flecks are
// procedural and seeded from the same appearance record as the physical particle meshes.
// Opaque cutout output with depth writes keeps the pass order independent, and the quads
// cast and receive the same directional shadows as the rest of the scene.
//
// Group 0: ParticleFrame uniform. Group 1: compacted billboard list, particles, appearances.
// Group 2: directional shadow map and comparison sampler.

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
@group(1) @binding(0) var<storage, read> billboard_list: array<u32>;
@group(1) @binding(1) var<storage, read> particles: array<Particle>;
@group(1) @binding(2) var<storage, read> appearances: array<Appearance>;
@group(2) @binding(0) var shadow_map: texture_depth_2d;
@group(2) @binding(1) var shadow_sampler: sampler_comparison;

struct BillboardPoint {
    world_position: vec3<f32>,
    chip: vec2<f32>,
    half_height_ratio: f32,
}

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_position: vec3<f32>,
    @location(1) chip: vec2<f32>,
    @location(2) @interpolate(flat) material_index: u32,
    @location(3) @interpolate(flat) grain_seed: u32,
    @location(4) grain_radius: f32,
    @location(5) half_height_ratio: f32,
}

struct ShadowOutput {
    @builtin(position) clip_position: vec4<f32>,
}

fn billboard_corner(vertex_index: u32) -> vec2<f32> {
    let corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, 1.0),
    );
    return corners[vertex_index % 6u];
}

// Camera-facing chip. `chip` is the rotated unit-square coordinate: the unit disc in chip
// space maps onto an ellipse in the quad plane, so every grain gets its own ragged outline
// and aspect while the quad itself always faces the camera.
fn billboard_point(corner: vec2<f32>, particle: Particle, appearance: Appearance) -> BillboardPoint {
    // Must stay below BILLBOARD_BOUND_RADII in hybrid_compute.wgsl (used for culling):
    // half width = radius * (1.30 + 0.95 * size_scale) <= 2.25 radius.
    let half_width = particle.radius * (1.30 + 0.95 * appearance.size_scale);
    let aspect = mix(0.62, 1.0, appearance.flatness);
    let height_ratio = aspect;
    let half_height = half_width * aspect;
    let angle = f32((appearance.seed >> 7u) & 0x3FFu) / 1024.0 * 6.283185307;
    let cosine = cos(angle);
    let sine = sin(angle);
    let chip = vec2<f32>(
        corner.x * cosine - corner.y * sine,
        corner.x * sine + corner.y * cosine,
    );
    let world_position = particle.position
        + frame.camera_right.xyz * (chip.x * half_width)
        + frame.camera_up.xyz * (chip.y * half_height);
    return BillboardPoint(world_position, chip, height_ratio);
}

@vertex
fn vs_main(
    @builtin(vertex_index) vertex_index: u32,
    @builtin(instance_index) instance_index: u32,
) -> VertexOutput {
    let particle_index = billboard_list[instance_index];
    let particle = particles[particle_index];
    let appearance = appearances[particle_index];
    let point = billboard_point(billboard_corner(vertex_index), particle, appearance);

    var output: VertexOutput;
    output.clip_position = frame.view_proj * vec4<f32>(point.world_position, 1.0);
    output.world_position = point.world_position;
    output.chip = point.chip;
    output.material_index = appearance.material;
    output.grain_seed = appearance.seed;
    output.grain_radius = particle.radius;
    output.half_height_ratio = point.half_height_ratio;
    return output;
}

@vertex
fn vs_shadow(
    @builtin(vertex_index) vertex_index: u32,
    @builtin(instance_index) instance_index: u32,
) -> ShadowOutput {
    let particle_index = billboard_list[instance_index];
    let particle = particles[particle_index];
    let appearance = appearances[particle_index];
    let point = billboard_point(billboard_corner(vertex_index), particle, appearance);
    var output: ShadowOutput;
    output.clip_position = frame.shadow_view_proj * vec4<f32>(point.world_position, 1.0);
    return output;
}

// --- Procedural 2D ground texture helpers. ---
fn hash21(position: vec2<f32>) -> f32 {
    let cell = vec2<i32>(floor(position));
    let mixed = (bitcast<u32>(cell.x) * 0x8da6b343u) ^ (bitcast<u32>(cell.y) * 0xd8163841u);
    var n = mixed ^ (mixed >> 13u);
    n = n * 0x7feb352du;
    n = n ^ (n >> 15u);
    n = n * 0x846ca68bu;
    n = n ^ (n >> 16u);
    return f32(n >> 8u) / 16777216.0;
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

fn chip_flecks(position: vec2<f32>) -> f32 {
    let cell = floor(position);
    let local = position - cell;
    let center = vec2<f32>(hash21(cell + vec2<f32>(7.1, 3.3)), hash21(cell + vec2<f32>(1.9, 8.7)))
        * 0.36 + vec2<f32>(0.32);
    let present = step(hash21(cell + vec2<f32>(4.4, 2.2)), 0.72);
    let radius = mix(0.14, 0.28, hash21(cell + vec2<f32>(6.3, 9.1)));
    let distance = length(local - center) / radius;
    let mask = (1.0 - smoothstep(0.55, 1.0, distance)) * present;
    let tone = select(-1.0, 1.0, hash21(cell + vec2<f32>(3.7, 5.9)) > 0.58);
    return mask * tone;
}

fn shadow_visibility(world_position: vec3<f32>, normal: vec3<f32>, light_direction: vec3<f32>) -> f32 {
    let offset_position = world_position + normal * 0.02;
    let light_clip = frame.shadow_view_proj * vec4<f32>(offset_position, 1.0);
    let inverse_w = 1.0 / max(abs(light_clip.w), 1.0e-5);
    let ndc = light_clip.xyz * inverse_w;
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    let inside = uv.x >= 0.0 && uv.x <= 1.0 && uv.y >= 0.0 && uv.y <= 1.0
        && ndc.z >= 0.0 && ndc.z <= 1.0;
    let clamped_uv = clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0));
    let ndotl = clamp(dot(normal, light_direction), 0.0, 1.0);
    let bias = frame.projection.w * (0.5 + 0.7 * (1.0 - ndotl));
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

@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
    let material = frame.materials[input.material_index];
    let seed = f32(input.grain_seed % 4096u) / 4096.0 * 43.0;
    let aspect = max(input.half_height_ratio, 0.62);
    // Un-squash the chip coordinate so the silhouette is an upright ragged ellipse in the
    // rotated frame (the quad itself is narrower than it is tall for flat flakes).
    let p = vec2<f32>(input.chip.x, input.chip.y / aspect);
    let radius = length(p);
    let direction = p / max(radius, 1.0e-4);
    let rim_a = value_noise2(direction * 1.9 + vec2<f32>(seed * 0.37, seed * 0.71));
    let rim_b = value_noise2(direction * 4.3 + vec2<f32>(seed * 1.13, seed * 0.29) + vec2<f32>(4.1, 9.7));
    let edge = 0.84 + 0.26 * (rim_a - 0.5) + 0.14 * (rim_b - 0.5);
    if (radius > edge) {
        discard;
    }
    // Chipped, non-circular outline: bite small notches out of the rim.
    let chip_noise = value_noise2(input.chip * vec2<f32>(2.7, 2.3) + vec2<f32>(seed * 0.61, seed * 0.23));
    if (radius > edge - 0.24 && chip_noise < 0.30) {
        discard;
    }
    if (radius > 1.02) {
        discard;
    }

    let grain_position = input.chip * vec2<f32>(2.1, 2.1) + vec2<f32>(seed * 1.7, seed * 0.9);
    let clumps = value_noise2(grain_position);
    let grains = value_noise2(grain_position * 2.8 + vec2<f32>(9.2, 3.1));
    let grit = 1.0 - abs(2.0 * value_noise2(grain_position * 5.1 + vec2<f32>(2.3, 14.1)) - 1.0);
    let mottling = smoothstep(0.18, 0.86, 0.62 * clumps + 0.27 * grains + 0.11 * grit);
    let flecks = chip_flecks(input.chip * 3.6 + vec2<f32>(seed * 2.3, seed * 1.1));
    let cavities = 1.0 - smoothstep(0.20, 0.52, 0.55 * clumps + 0.30 * grains + 0.15 * grit);

    var albedo = mix(material.color_a.rgb, material.color_b.rgb, mottling)
        * mix(0.86, 1.08, mottling);
    albedo *= 1.0 + flecks * material.grain.w;
    albedo *= 1.0 - cavities * 0.22;

    // Rounded chip normal: the centre faces the camera, the rim bends away, giving the
    // flat sprite a soft grain-like volume without any per-particle geometry.
    let view_direction = normalize(frame.camera_position.xyz - input.world_position);
    let normal = normalize(
        frame.camera_right.xyz * (input.chip.x * 0.80)
        + frame.camera_up.xyz * (input.chip.y * 0.80)
        + view_direction * 0.95,
    );
    let dust_cover = clamp(
        smoothstep(0.08, 0.85, normal.y) * material.dust.a * mix(0.55, 1.45, mottling),
        0.0,
        0.5,
    );
    albedo = mix(albedo, material.dust.rgb, dust_cover);

    let light_direction = normalize(frame.light_direction.xyz);
    let half_direction = normalize(light_direction + view_direction);
    let n_dot_l = max(dot(normal, light_direction), 0.0);
    let n_dot_v = max(dot(normal, view_direction), 1.0e-4);
    let n_dot_h = clamp(dot(normal, half_direction), 0.0, 1.0);
    let roughness = clamp(material.pbr.x + (mottling - 0.5) * material.pbr.z, 0.08, 1.0);
    let alpha = roughness * roughness;
    let alpha_squared = alpha * alpha;
    let denominator = n_dot_h * n_dot_h * (alpha_squared - 1.0) + 1.0;
    let distribution = alpha_squared / (3.14159265 * denominator * denominator + 1.0e-6);
    let fresnel = 0.04 + 0.96 * pow(1.0 - clamp(dot(half_direction, view_direction), 0.0, 1.0), 5.0);
    let specular = vec3<f32>(distribution * fresnel * 0.5 / (4.0 * n_dot_v + 1.0e-4));

    let shadow = shadow_visibility(
        input.world_position + normal * input.grain_radius * 0.55,
        normal,
        light_direction,
    );
    let radiance = frame.light_color.rgb * frame.light_direction.w;
    let occlusion = 1.0 - cavities * 0.20;
    let direct = (albedo + specular) * radiance * n_dot_l * shadow * mix(0.86, 1.0, occlusion);
    let sky_mask = clamp(normal.y * 0.5 + 0.5, 0.0, 1.0);
    let ambient = mix(
        vec3<f32>(0.045, 0.036, 0.028),
        vec3<f32>(0.16, 0.19, 0.24),
        sky_mask,
    ) * frame.light_color.w;
    let ambient_diffuse = albedo * ambient * 0.62 * occlusion;
    return vec4<f32>(direct + ambient_diffuse, 1.0);
}
