// Volumetric hybrid soil clods.
//
// Each active clod instance is the ellipsoid fitted on the GPU to the grains claimed by one
// dense seed grain. The unit sphere mesh is pushed onto a lumpy, seeded soil surface inside
// that ellipsoid, so neighbouring clods read as one solid mass while every surface is real
// 3D geometry (opaque, depth-writing, shadow-casting). Material palette, appearance seed
// and lighting match the original particle shader.
//
// Group 0: ParticleFrame uniform. Group 1: clod instances, compacted clod index list and the
// per-seed settle records. Group 2: directional shadow map and comparison sampler.

struct ClodInstance {
    center: vec4<f32>,
    axis_x: vec4<f32>,
    axis_y: vec4<f32>,
    axis_z: vec4<f32>,
    identity: vec4<u32>,
}

struct HybridNode {
    cluster: u32,
    density: u32,
    flags: u32,
    seed: u32,
    material: u32,
    // f32 bits: settled fraction [0, 1] from `fit_clods`.
    reserved: u32,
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
@group(1) @binding(0) var<storage, read> clod_instances: array<ClodInstance>;
@group(1) @binding(1) var<storage, read> clod_list: array<u32>;
@group(1) @binding(2) var<storage, read> hybrid_nodes: array<HybridNode>;
@group(2) @binding(0) var shadow_map: texture_depth_2d;
@group(2) @binding(1) var shadow_sampler: sampler_comparison;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
}

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_position: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) detail_position: vec3<f32>,
    @location(3) @interpolate(flat) material_index: u32,
    @location(4) @interpolate(flat) grain_seed: u32,
    @location(5) @interpolate(flat) settle: f32,
}

struct ShadowOutput {
    @builtin(position) clip_position: vec4<f32>,
}

// --- Shared procedural helpers. Keep in sync with particle.wgsl. ---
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

fn detail_seed_offset(seed: u32) -> vec3<f32> {
    return vec3<f32>(
        f32((seed >> 5u) & 0x3FFu) / 1023.0,
        f32((seed >> 15u) & 0x3FFu) / 1023.0,
        f32((seed >> 24u) & 0xFFu) / 255.0,
    ) * vec3<f32>(37.0, 41.0, 43.0) + vec3<f32>(1.7, 4.3, 8.9);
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

fn perturbed_normal(
    world_position: vec3<f32>,
    geometric_normal: vec3<f32>,
    height: f32,
    relief_strength: f32,
) -> vec3<f32> {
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

fn shadow_visibility(world_position: vec3<f32>, normal: vec3<f32>, light_direction: vec3<f32>) -> f32 {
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

// --- Clod shape ---
// Local clod space uses the principal axes as the x/y/z basis and metres as units. The
// ellipsoid semi-axes come from `instance.axis_*.w`.
fn clod_extent(instance: ClodInstance) -> vec3<f32> {
    return vec3<f32>(instance.axis_x.w, instance.axis_y.w, instance.axis_z.w);
}

// Radial surface point of the underlying ellipsoid for a unit direction.
fn clod_ellipsoid_point(unit: vec3<f32>, extent: vec3<f32>) -> vec3<f32> {
    let scaled = unit / extent;
    return unit * inverseSqrt(dot(scaled, scaled));
}

// Lumpy soil surface: seeded low-frequency lumps (big compacted clods) plus finer pits.
fn clod_local_point(direction: vec3<f32>, extent: vec3<f32>, seed: u32) -> vec3<f32> {
    let unit = normalize(direction);
    let surface = clod_ellipsoid_point(unit, extent);
    let offset = detail_seed_offset(seed);
    let lumps = 0.60 * value_noise3(unit * 1.75 + offset)
        + 0.40 * value_noise3(unit * 3.9 + offset * 1.7);
    let pits = value_noise3(unit * 8.3 + offset * 2.3);
    let radial = 1.0 + 0.26 * (lumps - 0.5) - 0.08 * (pits - 0.5);
    return surface * radial;
}

fn clod_world_position(local_point: vec3<f32>, instance: ClodInstance) -> vec3<f32> {
    return instance.center.xyz
        + instance.axis_x.xyz * local_point.x
        + instance.axis_y.xyz * local_point.y
        + instance.axis_z.xyz * local_point.z;
}

struct ClodSurfacePoint {
    local: vec3<f32>,
    normal: vec3<f32>,
}

fn clod_surface(unit: vec3<f32>, instance: ClodInstance, seed: u32) -> ClodSurfacePoint {
    let extent = clod_extent(instance);
    let reference = select(
        vec3<f32>(0.0, 0.0, 1.0),
        vec3<f32>(1.0, 0.0, 0.0),
        abs(unit.z) < 0.85,
    );
    let tangent = normalize(cross(reference, unit));
    let bitangent = cross(unit, tangent);
    let epsilon = 0.07;
    let center = clod_local_point(unit, extent, seed);
    let along_tangent = clod_local_point(normalize(unit + tangent * epsilon), extent, seed);
    let along_bitangent = clod_local_point(normalize(unit + bitangent * epsilon), extent, seed);
    var local_normal = normalize(cross(along_tangent - center, along_bitangent - center));
    if (dot(local_normal, unit) < 0.0) {
        local_normal = -local_normal;
    }
    return ClodSurfacePoint(center, local_normal);
}

fn clod_world_normal(local_normal: vec3<f32>, instance: ClodInstance) -> vec3<f32> {
    return normalize(
        instance.axis_x.xyz * local_normal.x
        + instance.axis_y.xyz * local_normal.y
        + instance.axis_z.xyz * local_normal.z,
    );
}

fn clod_settle(clod_index: u32) -> f32 {
    return clamp(bitcast<f32>(hybrid_nodes[clod_index].reserved), 0.0, 1.0);
}

fn settle_ease(settle: f32) -> f32 {
    let eased = clamp(settle, 0.0, 1.0);
    return eased * eased * (3.0 - 2.0 * eased);
}

fn clod_world_half_height(instance: ClodInstance) -> f32 {
    return abs(instance.axis_x.y) * instance.axis_x.w
        + abs(instance.axis_y.y) * instance.axis_y.w
        + abs(instance.axis_z.y) * instance.axis_z.w;
}

// A landing clod loses vertical relief and spreads sideways like dumped soil. Anchoring the
// scale at its lowest world-space point keeps its footprint on the floor while the top sinks
// through the heightfield skin that is growing from the same settled grains. At settle = 1
// only a flat, wide patch remains below the continuous soil surface.
fn settled_world_position(
    world_position: vec3<f32>,
    instance: ClodInstance,
    settle: f32,
) -> vec3<f32> {
    let eased = settle_ease(settle);
    let vertical_scale = 1.0 - 0.86 * eased;
    let horizontal_scale = 1.0 + 0.22 * eased;
    let bottom = instance.center.y - clod_world_half_height(instance);
    var result = world_position;
    result.y = bottom + (world_position.y - bottom) * vertical_scale;
    let offset = world_position.xz - instance.center.xz;
    result.x = instance.center.x + offset.x * horizontal_scale;
    result.z = instance.center.z + offset.y * horizontal_scale;
    return result;
}

fn settled_world_normal(normal: vec3<f32>, settle: f32) -> vec3<f32> {
    let eased = settle_ease(settle);
    let vertical_scale = max(1.0 - 0.86 * eased, 0.05);
    let horizontal_scale = 1.0 + 0.22 * eased;
    return normalize(vec3<f32>(
        normal.x / horizontal_scale,
        normal.y / vertical_scale,
        normal.z / horizontal_scale,
    ));
}

@vertex
fn vs_main(
    input: VertexInput,
    @builtin(instance_index) instance_index: u32,
) -> VertexOutput {
    let clod_index = clod_list[instance_index];
    let instance = clod_instances[clod_index];
    let settle = clod_settle(clod_index);
    let unit = normalize(input.position);
    let seed = instance.identity.x;
    let surface = clod_surface(unit, instance, seed);
    let world_position = settled_world_position(
        clod_world_position(surface.local, instance),
        instance,
        settle,
    );

    var output: VertexOutput;
    output.clip_position = frame.view_proj * vec4<f32>(world_position, 1.0);
    output.world_position = world_position;
    output.world_normal = settled_world_normal(
        clod_world_normal(surface.normal, instance),
        settle,
    );
    output.detail_position = surface.local;
    output.material_index = instance.identity.y;
    output.grain_seed = seed;
    output.settle = settle;
    return output;
}

@vertex
fn vs_shadow(
    input: VertexInput,
    @builtin(instance_index) instance_index: u32,
) -> ShadowOutput {
    let clod_index = clod_list[instance_index];
    let instance = clod_instances[clod_index];
    let settle = clod_settle(clod_index);
    if (settle >= 0.90) {
        // The flattened remnant lies below the soil skin and must not leave a floating shadow.
        var clipped: ShadowOutput;
        clipped.clip_position = vec4<f32>(3.0, 3.0, 3.0, 1.0);
        return clipped;
    }
    let unit = normalize(input.position);
    let surface = clod_local_point(unit, clod_extent(instance), instance.identity.x);
    let world_position = settled_world_position(
        clod_world_position(surface, instance),
        instance,
        settle,
    );
    var output: ShadowOutput;
    output.clip_position = frame.shadow_view_proj * vec4<f32>(world_position, 1.0);
    return output;
}

@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
    let material = frame.materials[input.material_index];
    let seed = input.grain_seed;
    let settle = smoothstep(0.20, 0.95, input.settle);

    // All texture detail is evaluated in clod-local metric space, so it stays glued to the
    // physics-driven clod while grains and fragments move, merge and split.
    let p = input.detail_position * 16.0 + detail_seed_offset(seed);
    let clumps = value_noise3(p);
    let grains = value_noise3(p * 2.7 + vec3<f32>(9.2, 3.1, 5.7));
    let grit = 1.0 - abs(2.0 * value_noise3(p * 5.1 + vec3<f32>(2.3, 14.1, 8.8)) - 1.0);
    let height = 0.55 * clumps + 0.30 * grains + 0.15 * grit;
    let mottling = smoothstep(0.18, 0.86, 0.62 * clumps + 0.27 * grains + 0.11 * grit);
    let flecks = grain_flecks(input.detail_position + detail_seed_offset(seed) * 0.02, seed);

    let geometric_normal = normalize(input.world_normal);
    // Airborne crumbs and clods show the authored grain relief; scale it to clod size.
    let relief = 0.004 + material.pbr.w * 6.0;
    let normal = perturbed_normal(
        input.world_position,
        geometric_normal,
        height,
        relief,
    );

    var albedo = mix(material.color_a.rgb, material.color_b.rgb, mottling)
        * mix(0.86, 1.08, mottling);
    // As the clod slumps into the bed its surface colour should converge on the continuous
    // soil-skin palette instead of ending as a differently coloured patch of gravel.
    let bed_material = frame.materials[1];
    let bed_albedo = mix(bed_material.color_a.rgb, bed_material.color_b.rgb, mottling)
        * mix(0.86, 1.08, mottling);
    albedo = mix(albedo, bed_albedo, settle * 0.90);
    albedo *= 1.0 + flecks * material.grain.w;
    let cavities = 1.0 - smoothstep(0.20, 0.52, height);
    albedo *= 1.0 - cavities * 0.22;

    let dust_cover = clamp(
        smoothstep(0.08, 0.85, geometric_normal.y)
            * material.dust.a
            * mix(0.55, 1.45, mottling)
            * (1.0 - 0.35 * abs(flecks)),
        0.0,
        0.55,
    );
    albedo = mix(albedo, material.dust.rgb, dust_cover);

    var roughness = clamp(
        material.pbr.x + (mottling - 0.5) * 2.0 * material.pbr.z
            + abs(flecks) * 0.05 + dust_cover * 0.18,
        0.08,
        1.0,
    );
    roughness = mix(roughness, 0.87, settle);
    let metallic = clamp(material.pbr.y, 0.0, 1.0) * (1.0 - settle);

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
    let specular = distribution * geometry * fresnel / (4.0 * n_dot_v * n_dot_l + 1.0e-4);
    let diffuse_weight = (vec3<f32>(1.0) - fresnel) * (1.0 - metallic);

    let radiance = frame.light_color.rgb * frame.light_direction.w;
    let shadow = shadow_visibility(input.world_position, geometric_normal, light_direction);
    let occlusion = 1.0 - cavities * 0.24 - (1.0 - mottling) * 0.08;
    let direct = (diffuse_weight * albedo + specular) * radiance * n_dot_l * shadow
        * mix(0.84, 1.0, occlusion);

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
