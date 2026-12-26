// Shadow-receiving instanced ground/soil boxes for the particle scene.
//
// This pipeline intentionally leaves `cube.wgsl` and the rigid-body demo untouched. It uses
// the particle scene's frame uniform, shares the 144-byte InstanceRaw vertex layout with the
// box pipeline, and samples the particle shadow map with a small comparison PCF kernel.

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
    materials: array<vec4<f32>, 20>,
}

@group(0) @binding(0) var<uniform> frame: ParticleFrame;
@group(1) @binding(0) var shadow_map: texture_depth_2d;
@group(1) @binding(1) var shadow_sampler: sampler_comparison;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) model_0: vec4<f32>,
    @location(3) model_1: vec4<f32>,
    @location(4) model_2: vec4<f32>,
    @location(5) model_3: vec4<f32>,
    @location(6) normal_0: vec4<f32>,
    @location(7) normal_1: vec4<f32>,
    @location(8) normal_2: vec4<f32>,
    @location(9) normal_3: vec4<f32>,
    @location(10) albedo: vec4<f32>,
}

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_position: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) albedo: vec3<f32>,
}

@vertex
fn vs_main(input: VertexInput) -> VertexOutput {
    var output: VertexOutput;
    let world_position = input.model_0 * input.position.x
        + input.model_1 * input.position.y
        + input.model_2 * input.position.z
        + input.model_3;
    output.clip_position = frame.view_proj * world_position;
    output.world_position = world_position.xyz;
    output.world_normal = (input.normal_0 * input.normal.x
        + input.normal_1 * input.normal.y
        + input.normal_2 * input.normal.z).xyz;
    output.albedo = input.albedo.rgb;
    return output;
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
    let bias = frame.projection.w * (1.25 - 0.6 * ndotl);
    let reference = clamp(ndc.z - bias, 0.0, 1.0);
    let texel = 1.0 / vec2<f32>(textureDimensions(shadow_map));
    let offsets = array<vec2<f32>, 9>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(0.0, -1.0), vec2<f32>(1.0, -1.0),
        vec2<f32>(-1.0, 0.0), vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 0.0),
        vec2<f32>(-1.0, 1.0), vec2<f32>(0.0, 1.0), vec2<f32>(1.0, 1.0),
    );
    var visibility = 0.0;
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

fn hash_ground(position: vec2<f32>) -> f32 {
    let cell = vec2<i32>(floor(position));
    var value = bitcast<u32>(cell.x) * 0x8da6b343u
        ^ bitcast<u32>(cell.y) * 0xd8163841u;
    value = value ^ (value >> 13u);
    value = value * 0x7feb352du;
    value = value ^ (value >> 15u);
    value = value * 0x846ca68bu;
    value = value ^ (value >> 16u);
    return f32(value >> 8u) / 16777216.0;
}

fn ground_noise(position: vec2<f32>) -> f32 {
    let base = floor(position);
    let local = position - base;
    let blend = local * local * (3.0 - 2.0 * local);
    let n00 = hash_ground(base);
    let n10 = hash_ground(base + vec2<f32>(1.0, 0.0));
    let n01 = hash_ground(base + vec2<f32>(0.0, 1.0));
    let n11 = hash_ground(base + vec2<f32>(1.0, 1.0));
    return mix(mix(n00, n10, blend.x), mix(n01, n11, blend.x), blend.y);
}

// The visible soil surface is a continuous procedural crust, not a union of particle
// silhouettes. Its clods, compacted tread marks and fine cracks also cover the area between
// physics grains; particles supply the bulk shape and cast shadows onto this surface.
fn soil_surface(position: vec3<f32>) -> vec2<f32> {
    let planar = vec2<f32>(position.x + position.z * 0.31, position.z - position.x * 0.17);
    let broad = ground_noise(planar * 1.15 + vec2<f32>(4.2, 9.7));
    let clods = ground_noise(planar * 3.7 + vec2<f32>(17.1, 2.3));
    let grit = ground_noise(planar * 13.0 + vec2<f32>(1.9, 21.4));
    let ridge = 1.0 - abs(2.0 * ground_noise(planar * 7.1 + vec2<f32>(8.3)) - 1.0);
    let compacted = smoothstep(0.32, 0.74, broad);
    let height = 0.50 * broad + 0.28 * clods + 0.14 * grit + 0.08 * ridge;
    return vec2<f32>(height, compacted);
}

fn perturbed_ground_normal(
    world_position: vec3<f32>,
    geometric_normal: vec3<f32>,
    height: f32,
    strength: f32,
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
    let magnitude = length(gradient);
    let limited = gradient * (min(magnitude, 80.0) / max(magnitude, 1.0e-6));
    return normalize(geometric_normal - limited * strength);
}

@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
    let geometric_normal = normalize(input.world_normal);
    let surface = soil_surface(input.world_position);
    let top_weight = smoothstep(0.35, 0.9, geometric_normal.y);
    let normal = perturbed_ground_normal(
        input.world_position,
        geometric_normal,
        surface.x,
        0.026 * top_weight,
    );
    let light_direction = normalize(frame.light_direction.xyz);
    let view_direction = normalize(frame.camera_position.xyz - input.world_position);
    let half_direction = normalize(light_direction + view_direction);

    // Low-frequency compacted-dirt variation avoids the shimmering moire that a per-pixel
    // high-frequency pattern produces on a distant, shallow-angle ground plane.
    let broad = 0.5 + 0.5
        * sin(input.world_position.x * 1.9 + sin(input.world_position.z * 1.3) * 1.4)
        * sin(input.world_position.z * 2.3 + cos(input.world_position.x * 1.7) * 1.2);
    let medium = 0.5 + 0.5
        * sin(input.world_position.x * 4.3 + input.world_position.z * 2.9)
        * cos(input.world_position.z * 3.7 - input.world_position.x * 2.1);
    let variation = clamp(0.20 * broad + 0.12 * medium, 0.0, 0.32);
    let dampness = surface.y * (0.6 + 0.4 * ground_noise(input.world_position.xz * 0.71));
    var albedo = input.albedo * (0.84 + 0.26 * variation);
    albedo *= mix(vec3<f32>(1.10, 1.02, 0.92), vec3<f32>(0.79, 0.79, 0.75), dampness);
    let crack = smoothstep(0.72, 0.93, 1.0 - surface.x) * top_weight;
    albedo *= 1.0 - crack * 0.27;
    let roughness = clamp(0.80 + 0.14 * (1.0 - dampness) + 0.08 * variation, 0.08, 1.0);

    let n_dot_l = max(dot(normal, light_direction), 0.0);
    let n_dot_v = max(dot(normal, view_direction), 1.0e-4);
    let n_dot_h = clamp(dot(normal, half_direction), 0.0, 1.0);
    let h_dot_v = clamp(dot(half_direction, view_direction), 0.0, 1.0);

    let f0 = vec3<f32>(0.04);
    let fresnel = fresnel_schlick(h_dot_v, f0);
    let specular = distribution_ggx(n_dot_h, roughness)
        * geometry_schlick_ggx(n_dot_v, roughness)
        * geometry_schlick_ggx(n_dot_l, roughness)
        * fresnel
        / (4.0 * n_dot_v * n_dot_l + 1.0e-4);
    let diffuse_weight = (vec3<f32>(1.0) - fresnel);

    let radiance = frame.light_color.rgb * frame.light_direction.w;
    let shadow = shadow_visibility(input.world_position, normal, light_direction);
    let direct = (diffuse_weight * albedo + specular) * radiance * n_dot_l * shadow;

    let ambient = vec3<f32>(0.085, 0.088, 0.096) * frame.light_color.w;
    return vec4<f32>(direct + diffuse_weight * albedo * ambient * 0.65, 1.0);
}
