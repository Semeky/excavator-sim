// Continuous visual soil skin over settled DEM grains. It is intentionally coarser than the
// physical particles: particle tops below the skin are covered, while protruding clumps stay
// visible. The skin only appears in columns with enough overlapping grains.

const SOIL_GRID_SIZE: u32 = 192u;
const SOIL_HALF_EXTENT: f32 = 4.6;
const SOIL_CELL_SIZE: f32 = (SOIL_HALF_EXTENT * 2.0) / f32(SOIL_GRID_SIZE);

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
@group(1) @binding(0) var<storage, read> surface_state: array<vec4<f32>>;
@group(2) @binding(0) var shadow_map: texture_depth_2d;
@group(2) @binding(1) var shadow_sampler: sampler_comparison;

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_position: vec3<f32>,
}

fn cell_y(cell: vec2<i32>) -> f32 {
    let clamped = clamp(cell, vec2<i32>(0), vec2<i32>(i32(SOIL_GRID_SIZE) - 1));
    let slot = u32(clamped.y) * SOIL_GRID_SIZE + u32(clamped.x);
    let state = surface_state[slot];
    // `settle_surface` already filtered height and coverage in time. Multiply once more by
    // the coverage so a zeroed history starts exactly at the flat ground plane.
    return mix(-0.015, state.x, clamp(state.y, 0.0, 1.0));
}

fn sample_soil_height(vertex: vec2<u32>) -> f32 {
    let point = vec2<f32>(vertex) - vec2<f32>(0.5);
    let base = vec2<i32>(floor(point));
    let blend = point - vec2<f32>(base);
    let low = mix(
        cell_y(base),
        cell_y(base + vec2<i32>(1, 0)),
        blend.x,
    );
    let high = mix(
        cell_y(base + vec2<i32>(0, 1)),
        cell_y(base + vec2<i32>(1, 1)),
        blend.x,
    );
    return mix(low, high, blend.y);
}

@vertex
fn vs_main(@builtin(vertex_index) vertex_index: u32) -> VertexOutput {
    let quad = vertex_index / 6u;
    let corner = vertex_index % 6u;
    let cell = vec2<u32>(quad % SOIL_GRID_SIZE, quad / SOIL_GRID_SIZE);
    var local = vec2<u32>(0, 0);
    if (corner == 1u || corner == 4u) {
        local = vec2<u32>(0, 1);
    } else if (corner == 2u || corner == 3u) {
        local = vec2<u32>(1, 0);
    } else if (corner == 5u) {
        local = vec2<u32>(1, 1);
    }
    let vertex = cell + local;
    let xz = (vec2<f32>(vertex) - vec2<f32>(f32(SOIL_GRID_SIZE) * 0.5))
        * SOIL_CELL_SIZE;
    let height = sample_soil_height(vertex);

    var output: VertexOutput;
    let world = vec3<f32>(xz.x, height, xz.y);
    output.clip_position = frame.view_proj * vec4<f32>(world, 1.0);
    output.world_position = world;
    return output;
}

fn hash_soil(position: vec2<f32>) -> f32 {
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

fn soil_value_noise(position: vec2<f32>) -> f32 {
    let base = floor(position);
    let local = position - base;
    let blend = local * local * (3.0 - 2.0 * local);
    let n00 = hash_soil(base);
    let n10 = hash_soil(base + vec2<f32>(1.0, 0.0));
    let n01 = hash_soil(base + vec2<f32>(0.0, 1.0));
    let n11 = hash_soil(base + vec2<f32>(1.0, 1.0));
    return mix(mix(n00, n10, blend.x), mix(n01, n11, blend.x), blend.y);
}

fn soil_relief(position: vec3<f32>) -> f32 {
    let planar = position.xz + vec2<f32>(position.y * 0.37, -position.y * 0.23);
    let clods = soil_value_noise(planar * 11.0 + vec2<f32>(1.3, 8.7));
    let grains = soil_value_noise(planar * 31.0 + vec2<f32>(9.1, 2.4));
    let cracks = 1.0 - abs(2.0 * soil_value_noise(planar * 6.3) - 1.0);
    return 0.48 * clods + 0.32 * grains + 0.20 * cracks;
}

fn perturb_surface_normal(world_position: vec3<f32>, normal: vec3<f32>, height: f32) -> vec3<f32> {
    let height_dx = dpdx(height);
    let height_dy = dpdy(height);
    let position_dx = dpdx(world_position);
    let position_dy = dpdy(world_position);
    let r1 = cross(position_dy, normal);
    let r2 = cross(normal, position_dx);
    let determinant = dot(position_dx, r1);
    if (abs(determinant) < 1.0e-9) {
        return normal;
    }
    let gradient = sign(determinant)
        * (height_dx * r1 + height_dy * r2) / abs(determinant);
    let magnitude = length(gradient);
    let limited = gradient * (min(magnitude, 120.0) / max(magnitude, 1.0e-6));
    return normalize(normal - limited * 0.022);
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
    return select(
        visibility / 9.0,
        1.0,
        !inside,
    );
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

@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
    let material = frame.materials[1];
    // Recover the rendered terrain normal from derivatives of the heightfield surface.
    // This avoids four extra height-buffer reads for every vertex at the skin boundary.
    var geometric_normal = normalize(cross(
        dpdy(input.world_position),
        dpdx(input.world_position),
    ));
    if (geometric_normal.y < 0.0) {
        geometric_normal = -geometric_normal;
    }
    let relief = soil_relief(input.world_position);
    let detail = soil_value_noise(input.world_position.xz * 72.0);
    let normal = perturb_surface_normal(input.world_position, geometric_normal, relief);
    let light_direction = normalize(frame.light_direction.xyz);
    let view_direction = normalize(frame.camera_position.xyz - input.world_position);
    let half_direction = normalize(light_direction + view_direction);

    var albedo = mix(material.color_a.rgb, material.color_b.rgb, smoothstep(0.20, 0.85, relief));
    albedo *= mix(0.78, 1.12, relief) * mix(0.84, 1.08, detail);
    let crevice = smoothstep(0.24, 0.46, relief);
    albedo *= mix(0.64, 1.0, crevice);
    albedo = mix(albedo, material.dust.rgb, 0.16 * smoothstep(0.62, 0.95, detail));

    let roughness = clamp(0.87 + (relief - 0.5) * 0.16, 0.08, 1.0);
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
    let diffuse_weight = vec3<f32>(1.0) - fresnel;
    let radiance = frame.light_color.rgb * frame.light_direction.w;
    let shadow = shadow_visibility(input.world_position, geometric_normal, light_direction);
    let direct = (diffuse_weight * albedo + specular) * radiance * n_dot_l * shadow
        * mix(0.76, 1.0, crevice);
    let sky_mask = clamp(normal.y * 0.5 + 0.5, 0.0, 1.0);
    let ambient = mix(
        vec3<f32>(0.045, 0.036, 0.028),
        vec3<f32>(0.16, 0.19, 0.24),
        sky_mask,
    ) * frame.light_color.w;
    return vec4<f32>(
        direct + diffuse_weight * albedo * ambient * 0.72 * mix(0.68, 1.0, crevice),
        1.0,
    );
}
