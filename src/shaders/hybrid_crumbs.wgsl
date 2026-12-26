// Tiny solid soil crumbs thrown out by strong impacts and decelerations.
//
// The crumbs are simulated by hybrid_compute.wgsl in a renderer-owned ring pool. This
// module draws each active crumb as a small, faceted, spinning octahedron (24 vertices per
// instance, six base vertices from vertex_index) using the emitting grain's material. They
// are opaque, depth-tested, depth-writing and receive the scene's directional shadow, so no
// sorting or blending is involved.
//
// Group 0: ParticleFrame uniform. Group 1: crumb pool. Group 2: shadow map and sampler.

struct Crumb {
    position_and_size: vec4<f32>,
    velocity_and_life: vec4<f32>,
    orientation: vec4<f32>,
    angular_and_seed: vec4<f32>,
    age_and_material: vec4<f32>,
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
@group(1) @binding(0) var<storage, read> crumbs: array<Crumb>;
@group(2) @binding(0) var shadow_map: texture_depth_2d;
@group(2) @binding(1) var shadow_sampler: sampler_comparison;

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_position: vec3<f32>,
    @location(1) @interpolate(flat) material_index: u32,
    @location(2) @interpolate(flat) crumb_seed: f32,
    @location(3) @interpolate(flat) roughness: f32,
}

// Octahedron: 6 vertices, 8 faces, 24 non-indexed vertices. Winding is irrelevant because
// the crumb pipeline renders both faces and derives a camera-facing flat normal.
const OCTAHEDRON_FACES: array<u32, 24> = array<u32, 24>(
    0u, 2u, 4u, 2u, 1u, 4u, 1u, 3u, 4u, 3u, 0u, 4u,
    2u, 0u, 5u, 1u, 2u, 5u, 3u, 1u, 5u, 0u, 3u, 5u,
);

fn octahedron_vertex(index: u32) -> vec3<f32> {
    let vertices = array<vec3<f32>, 6>(
        vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(-1.0, 0.0, 0.0),
        vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, -1.0, 0.0),
        vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(0.0, 0.0, -1.0),
    );
    return vertices[index];
}

fn crumb_random(seed: f32, salt: f32) -> f32 {
    return fract(sin(seed * 91.7 + salt * 17.3) * 43758.5453);
}

fn quat_rotate_crumb(quaternion: vec4<f32>, vector: vec3<f32>) -> vec3<f32> {
    let imaginary = quaternion.xyz;
    let doubled_cross = 2.0 * cross(imaginary, vector);
    return vector + quaternion.w * doubled_cross + cross(imaginary, doubled_cross);
}

@vertex
fn vs_main(
    @builtin(vertex_index) vertex_index: u32,
    @builtin(instance_index) instance_index: u32,
) -> VertexOutput {
    var output: VertexOutput;
    output.clip_position = vec4<f32>(0.0, 0.0, 2.0, 1.0);
    output.world_position = vec3<f32>(0.0);
    output.material_index = 0u;
    output.crumb_seed = 0.0;
    output.roughness = 1.0;

    let crumb = crumbs[instance_index];
    let lifetime = crumb.velocity_and_life.w;
    let age = crumb.age_and_material.x;
    if (lifetime <= 0.0 || age >= lifetime) {
        return output;
    }
    let seed = crumb.angular_and_seed.w;
    let remaining = 1.0 - age / lifetime;
    let shrink = smoothstep(0.0, 0.24, remaining);
    let size = crumb.age_and_material.z * shrink;
    if (size <= 0.0) {
        return output;
    }

    let corner = octahedron_vertex(OCTAHEDRON_FACES[vertex_index % 24u]);
    // Each crumb is a different angular chip: squashed, stretched and tilted.
    let shape = vec3<f32>(
        0.72 + 0.42 * crumb_random(seed, 1.0),
        0.58 + 0.40 * crumb_random(seed, 2.0),
        0.72 + 0.42 * crumb_random(seed, 3.0),
    );
    let local = corner * shape * size;
    let rotated = quat_rotate_crumb(crumb.orientation, local);
    let world_position = crumb.position_and_size.xyz + rotated;

    output.clip_position = frame.view_proj * vec4<f32>(world_position, 1.0);
    output.world_position = world_position;
    output.material_index = u32(crumb.age_and_material.y + 0.5);
    output.crumb_seed = seed + f32(instance_index) * 0.618;
    output.roughness = clamp(
        frame.materials[output.material_index].pbr.x + shape.y * 0.1,
        0.1,
        1.0,
    );
    return output;
}

fn shadow_visibility(world_position: vec3<f32>, normal: vec3<f32>, light_direction: vec3<f32>) -> f32 {
    let offset_position = world_position + normal * 0.01;
    let light_clip = frame.shadow_view_proj * vec4<f32>(offset_position, 1.0);
    let inverse_w = 1.0 / max(abs(light_clip.w), 1.0e-5);
    let ndc = light_clip.xyz * inverse_w;
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    let inside = uv.x >= 0.0 && uv.x <= 1.0 && uv.y >= 0.0 && uv.y <= 1.0
        && ndc.z >= 0.0 && ndc.z <= 1.0;
    let clamped_uv = clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0));
    let ndotl = clamp(dot(normal, light_direction), 0.0, 1.0);
    let bias = frame.projection.w * (0.45 + 0.7 * (1.0 - ndotl));
    let reference = clamp(ndc.z - bias, 0.0, 1.0);
    let texel = 1.0 / vec2<f32>(textureDimensions(shadow_map));
    var visibility = 0.0;
    let offsets = array<vec2<f32>, 4>(
        vec2<f32>(-0.75, -0.75), vec2<f32>(0.75, -0.75),
        vec2<f32>(-0.75, 0.75), vec2<f32>(0.75, 0.75),
    );
    for (var index = 0u; index < 4u; index = index + 1u) {
        visibility += textureSampleCompareLevel(
            shadow_map,
            shadow_sampler,
            clamped_uv + offsets[index] * texel,
            reference,
        );
    }
    visibility = visibility * 0.25;
    return select(visibility, 1.0, !inside);
}

@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
    let material = frame.materials[input.material_index];
    let view_direction = normalize(frame.camera_position.xyz - input.world_position);
    // Flat normal of the visible facet straight from the triangle plane; the camera-facing
    // sign makes back faces shade like front faces without a second pipeline.
    var normal = normalize(cross(dpdx(input.world_position), dpdy(input.world_position)));
    if (dot(normal, view_direction) < 0.0) {
        normal = -normal;
    }
    let light_direction = normalize(frame.light_direction.xyz);
    let half_direction = normalize(light_direction + view_direction);
    let n_dot_l = max(dot(normal, light_direction), 0.0);
    let n_dot_v = max(dot(normal, view_direction), 1.0e-4);
    let n_dot_h = clamp(dot(normal, half_direction), 0.0, 1.0);

    let mottling = clamp(
        0.35 + 0.45 * crumb_random(input.crumb_seed, 5.0) + 0.2 * normal.y,
        0.0,
        1.0,
    );
    var albedo = mix(material.color_a.rgb, material.color_b.rgb, mottling);
    // Freshly broken faces are a little lighter than weathered clods.
    albedo *= 0.92 + 0.28 * crumb_random(input.crumb_seed, 9.0);
    let roughness = input.roughness;
    let alpha = roughness * roughness;
    let alpha_squared = alpha * alpha;
    let denominator = n_dot_h * n_dot_h * (alpha_squared - 1.0) + 1.0;
    let distribution = alpha_squared / (3.14159265 * denominator * denominator + 1.0e-6);
    let fresnel = 0.04 + 0.96 * pow(1.0 - clamp(dot(half_direction, view_direction), 0.0, 1.0), 5.0);
    let specular = vec3<f32>(distribution * fresnel * 0.5 / (4.0 * n_dot_v + 1.0e-4));

    let shadow = shadow_visibility(input.world_position, normal, light_direction);
    let radiance = frame.light_color.rgb * frame.light_direction.w;
    let direct = (albedo + specular) * radiance * n_dot_l * shadow;
    let sky_mask = clamp(normal.y * 0.5 + 0.5, 0.0, 1.0);
    let ambient = mix(
        vec3<f32>(0.045, 0.036, 0.028),
        vec3<f32>(0.16, 0.19, 0.24),
        sky_mask,
    ) * frame.light_color.w;
    let ambient_diffuse = albedo * ambient * 0.62;
    return vec4<f32>(direct + ambient_diffuse, 1.0);
}
