// Instanced particles. The vertex buffer is a unit sphere; each instance reads one
// 32-byte Particle from a read-only storage buffer written by the DEM compute path.

struct Scene {
    view_proj: mat4x4<f32>,
    light_direction: vec4<f32>,
    light_color: vec4<f32>,
}

struct Particle {
    position: vec3<f32>,
    radius: f32,
    velocity: vec3<f32>,
    mass: f32,
}

@group(0) @binding(0) var<uniform> scene: Scene;
@group(1) @binding(0) var<storage, read> particles: array<Particle>;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
}

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_normal: vec3<f32>,
    @location(1) albedo: vec3<f32>,
}

@vertex
fn vs_main(
    input: VertexInput,
    @builtin(instance_index) instance_index: u32,
) -> VertexOutput {
    let particle = particles[instance_index];
    let world_position = particle.position + input.position * particle.radius;

    var output: VertexOutput;
    output.clip_position = scene.view_proj * vec4<f32>(world_position, 1.0);
    // A uniform positive radius scale leaves normals unchanged.
    output.world_normal = input.normal;

    // A per-grain mix of three linear-light soil colors. The sRGB target performs the
    // transfer function after lighting. Variation makes individual grains readable.
    let noise = fract(sin(f32(instance_index) * 12.9898 + 1.0) * 43758.5453);
    let dark_soil = vec3<f32>(0.30499, 0.17144, 0.06848);
    let mid_soil = vec3<f32>(0.43415, 0.25415, 0.10224);
    let light_soil = vec3<f32>(0.57758, 0.39157, 0.18782);
    var albedo = mix(dark_soil, mid_soil, noise * 2.0);
    if (noise > 0.5) {
        albedo = mix(mid_soil, light_soil, (noise - 0.5) * 2.0);
    }
    output.albedo = albedo;
    return output;
}

@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
    let normal = normalize(input.world_normal);
    let light_direction = normalize(scene.light_direction.xyz);
    let n_dot_l = max(dot(normal, light_direction), 0.0);
    let radiance = scene.light_color.rgb * scene.light_color.a;
    return vec4<f32>(input.albedo * radiance * n_dot_l, 1.0);
}
