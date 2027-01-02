struct Scene {
    view_proj: mat4x4<f32>,
    light_direction: vec4<f32>,
    light_color: vec4<f32>,
}
struct Joint {
    model: mat4x4<f32>,
    normal: mat4x4<f32>,
}
@group(0) @binding(0) var<uniform> scene: Scene;
@group(1) @binding(0) var<uniform> joints: array<Joint, 13>;
struct Output {
    @builtin(position) position: vec4<f32>,
    @location(0) normal: vec3<f32>,
    @location(1) albedo: vec3<f32>,
}
@vertex
fn vs_main(@location(0) joint: u32, @location(1) position: vec3<f32>,
    @location(2) normal: vec3<f32>, @location(3) albedo: vec3<f32>) -> Output {
    var out: Output;
    out.position = scene.view_proj * joints[joint].model * vec4<f32>(position, 1.0);
    out.normal = (joints[joint].normal * vec4<f32>(normal, 0.0)).xyz;
    out.albedo = albedo;
    return out;
}
@fragment
fn fs_main(in: Output) -> @location(0) vec4<f32> {
    let normal = normalize(in.normal);
    let diffuse = max(dot(normal, normalize(scene.light_direction.xyz)), 0.0);
    let ambient = 0.22 + 0.12 * max(normal.y, 0.0);
    return vec4<f32>(in.albedo * (ambient + diffuse * scene.light_color.a * 0.7), 1.0);
}
