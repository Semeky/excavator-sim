// Scene data is shared by both stages. Layout matches `SceneUniform` in renderer.rs:
// one column-major matrix followed by two vec4 values (96 bytes, 16-byte aligned).
struct Scene {
    view_proj: mat4x4<f32>,
    // xyz = unit vector pointing toward the directional light, w = unused
    light_direction: vec4<f32>,
    // rgb = light color, a = intensity
    light_color: vec4<f32>,
}

@group(0) @binding(0)
var<uniform> scene: Scene;

// Per-instance data: four model columns, four normal-matrix columns and linear albedo.
// The layout matches `InstanceRaw` in renderer.rs (144 bytes).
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
    @location(0) world_normal: vec3<f32>,
    @location(1) albedo: vec3<f32>,
}

@vertex
fn vs_main(input: VertexInput) -> VertexOutput {
    var output: VertexOutput;
    let world_position = input.model_0 * input.position.x
        + input.model_1 * input.position.y
        + input.model_2 * input.position.z
        + input.model_3;
    output.clip_position = scene.view_proj * world_position;
    // The per-instance normal matrix is the inverse transpose of the model's linear part.
    output.world_normal = (input.normal_0 * input.normal.x
        + input.normal_1 * input.normal.y
        + input.normal_2 * input.normal.z).xyz;
    output.albedo = input.albedo.rgb;
    return output;
}

@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
    let normal = normalize(input.world_normal);
    let light_direction = normalize(scene.light_direction.xyz);
    let n_dot_l = max(dot(normal, light_direction), 0.0);

    // Lambert diffuse: albedo * incoming light * cos(theta). No specular or ambient term.
    let radiance = scene.light_color.rgb * scene.light_color.a;
    let color = input.albedo * radiance * n_dot_l;
    // The surface format is sRGB, so the hardware converts linear output to sRGB on write.
    return vec4<f32>(color, 1.0);
}
