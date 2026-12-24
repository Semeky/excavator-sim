// Scene data is shared by both stages. Layout matches `SceneUniform` in renderer.rs:
// two column-major matrices followed by three vec4 values (176 bytes, 16-byte aligned).
struct Scene {
    view_proj: mat4x4<f32>,
    model: mat4x4<f32>,
    // xyz = unit vector pointing toward the directional light, w = unused
    light_direction: vec4<f32>,
    // rgb = light color, a = intensity
    light_color: vec4<f32>,
    // rgb = linear albedo, a = unused
    albedo: vec4<f32>,
}

@group(0) @binding(0)
var<uniform> scene: Scene;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
}

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_normal: vec3<f32>,
}

@vertex
fn vs_main(input: VertexInput) -> VertexOutput {
    var output: VertexOutput;
    let world_position = scene.model * vec4<f32>(input.position, 1.0);
    output.clip_position = scene.view_proj * world_position;
    // The model matrix contains rotations only, so it is safe to transform normals with it.
    output.world_normal = (scene.model * vec4<f32>(input.normal, 0.0)).xyz;
    return output;
}

@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
    let normal = normalize(input.world_normal);
    let light_direction = normalize(scene.light_direction.xyz);
    let n_dot_l = max(dot(normal, light_direction), 0.0);

    // Lambert diffuse: albedo * incoming light * cos(theta). No specular or ambient term.
    let radiance = scene.light_color.rgb * scene.light_color.a;
    let color = scene.albedo.rgb * radiance * n_dot_l;
    // The surface format is sRGB, so the hardware converts linear output to sRGB on write.
    return vec4<f32>(color, 1.0);
}
