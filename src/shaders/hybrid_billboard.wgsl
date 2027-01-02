// Indexed low-poly 3D grains. Shared prebuilt rock LOD; no per-vertex topology generation.
// Legacy billboard list binding now contains solid grain instances.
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


struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
}
struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) local: vec3<f32>,
    @location(3) @interpolate(flat) material: u32,
    @location(4) @interpolate(flat) seed: u32,
}
struct ShadowOutput { @builtin(position) clip_position: vec4<f32>, }

fn rotate(q: vec4<f32>, p: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz,p);
    return p + q.w*t + cross(q.xyz,t);
}
fn grain_scale(a: Appearance, radius: f32) -> vec3<f32> {
    let asymmetry = f32(a.seed & 255u)/255.0;
    return radius*a.size_scale*vec3<f32>(1.0, a.flatness, 0.80+0.20*asymmetry);
}
@vertex
fn vs_main(input: VertexInput, @builtin(instance_index) instance: u32) -> VertexOutput {
    let index = billboard_list[instance];
    let p = particles[index];
    let a = appearances[index];
    let scale = grain_scale(a,p.radius);
    let world = p.position+rotate(p.orientation,input.position*scale);
    // Sand uses rounded normals; soil and gravel keep their chipped facets.
    let smoothness = select(0.25, 0.85, a.material == 0u || a.material == 3u);
    let n = normalize(mix(input.normal,normalize(input.position),smoothness)/scale);
    var out: VertexOutput;
    out.clip_position = frame.view_proj*vec4<f32>(world,1.0);
    out.world_position = world;
    out.normal = rotate(p.orientation,n);
    out.local = input.position;
    out.material = a.material;
    out.seed = a.seed;
    return out;
}
@vertex
fn vs_shadow(input: VertexInput, @builtin(instance_index) instance: u32) -> ShadowOutput {
    let index = billboard_list[instance];
    let p = particles[index];
    let a = appearances[index];
    let world = p.position+rotate(p.orientation,input.position*grain_scale(a,p.radius));
    return ShadowOutput(frame.shadow_view_proj*vec4<f32>(world,1.0));
}
fn noise(p: vec3<f32>, seed: u32) -> f32 {
    let cell = vec3<i32>(floor(p));
    var h = bitcast<u32>(cell.x)*73856093u ^ bitcast<u32>(cell.y)*19349663u
        ^ bitcast<u32>(cell.z)*83492791u ^ seed;
    h = (h ^ (h >> 16u))*0x7feb352du;
    h = (h ^ (h >> 15u))*0x846ca68bu;
    return f32((h ^ (h >> 16u)) >> 8u)/16777216.0;
}
fn shadow_visibility(world: vec3<f32>, normal: vec3<f32>) -> f32 {
    let clip = frame.shadow_view_proj*vec4<f32>(world+normal*0.003,1.0);
    let ndc = clip.xyz/clip.w;
    let uv = vec2<f32>(ndc.x*0.5+0.5,0.5-ndc.y*0.5);
    let visible = textureSampleCompareLevel(shadow_map,shadow_sampler,
        clamp(uv,vec2<f32>(0.0),vec2<f32>(1.0)),ndc.z-frame.projection.w);
    return select(1.0,visible,all(uv >= vec2<f32>(0.0)) && all(uv <= vec2<f32>(1.0))
        && ndc.z >= 0.0 && ndc.z <= 1.0);
}
@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
    let material = frame.materials[input.material];
    let n = normalize(input.normal);
    let mottling = noise(input.local*3.0,input.seed);
    let grit = noise(input.local*19.0,input.seed);
    var albedo = mix(material.color_a.rgb,material.color_b.rgb,mottling*0.65+0.15);
    albedo *= 0.92+0.16*grit;
    albedo = mix(albedo,material.dust.rgb,max(n.y,0.0)*material.dust.a*0.25);
    let l = normalize(frame.light_direction.xyz);
    let v = normalize(frame.camera_position.xyz-input.world_position);
    let h = normalize(l+v);
    let diffuse = max(dot(n,l),0.0);
    let specular = pow(max(dot(n,h),0.0),mix(48.0,4.0,material.pbr.x))*0.035;
    let shadow = shadow_visibility(input.world_position,n);
    let direct = (albedo*diffuse+vec3<f32>(specular))*frame.light_color.rgb
        *frame.light_direction.w*shadow;
    let ambient = mix(vec3<f32>(0.045,0.036,0.028),vec3<f32>(0.16,0.19,0.24),n.y*0.5+0.5);
    return vec4<f32>(direct+albedo*ambient*frame.light_color.w*0.62,1.0);
}
