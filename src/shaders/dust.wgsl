// Renderer-owned dust effects for the particle demo.
//
// Dust is inferred entirely on the GPU from the DEM particle buffer and a renderer-side copy
// of the previous frame's velocity. Falling grains shed a thin trail; sudden frame-to-frame
// velocity changes (landing and collisions) emit a larger puff. Nothing here feeds back into
// physics. Dust billboards are integrated with frame time, depth-tested, alpha blended and
// softened against a copy of the opaque scene depth.

struct Particle {
    position: vec3<f32>,
    radius: f32,
    velocity: vec3<f32>,
    mass: f32,
    orientation: vec4<f32>,
    angular_velocity: vec3<f32>,
    clump_seed: u32,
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

struct DustState {
    emitted_this_frame: atomic<u32>,
    cursor: atomic<u32>,
    padding: vec2<u32>,
}

struct DustParticle {
    // xyz position, w age in seconds
    position_and_age: vec4<f32>,
    // xyz velocity, w lifetime; a zero lifetime marks an inactive slot
    velocity_and_life: vec4<f32>,
    // x start size, y end size, z opacity, w seed
    size_opacity_seed: vec4<f32>,
    // rgb linear dust tint, a reserved
    tint: vec4<f32>,
}

@group(0) @binding(0) var<uniform> frame: ParticleFrame;

@group(1) @binding(0) var<storage, read> particles: array<Particle>;
@group(1) @binding(1) var<storage, read_write> previous_velocities: array<vec4<f32>>;
@group(1) @binding(2) var<storage, read_write> dust_state: DustState;
@group(1) @binding(3) var<storage, read_write> dust_particles: array<DustParticle>;

const DUST_GRAVITY: f32 = 0.24;
const DUST_DRAG: f32 = 2.3;
const MAX_DUST_OPACITY: f32 = 0.5;

fn mix32(value: u32) -> u32 {
    var mixed = value;
    mixed = mixed ^ (mixed >> 16u);
    mixed = mixed * 0x7feb352du;
    mixed = mixed ^ (mixed >> 15u);
    mixed = mixed * 0x846ca68bu;
    mixed = mixed ^ (mixed >> 16u);
    return mixed;
}

// Keep in sync with material_for_particle in particle_visuals.rs. Dust can then pick the
// same tint without adding another storage buffer to the emission compute stage.
fn material_for_index(index: u32) -> u32 {
    let roll = mix32(index ^ 0xa5a55a5au) >> 8u;
    if (roll < 4026532u) {
        return 0u;
    }
    if (roll < 11408507u) {
        return 1u;
    }
    if (roll < 15267266u) {
        return 2u;
    }
    return 3u;
}

fn random_unit(value: u32) -> f32 {
    return f32(mix32(value) >> 8u) / 16777216.0;
}

@compute @workgroup_size(64)
fn emit_dust(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let index = invocation.x;
    let count = u32(frame.counts.x);
    if (index >= count) {
        return;
    }

    let particle = particles[index];
    let previous = previous_velocities[index];
    previous_velocities[index] = vec4<f32>(particle.velocity, 1.0);

    let frame_index = u32(frame.camera_up.w);
    if (frame_index == 0u) {
        return;
    }

    let velocity = particle.velocity;
    let fall_speed = max(-velocity.y, 0.0);
    let impact = length(velocity - previous.xyz);

    // Per-particle, per-rendered-frame probabilities. The atomic budget below caps the total,
    // so a large collision never turns into an unbounded particle burst.
    var fall_probability = 0.0;
    if (fall_speed > 0.9) {
        fall_probability = clamp((fall_speed - 0.7) * 0.00055, 0.0, 0.0035);
    }
    let impact_probability = clamp((impact - 0.45) * 0.011, 0.0, 0.06);
    let total_probability = fall_probability + impact_probability;
    if (total_probability <= 0.0) {
        return;
    }

    let random = random_unit(index ^ (frame_index * 747796405u) ^ 0x9e3779b9u);
    if (random >= total_probability) {
        return;
    }

    let reservation = atomicAdd(&dust_state.emitted_this_frame, 1u);
    let maximum_emissions = u32(frame.counts.y);
    if (reservation >= maximum_emissions) {
        return;
    }

    let capacity = max(u32(frame.counts.z), 1u);
    let slot = atomicAdd(&dust_state.cursor, 1u) % capacity;

    let event_random = random_unit(index ^ (frame_index * 2246822519u) ^ 0x51ed270bu);
    let random_a = random_unit(index ^ (frame_index * 3266489917u) ^ 0x9e3779b9u);
    let random_b = random_unit(index ^ (frame_index * 668265263u) ^ 0x7f4a7c15u);
    let angle = random_unit(index ^ (frame_index * 374761393u) ^ 0x3c6ef372u) * 6.283185307;
    let radial = vec3<f32>(cos(angle), 0.0, sin(angle));
    let is_impact = random < impact_probability;

    var position = particle.position;
    var dust_velocity = velocity * 0.08;
    var lifetime = 1.0;
    var start_size = particle.radius;
    var end_size = particle.radius * 4.0;

    if (is_impact) {
        position += vec3<f32>(
            random_a - 0.5,
            -0.55,
            random_b - 0.5,
        ) * particle.radius * 1.3;
        let power = clamp(impact * 0.4, 0.25, 1.6);
        dust_velocity += radial * (0.55 + 0.75 * power) * (0.7 + 0.8 * random_a);
        dust_velocity.y = 0.34 + 0.55 * power * (0.4 + 0.6 * random_b)
            + velocity.y * 0.04;
        dust_velocity += velocity * 0.06;
        lifetime = 1.5 + event_random * 1.5;
        start_size = particle.radius * (1.35 + 0.8 * random_a);
        end_size = start_size * (4.2 + 2.3 * random_b);
    } else {
        position += vec3<f32>(
            random_a - 0.5,
            (random_b - 0.5) * 0.8,
            event_random - 0.5,
        ) * particle.radius * 1.8;
        dust_velocity = velocity * 0.09
            + radial * (0.06 + 0.12 * event_random)
            + vec3<f32>(0.0, 0.04 + 0.12 * random_a, 0.0);
        lifetime = 0.8 + event_random * 1.0;
        start_size = particle.radius * (0.62 + 0.45 * random_a);
        end_size = start_size * (3.2 + 2.2 * random_b);
    }

    let material = frame.materials[material_for_index(index)];
    let base_tint = mix(
        material.dust.rgb,
        material.color_a.rgb,
        0.10 + 0.10 * event_random,
    ) * (0.94 + 0.14 * random_b);
    var opacity = material.dust.a * (0.72 + 0.52 * event_random);
    if (is_impact) {
        opacity *= 1.42;
    } else {
        opacity *= 0.75;
    }
    opacity = clamp(opacity, 0.04, MAX_DUST_OPACITY);

    dust_particles[slot].position_and_age = vec4<f32>(position, 0.0);
    dust_particles[slot].velocity_and_life = vec4<f32>(dust_velocity, lifetime);
    dust_particles[slot].size_opacity_seed = vec4<f32>(
        start_size,
        end_size,
        opacity,
        event_random * 97.0 + particle.radius * 11.0,
    );
    dust_particles[slot].tint = vec4<f32>(base_tint, 1.0);
}

@compute @workgroup_size(64)
fn integrate_dust(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let index = invocation.x;
    if (index >= u32(frame.counts.z)) {
        return;
    }

    let dt = max(frame.camera_right.w, 0.0);
    let dust = dust_particles[index];
    let age = dust.position_and_age.w;
    let lifetime = dust.velocity_and_life.w;
    if (lifetime <= 0.0 || age >= lifetime) {
        return;
    }

    let new_age = age + dt;
    if (new_age >= lifetime) {
        dust_particles[index].velocity_and_life.w = 0.0;
        dust_particles[index].size_opacity_seed.z = 0.0;
        return;
    }

    var velocity = dust.velocity_and_life.xyz;
    velocity = velocity * exp(-DUST_DRAG * dt);
    velocity.y -= DUST_GRAVITY * dt;
    var position = dust.position_and_age.xyz + velocity * dt;
    if (position.y < 0.035) {
        position.y = 0.035;
        velocity.y = max(velocity.y, 0.0);
        velocity.x *= 0.86;
        velocity.z *= 0.86;
    }

    dust_particles[index].position_and_age = vec4<f32>(position, new_age);
    dust_particles[index].velocity_and_life = vec4<f32>(velocity, lifetime);
}
