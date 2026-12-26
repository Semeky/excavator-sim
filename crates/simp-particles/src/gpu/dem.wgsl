// SIMP Particles GPU DEM path. The force model mirrors src/solver.rs:
// linear normal spring + restitution-derived dashpot, then Coulomb friction.
// Friction is relaxed with Jacobi passes so no cross-workgroup velocity races occur.

struct Particle {
    position: vec3<f32>,
    radius: f32,
    velocity: vec3<f32>,
    mass: f32,
}

struct ForceRecord {
    // xyz = accumulated normal force, or a staged friction velocity delta.
    // w = 1 when the particle had at least one contact during this step.
    force: vec4<f32>,
    // Velocity before normal integration, used to evaluate the Coulomb bound in friction.
    previous_velocity: vec4<f32>,
}

struct GridEntry {
    next: i32,
    // Scalar fields keep the WGSL layout at 16 bytes, matching the Rust GridEntry.
    cell_x: i32,
    cell_y: i32,
    cell_z: i32,
}

struct Collider {
    kind: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
    // Plane: normal in xyz. Sphere or box: centre in xyz.
    primary: vec4<f32>,
    // Plane: offset in x. Sphere: radius in x. Box: half extents in xyz.
    shape: vec4<f32>,
    // Oriented box: world-from-local rotation quaternion `[x, y, z, w]`.
    frame: vec4<f32>,
}

struct Params {
    // xyz = gravity, w = dt.
    gravity_dt: vec4<f32>,
    // x = cell size, y = inverse cell size.
    grid: vec4<f32>,
    // x = particle count, y = table size, z = collider count, w = friction passes.
    counts: vec4<u32>,
    // x = normal stiffness, y = friction, z = damping ratio, w = linear drag.
    material: vec4<f32>,
    // x = sleep speed, y = sleep time, z = wake speed, w = friction relaxation.
    sleep: vec4<f32>,
    // GPU path supports up to eight static plane/sphere/AABB/OBB colliders inline.
    colliders: array<Collider, 8>,
}

@group(0) @binding(0) var<storage, read_write> particles: array<Particle>;
@group(0) @binding(1) var<storage, read_write> force_records: array<ForceRecord>;
@group(0) @binding(2) var<storage, read_write> grid_entries: array<GridEntry>;
// One atomic state buffer keeps the backend within four storage buffers per shader stage.
// [0, table_size) are hash heads (i32 bit patterns), then asleep flags, then quiet timers
// (f32 bit patterns).
@group(0) @binding(3) var<storage, read_write> state: array<atomic<u32>>;
@group(0) @binding(4) var<uniform> params: Params;

struct ColliderHit {
    normal: vec3<f32>,
    penetration: f32,
}

struct PairNormal {
    // Unit vector from the first particle to the second.
    normal: vec3<f32>,
    force: f32,
    contact: bool,
}

fn missed() -> ColliderHit {
    return ColliderHit(vec3<f32>(0.0, 0.0, 0.0), -1.0);
}

fn is_asleep(index: u32) -> bool {
    return atomicLoad(&state[params.counts.y + index]) != 0u;
}

fn simulation_dt() -> f32 {
    return params.gravity_dt.w;
}

fn quiet_timer_slot(index: u32) -> u32 {
    return params.counts.y + params.counts.x + index;
}

fn cell_coords(position: vec3<f32>) -> vec3<i32> {
    return vec3<i32>(floor(position * params.grid.y));
}

fn entry_cell(entry: GridEntry) -> vec3<i32> {
    return vec3<i32>(entry.cell_x, entry.cell_y, entry.cell_z);
}

// Must stay bit-for-bit equivalent to the integer hash in src/grid.rs.
fn cell_hash(cell: vec3<i32>) -> u32 {
    var hash = (bitcast<u32>(cell.x) * 0x9e3779b1u)
        ^ (bitcast<u32>(cell.y) * 0x85ebca77u)
        ^ (bitcast<u32>(cell.z) * 0xc2b2ae3du);
    hash = hash ^ (hash >> 16u);
    hash = hash * 0x7feb352du;
    hash = hash ^ (hash >> 15u);
    hash = hash * 0x846ca68bu;
    hash = hash ^ (hash >> 16u);
    return hash & (params.counts.y - 1u);
}

fn quat_rotate(quaternion: vec4<f32>, vector: vec3<f32>) -> vec3<f32> {
    let imaginary = quaternion.xyz;
    let doubled_cross = 2.0 * cross(imaginary, vector);
    return vector + quaternion.w * doubled_cross + cross(imaginary, doubled_cross);
}

fn quat_rotate_inverse(quaternion: vec4<f32>, vector: vec3<f32>) -> vec3<f32> {
    return quat_rotate(vec4<f32>(-quaternion.xyz, quaternion.w), vector);
}

fn local_box_hit(local: vec3<f32>, half_extents: vec3<f32>, radius: f32) -> ColliderHit {
    let closest = clamp(local, -half_extents, half_extents);
    let outside = local - closest;
    let distance_squared = dot(outside, outside);
    if (distance_squared > 1.0e-16) {
        let distance = sqrt(distance_squared);
        if (distance >= radius) {
            return missed();
        }
        return ColliderHit(outside / distance, radius - distance);
    }

    // The centre is inside or on the box: leave through the closest face.
    var best_distance = half_extents.x - abs(local.x);
    var normal = vec3<f32>(select(-1.0, 1.0, local.x >= 0.0), 0.0, 0.0);
    let distance_y = half_extents.y - abs(local.y);
    if (distance_y < best_distance) {
        best_distance = distance_y;
        normal = vec3<f32>(0.0, select(-1.0, 1.0, local.y >= 0.0), 0.0);
    }
    let distance_z = half_extents.z - abs(local.z);
    if (distance_z < best_distance) {
        best_distance = distance_z;
        normal = vec3<f32>(0.0, 0.0, select(-1.0, 1.0, local.z >= 0.0));
    }
    return ColliderHit(normal, radius + max(best_distance, 0.0));
}

fn collider_hit(particle: Particle, collider: Collider) -> ColliderHit {
    if (collider.kind == 0u) {
        let signed_distance = dot(collider.primary.xyz, particle.position) + collider.shape.x;
        let penetration = particle.radius - signed_distance;
        if (penetration <= 0.0) {
            return missed();
        }
        return ColliderHit(collider.primary.xyz, penetration);
    }

    if (collider.kind == 1u) {
        let delta = particle.position - collider.primary.xyz;
        let combined_radius = particle.radius + collider.shape.x;
        let distance_squared = dot(delta, delta);
        if (distance_squared >= combined_radius * combined_radius) {
            return missed();
        }
        var normal = vec3<f32>(0.0, 1.0, 0.0);
        var distance = 0.0;
        if (distance_squared > 1.0e-20) {
            distance = sqrt(distance_squared);
            normal = delta / distance;
        }
        return ColliderHit(normal, combined_radius - distance);
    }

    if (collider.kind == 3u) {
        let local = quat_rotate_inverse(
            collider.frame,
            particle.position - collider.primary.xyz,
        );
        let local_hit = local_box_hit(local, collider.shape.xyz, particle.radius);
        if (local_hit.penetration <= 0.0) {
            return missed();
        }
        return ColliderHit(
            quat_rotate(collider.frame, local_hit.normal),
            local_hit.penetration,
        );
    }

    // Axis-aligned box (kind == 2): test the closest point on the box first.
    let local = particle.position - collider.primary.xyz;
    return local_box_hit(local, collider.shape.xyz, particle.radius);
}

// Normal contact force on the first particle. Friction reuses the boundary velocities from
// before normal integration, matching the normal impulse stored by the CPU solver.
fn pair_normal(i: u32, j: u32, use_previous_velocity: bool) -> PairNormal {
    let first = particles[i];
    let second = particles[j];
    let offset = second.position - first.position;
    let combined_radius = first.radius + second.radius;
    let distance_squared = dot(offset, offset);
    if (distance_squared <= 1.0e-20 || distance_squared >= combined_radius * combined_radius) {
        return PairNormal(vec3<f32>(0.0), 0.0, false);
    }

    let distance = sqrt(distance_squared);
    let normal = offset / distance;
    let penetration = combined_radius - distance;
    let second_is_asleep = is_asleep(j);
    var first_velocity = first.velocity;
    var second_velocity = second.velocity;
    if (use_previous_velocity) {
        first_velocity = force_records[i].previous_velocity.xyz;
        second_velocity = force_records[j].previous_velocity.xyz;
    }
    second_velocity = select(second_velocity, vec3<f32>(0.0), second_is_asleep);
    let relative_velocity = second_velocity - first_velocity;
    let normal_speed = dot(relative_velocity, normal);
    var reduced_mass = first.mass * second.mass / (first.mass + second.mass);
    if (second_is_asleep) {
        reduced_mass = first.mass;
    }
    let stiffness = params.material.x;
    let damping = 2.0 * params.material.z * sqrt(stiffness * reduced_mass);
    let normal_force = max(0.0, stiffness * penetration - damping * normal_speed);
    return PairNormal(normal, normal_force, true);
}

fn static_normal_force(
    mass: f32,
    velocity: vec3<f32>,
    hit: ColliderHit,
) -> f32 {
    let normal_speed = dot(velocity, hit.normal);
    let stiffness = params.material.x;
    let damping = 2.0 * params.material.z * sqrt(stiffness * mass);
    return max(0.0, stiffness * hit.penetration - damping * normal_speed);
}

@compute @workgroup_size(64)
fn clear_grid(@builtin(global_invocation_id) invocation: vec3<u32>) {
    if (invocation.x >= params.counts.y) {
        return;
    }
    atomicStore(&state[invocation.x], 4294967295u);
}

@compute @workgroup_size(64)
fn build_grid(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let index = invocation.x;
    if (index >= params.counts.x) {
        return;
    }
    let cell = cell_coords(particles[index].position);
    let slot = cell_hash(cell);
    let previous = bitcast<i32>(atomicExchange(&state[slot], index));
    grid_entries[index] = GridEntry(previous, cell.x, cell.y, cell.z);
}

@compute @workgroup_size(64)
fn wake_sleepers(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let index = invocation.x;
    if (index >= params.counts.x || !is_asleep(index)) {
        return;
    }

    var wakes = length(particles[index].velocity) > 1.0e-6;
    let origin = entry_cell(grid_entries[index]);
    let wake_speed = params.sleep.z;
    for (var dz: i32 = -1; dz <= 1; dz = dz + 1) {
        for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
            for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
                let probe_cell = origin + vec3<i32>(dx, dy, dz);
                let slot = cell_hash(probe_cell);
                var candidate = bitcast<i32>(atomicLoad(&state[slot]));
                loop {
                    if (candidate < 0) {
                        break;
                    }
                    let other = u32(candidate);
                    if (
                        !wakes
                        && other != index
                        && all(entry_cell(grid_entries[other]) == probe_cell)
                        && !is_asleep(other)
                        && length(particles[other].velocity) > wake_speed
                    ) {
                        wakes = true;
                    }
                    candidate = grid_entries[other].next;
                }
            }
        }
    }

    if (wakes) {
        atomicStore(&state[params.counts.y + index], 0u);
        atomicStore(&state[quiet_timer_slot(index)], bitcast<u32>(0.0));
    }
}

@compute @workgroup_size(64)
fn compute_forces(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let index = invocation.x;
    if (index >= params.counts.x) {
        return;
    }
    if (is_asleep(index)) {
        force_records[index] = ForceRecord(
            vec4<f32>(0.0),
            vec4<f32>(0.0),
        );
        return;
    }

    let particle = particles[index];
    var force = params.gravity_dt.xyz * particle.mass;
    var contact_count = 0u;
    let origin = entry_cell(grid_entries[index]);

    for (var dz: i32 = -1; dz <= 1; dz = dz + 1) {
        for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
            for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
                let probe_cell = origin + vec3<i32>(dx, dy, dz);
                let slot = cell_hash(probe_cell);
                var candidate = bitcast<i32>(atomicLoad(&state[slot]));
                loop {
                    if (candidate < 0) {
                        break;
                    }
                    let other = u32(candidate);
                    if (other != index && all(entry_cell(grid_entries[other]) == probe_cell)) {
                        let pair = pair_normal(index, other, false);
                        if (pair.contact) {
                            // The normal points toward the neighbour, so the reaction on
                            // this particle is in the opposite direction.
                            force = force - pair.normal * pair.force;
                            contact_count = contact_count + 1u;
                        }
                    }
                    candidate = grid_entries[other].next;
                }
            }
        }
    }

    let collider_count = params.counts.z;
    for (var collider_index: u32 = 0u; collider_index < collider_count; collider_index = collider_index + 1u) {
        let hit = collider_hit(particle, params.colliders[collider_index]);
        if (hit.penetration > 0.0) {
            force = force + hit.normal * static_normal_force(
                particle.mass,
                particle.velocity,
                hit,
            );
            contact_count = contact_count + 1u;
        }
    }

    let contacted = select(0.0, 1.0, contact_count > 0u);
    force_records[index] = ForceRecord(
        vec4<f32>(force, contacted),
        vec4<f32>(particle.velocity, 0.0),
    );
}

@compute @workgroup_size(64)
fn integrate_velocities(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let index = invocation.x;
    if (index >= params.counts.x || is_asleep(index)) {
        return;
    }
    let particle = particles[index];
    let acceleration = force_records[index].force.xyz / particle.mass;
    let retention = exp(-params.material.w * simulation_dt());
    let velocity = (particle.velocity + acceleration * simulation_dt()) * retention;
    particles[index].velocity = velocity;
}

// One Jacobi friction relaxation pass. All reads come from the current particle
// velocities, and the velocity delta is staged in `forces` for `apply_friction`.
@compute @workgroup_size(64)
fn friction_pass(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let index = invocation.x;
    if (index >= params.counts.x || is_asleep(index)) {
        return;
    }

    let particle = particles[index];
    let dt = simulation_dt();
    let mu = params.material.y;
    var delta_velocity = vec3<f32>(0.0);
    let origin = entry_cell(grid_entries[index]);

    for (var dz: i32 = -1; dz <= 1; dz = dz + 1) {
        for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
            for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
                let probe_cell = origin + vec3<i32>(dx, dy, dz);
                let slot = cell_hash(probe_cell);
                var candidate = bitcast<i32>(atomicLoad(&state[slot]));
                loop {
                    if (candidate < 0) {
                        break;
                    }
                    let other = u32(candidate);
                    if (other != index && all(entry_cell(grid_entries[other]) == probe_cell)) {
                        let pair = pair_normal(index, other, true);
                        if (pair.contact && pair.force > 0.0) {
                            let other_particle = particles[other];
                            let other_is_asleep = is_asleep(other);
                            let relative_velocity = select(
                                other_particle.velocity - particle.velocity,
                                vec3<f32>(0.0) - particle.velocity,
                                other_is_asleep,
                            );
                            let normal_speed = dot(relative_velocity, pair.normal);
                            let tangential = relative_velocity - pair.normal * normal_speed;
                            let tangential_speed = length(tangential);
                            if (tangential_speed > 1.0e-6) {
                                var inverse_effective_mass = 1.0 / particle.mass;
                                if (!other_is_asleep) {
                                    inverse_effective_mass = inverse_effective_mass + 1.0 / other_particle.mass;
                                }
                                let impulse = min(
                                    mu * pair.force * dt,
                                    tangential_speed / inverse_effective_mass,
                                );
                                // The friction impulse on this particle points along the
                                // neighbour's relative tangential motion.
                                delta_velocity = delta_velocity
                                    + tangential * (impulse / (tangential_speed * particle.mass));
                            }
                        }
                    }
                    candidate = grid_entries[other].next;
                }
            }
        }
    }

    let collider_count = params.counts.z;
    for (var collider_index: u32 = 0u; collider_index < collider_count; collider_index = collider_index + 1u) {
        let hit = collider_hit(particle, params.colliders[collider_index]);
        if (hit.penetration > 0.0) {
            let normal_force = static_normal_force(
                particle.mass,
                force_records[index].previous_velocity.xyz,
                hit,
            );
            let normal_speed = dot(particle.velocity, hit.normal);
            let tangential = particle.velocity - hit.normal * normal_speed;
            let tangential_speed = length(tangential);
            if (tangential_speed > 1.0e-6 && normal_force > 0.0) {
                let impulse = min(
                    mu * normal_force * dt,
                    tangential_speed * particle.mass,
                );
                delta_velocity = delta_velocity
                    - tangential * (impulse / (tangential_speed * particle.mass));
            }
        }
    }

    let contact_flag = force_records[index].force.w;
    force_records[index].force = vec4<f32>(delta_velocity * params.sleep.w, contact_flag);
}

@compute @workgroup_size(64)
fn apply_friction(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let index = invocation.x;
    if (index >= params.counts.x || is_asleep(index)) {
        return;
    }
    particles[index].velocity = particles[index].velocity + force_records[index].force.xyz;
}

@compute @workgroup_size(64)
fn integrate_positions(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let index = invocation.x;
    if (index >= params.counts.x || is_asleep(index)) {
        return;
    }

    let particle = particles[index];
    let dt = simulation_dt();
    particles[index].position = particle.position + particle.velocity * dt;

    let speed = length(particle.velocity);
    if (force_records[index].force.w > 0.5 && speed < params.sleep.x) {
        let timer_slot = quiet_timer_slot(index);
        let quiet_time = bitcast<f32>(atomicLoad(&state[timer_slot])) + dt;
        if (quiet_time >= params.sleep.y) {
            atomicStore(&state[params.counts.y + index], 1u);
            atomicStore(&state[timer_slot], bitcast<u32>(0.0));
            particles[index].velocity = vec3<f32>(0.0);
        } else {
            atomicStore(&state[timer_slot], bitcast<u32>(quiet_time));
        }
    } else {
        atomicStore(&state[quiet_timer_slot(index)], bitcast<u32>(0.0));
    }
}
