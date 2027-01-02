// SIMP Particles GPU DEM path. The force model mirrors src/solver.rs:
// linear normal spring + restitution/damping dashpot, static/dynamic Coulomb friction,
// cohesion and rolling resistance. Contact geometry is the conservative spherical proxy;
// the rendered clump always stays inside it.

struct Particle {
    position: vec3<f32>,
    radius: f32,
    velocity: vec3<f32>,
    mass: f32,
    // Unit quaternion `[x, y, z, w]`, clump-local axes to world space.
    orientation: vec4<f32>,
    // World-space angular velocity in radians/s.
    angular_velocity: vec3<f32>,
    clump_seed: u32,
}

struct ForceRecord {
    // xyz = accumulated normal force, or a staged friction velocity delta.
    // w = number of contacts; also supplies the Jacobi stopping-budget divisor.
    force: vec4<f32>,
    // Velocity before normal integration, used to evaluate the Coulomb bound in friction.
    previous_velocity: vec4<f32>,
    // Staged angular-velocity delta accumulated by the friction pass.
    angular: vec4<f32>,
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

struct Body {
    collider: Collider,
    // xyz = centre of mass, w = inverse mass (zero for static or kinematic bodies).
    center_of_mass: vec4<f32>,
    linear_velocity: vec4<f32>,
    angular_velocity: vec4<f32>,
    // Column-major world-space inverse inertia tensor around the centre of mass.
    inverse_inertia_x: vec4<f32>,
    inverse_inertia_y: vec4<f32>,
    inverse_inertia_z: vec4<f32>,
}

struct Bond {
    owner: u32,
    other: u32,
    // Reserved for bond kinds; zero for the elastic soil bond.
    flags: u32,
    reserved: u32,
    // Rest offset from the owner to the other particle in the owner's local frame.
    rest_local: vec3<f32>,
    rest_length: f32,
    // Rest orientation of the other particle relative to the owner.
    rest_relative: vec4<f32>,
}

struct Params {
    // xyz = gravity, w = dt.
    gravity_dt: vec4<f32>,
    // x = cell size, y = inverse cell size.
    grid: vec4<f32>,
    // x = particle count, y = table size, z = static collider count, w = body count.
    counts: vec4<u32>,
    // x = stiffness, y = static friction, z = dynamic friction, w = damping ratio.
    material: vec4<f32>,
    // x = sleep speed, y = sleep time, z = wake speed, w = friction relaxation.
    sleep: vec4<f32>,
    // x = cohesion (Pa), y = rolling resistance, z = linear drag, w = unused.
    material_extra: vec4<f32>,
    // GPU path supports up to eight static plane/sphere/AABB/OBB colliders inline.
    colliders: array<Collider, 8>,
    // Up to eight moving or dynamic plane/sphere/AABB/OBB contact bodies inline.
    bodies: array<Body, 8>,
    // x = bond Young's modulus, y = tensile strength, z = compressive, w = shear (Pa).
    bond_material: vec4<f32>,
    // x = bond count; the other words are reserved.
    bonds: vec4<u32>,
}

@group(0) @binding(0) var<storage, read_write> particles: array<Particle>;
@group(0) @binding(1) var<storage, read_write> force_records: array<ForceRecord>;
@group(0) @binding(2) var<storage, read_write> grid_entries: array<GridEntry>;
// One atomic state buffer keeps the backend within four storage buffers per shader stage.
// [0, table_size) are hash heads (i32 bit patterns), then asleep flags, then quiet timers
// (f32 bit patterns). The final word is a one-frame "a particle woke" signal for the bond
// wake cascade.
@group(0) @binding(3) var<storage, read_write> state: array<atomic<u32>>;
@group(0) @binding(4) var<uniform> params: Params;
@group(0) @binding(5) var<storage, read> bonds: array<Bond>;

struct ColliderHit {
    normal: vec3<f32>,
    penetration: f32,
}

struct PairNormal {
    // Unit vector from the first particle to the second.
    normal: vec3<f32>,
    force: f32,
    penetration: f32,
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

// Per-body atomic words appended to the shared state buffer:
// [normal linear xyz, normal angular xyz, friction linear xyz, friction angular xyz,
// contact count, 3 unused]. Impulses use a fixed-point scale so integer atomic adds commute.
const BODY_STATE_WORDS: u32 = 16u;
const BODY_NORMAL_LINEAR: u32 = 0u;
const BODY_FRICTION_LINEAR: u32 = 6u;
const BODY_CONTACT_COUNT: u32 = 12u;
const BODY_IMPULSE_SCALE: f32 = 16384.0;
const MAX_GPU_BODIES: u32 = 8u;
const MAX_BONDS_PER_PARTICLE: u32 = 16u;
const INVALID_BOND: u32 = 4294967295u;
const BOND_RADIUS_FACTOR: f32 = 0.55;
const BOND_POISSON_RATIO: f32 = 0.25;

fn body_state_base(index: u32) -> u32 {
    return params.counts.y + params.counts.x * 2u + index * BODY_STATE_WORDS;
}

// Bond flags and adjacency live after the fixed-size body impulse region:
// [bond count: alive flags][particle count * MAX_BONDS_PER_PARTICLE: bond indices].
// Bit 0 of a flag means intact, bit 1 means "failed this step, retire after integration".
fn bond_active_base() -> u32 {
    return params.counts.y + params.counts.x * 2u + MAX_GPU_BODIES * BODY_STATE_WORDS;
}

fn bond_link_base() -> u32 {
    return bond_active_base() + params.bonds.x;
}

fn bond_link_slot(particle: u32, slot: u32) -> u32 {
    return bond_link_base() + particle * MAX_BONDS_PER_PARTICLE + slot;
}

// Contact indices are collected once by compute_forces and reused by every friction pass.
// Overflow falls back to the full spatial query, so dense impacts never lose contacts.
const CONTACT_CACHE_CAPACITY: u32 = 32u;
fn contact_cache_base(index: u32) -> u32 {
    return bond_link_base() + params.counts.x * MAX_BONDS_PER_PARTICLE
        + index * (CONTACT_CACHE_CAPACITY + 1u);
}

fn wake_signal_slot() -> u32 {
    return contact_cache_base(params.counts.x);
}

fn has_active_bond(particle: u32) -> bool {
    if (params.bonds.x == 0u) {
        return false;
    }
    for (var slot: u32 = 0u; slot < MAX_BONDS_PER_PARTICLE; slot = slot + 1u) {
        let link = atomicLoad(&state[bond_link_slot(particle, slot)]);
        if (link != INVALID_BOND && (atomicLoad(&state[bond_active_base() + link]) & 1u) != 0u) {
            return true;
        }
    }
    return false;
}

fn fixed_impulse(slot: u32) -> f32 {
    return f32(bitcast<i32>(atomicLoad(&state[slot]))) / BODY_IMPULSE_SCALE;
}

fn add_fixed_impulse(slot: u32, value: f32) {
    let scaled = round(value * BODY_IMPULSE_SCALE);
    atomicAdd(&state[slot], bitcast<u32>(i32(scaled)));
}

fn add_body_impulse(
    body_index: u32,
    normal_pass: bool,
    linear: vec3<f32>,
    angular: vec3<f32>,
) {
    var base = body_state_base(body_index);
    base = base + select(BODY_FRICTION_LINEAR, BODY_NORMAL_LINEAR, normal_pass);
    add_fixed_impulse(base + 0u, linear.x);
    add_fixed_impulse(base + 1u, linear.y);
    add_fixed_impulse(base + 2u, linear.z);
    add_fixed_impulse(base + 3u, angular.x);
    add_fixed_impulse(base + 4u, angular.y);
    add_fixed_impulse(base + 5u, angular.z);
}

fn body_inverse_inertia_mul(body: Body, vector: vec3<f32>) -> vec3<f32> {
    return body.inverse_inertia_x.xyz * vector.x
        + body.inverse_inertia_y.xyz * vector.y
        + body.inverse_inertia_z.xyz * vector.z;
}

fn body_inverse_effective_mass(body: Body, lever: vec3<f32>, direction: vec3<f32>) -> f32 {
    let angular_axis = cross(lever, direction);
    return body.center_of_mass.w
        + dot(angular_axis, body_inverse_inertia_mul(body, angular_axis));
}

fn body_point_velocity(body: Body, point: vec3<f32>) -> vec3<f32> {
    return body.linear_velocity.xyz
        + cross(body.angular_velocity.xyz, point - body.center_of_mass.xyz);
}

// Velocity of the body's contact material after the normal reactions of this step have been
// accumulated. Friction reactions are intentionally not included: they are accumulated in
// their own slots and must not change a parallel pass while it is still running.
fn body_post_normal_point_velocity(index: u32, body: Body, point: vec3<f32>) -> vec3<f32> {
    let base = body_state_base(index);
    let linear_impulse = vec3<f32>(
        fixed_impulse(base + 0u),
        fixed_impulse(base + 1u),
        fixed_impulse(base + 2u),
    );
    let angular_impulse = vec3<f32>(
        fixed_impulse(base + 3u),
        fixed_impulse(base + 4u),
        fixed_impulse(base + 5u),
    );
    let linear = body.linear_velocity.xyz + linear_impulse * body.center_of_mass.w;
    let angular = body.angular_velocity.xyz
        + body_inverse_inertia_mul(body, angular_impulse);
    return linear + cross(angular, point - body.center_of_mass.xyz);
}

fn contact_point(particle: Particle, hit: ColliderHit) -> vec3<f32> {
    return particle.position - hit.normal * (particle.radius - hit.penetration);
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

fn quat_mul(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(
        a.xyz * b.w + b.xyz * a.w + cross(a.xyz, b.xyz),
        a.w * b.w - dot(a.xyz, b.xyz),
    );
}

fn quat_conj(quaternion: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(-quaternion.xyz, quaternion.w);
}

// Shortest-arc rotation vector of a unit quaternion, radians. Matches quat_log in math.rs.
fn quat_log(quaternion: vec4<f32>) -> vec3<f32> {
    var vector = quaternion.xyz;
    var scalar = quaternion.w;
    if (scalar < 0.0) {
        vector = -vector;
        scalar = -scalar;
    }
    let vector_length = length(vector);
    if (vector_length < 1.0e-7) {
        return 2.0 * vector;
    }
    return vector * (2.0 * atan2(vector_length, scalar) / vector_length);
}

fn particle_inverse_inertia(particle: Particle) -> f32 {
    return 1.0 / (0.4 * particle.mass * particle.radius * particle.radius);
}

fn particle_contact_velocity(particle: Particle, lever: vec3<f32>) -> vec3<f32> {
    return particle.velocity + cross(particle.angular_velocity, lever);
}

fn rotational_inverse_mass(particle: Particle, lever: vec3<f32>, direction: vec3<f32>) -> f32 {
    let axis = cross(lever, direction);
    return dot(axis, axis) * particle_inverse_inertia(particle);
}

fn integrate_orientation(quaternion: vec4<f32>, angular_velocity: vec3<f32>, dt: f32) -> vec4<f32> {
    let spin = vec4<f32>(
        angular_velocity.x * quaternion.w + angular_velocity.y * quaternion.z
            - angular_velocity.z * quaternion.y,
        angular_velocity.y * quaternion.w + angular_velocity.z * quaternion.x
            - angular_velocity.x * quaternion.z,
        angular_velocity.z * quaternion.w + angular_velocity.x * quaternion.y
            - angular_velocity.y * quaternion.x,
        -(angular_velocity.x * quaternion.x + angular_velocity.y * quaternion.y
            + angular_velocity.z * quaternion.z),
    );
    let updated = quaternion + spin * (0.5 * dt);
    return normalize(updated);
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
        return PairNormal(vec3<f32>(0.0), 0.0, 0.0, false);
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
    let damping = 2.0 * params.material.w * sqrt(stiffness * reduced_mass);
    let cohesion = params.material_extra.x
        * 3.14159265
        * min(first.radius, second.radius)
        * min(first.radius, second.radius);
    let normal_force = implicit_normal_force(penetration,normal_speed,reduced_mass,params.material.x) - cohesion;
    return PairNormal(normal, normal_force, penetration, true);
}

fn implicit_normal_force(penetration:f32,speed:f32,mass:f32,k:f32) -> f32 {
    let c=2.0*params.material.w*sqrt(k*mass);
    let dt=simulation_dt();
    return max(0.0,(k*penetration-(c+k*dt)*speed)/(1.0+(c*dt+k*dt*dt)/mass));
}

fn static_normal_force(
    mass: f32,
    velocity: vec3<f32>,
    hit: ColliderHit,
) -> f32 {
    let normal_speed = dot(velocity, hit.normal);
    let stiffness = params.material.x;
    let damping = 2.0 * params.material.w * sqrt(stiffness * mass);
    return implicit_normal_force(hit.penetration,normal_speed,mass,params.material.x*2.0);
}

@compute @workgroup_size(64)
fn clear_grid(@builtin(global_invocation_id) invocation: vec3<u32>) {
    if (invocation.x == 0u) {
        atomicStore(&state[wake_signal_slot()], 0u);
    }
    if (invocation.x >= params.counts.y) {
        return;
    }
    atomicStore(&state[invocation.x], 4294967295u);
}

@compute @workgroup_size(64)
fn clear_body_state(@builtin(global_invocation_id) invocation: vec3<u32>) {
    if (invocation.x >= params.counts.w * BODY_STATE_WORDS) {
        return;
    }
    atomicStore(&state[body_state_base(0u) + invocation.x], 0u);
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

    var wakes = length(particles[index].velocity) > 1.0e-6
        || length(particles[index].angular_velocity) > 1.0e-6;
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
                        && (
                            length(particles[other].velocity) > wake_speed
                            || length(particles[other].angular_velocity)
                                * particles[other].radius > wake_speed
                        )
                    ) {
                        wakes = true;
                    }
                    candidate = grid_entries[other].next;
                }
            }
        }
    }

    if (!wakes) {
        let particle = particles[index];
        for (
            var body_index: u32 = 0u;
            body_index < params.counts.w;
            body_index = body_index + 1u
        ) {
            let body = params.bodies[body_index];
            let hit = collider_hit(particle, body.collider);
            if (hit.penetration > 0.0) {
                let surface_velocity = body_point_velocity(body, contact_point(particle, hit));
                if (dot(surface_velocity, surface_velocity) > 1.0e-8) {
                    wakes = true;
                }
            }
        }
    }

    if (wakes) {
        atomicStore(&state[params.counts.y + index], 0u);
        atomicStore(&state[quiet_timer_slot(index)], bitcast<u32>(0.0));
        atomicStore(&state[wake_signal_slot()], 1u);
    }
}

// A bonded clump is one mechanical body. `wake_sleepers` only examines grid neighbours and
// moving bodies, so waking one grain may leave a remote end of the same bond network asleep.
// This single workgroup walks every intact enabled bond in parallel until no more sleepers can
// be reached from an awake endpoint. It has no fixed iteration cap: a chain of any length is
// woken completely before `compute_forces` and `bond_forces` run. Fully sleeping bonded soil
// leaves the wake signal clear and exits after one atomic load.
var<workgroup> cluster_changed: atomic<u32>;

@compute @workgroup_size(64)
fn wake_bonded_clusters(@builtin(local_invocation_id) local: vec3<u32>) {
    if (params.bonds.x == 0u
        || params.bond_material.x <= 0.0
        || params.bond_material.y <= 0.0
        || atomicLoad(&state[wake_signal_slot()]) == 0u) {
        return;
    }
    let active_base = bond_active_base();
    var changed = true;
    while (changed) {
        if (local.x == 0u) {
            atomicStore(&cluster_changed, 0u);
        }
        workgroupBarrier();
        for (var bond_index = local.x; bond_index < params.bonds.x; bond_index = bond_index + 64u) {
            if ((atomicLoad(&state[active_base + bond_index]) & 1u) == 0u) {
                continue;
            }
            let bond = bonds[bond_index];
            let owner_asleep = is_asleep(bond.owner);
            let other_asleep = is_asleep(bond.other);
            if (owner_asleep == other_asleep) {
                continue;
            }
            let sleeper = select(bond.owner, bond.other, other_asleep);
            atomicStore(&state[params.counts.y + sleeper], 0u);
            atomicStore(&state[quiet_timer_slot(sleeper)], bitcast<u32>(0.0));
            atomicStore(&cluster_changed, 1u);
        }
        workgroupBarrier();
        changed = atomicLoad(&cluster_changed) != 0u;
        workgroupBarrier();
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
            vec4<f32>(0.0),
        );
        return;
    }

    let particle = particles[index];
    var force = params.gravity_dt.xyz * particle.mass;
    var contact_count = 0u;
    let origin = entry_cell(grid_entries[index]);
    let cache_base = contact_cache_base(index);
    var pair_count = 0u;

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
                            if (pair_count < CONTACT_CACHE_CAPACITY) {
                                atomicStore(&state[cache_base + 1u + pair_count], other);
                            }
                            pair_count += 1u;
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

    atomicStore(&state[cache_base], pair_count);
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

    let body_count = params.counts.w;
    for (
        var body_index: u32 = 0u;
        body_index < body_count;
        body_index = body_index + 1u
    ) {
        let body = params.bodies[body_index];
        let hit = collider_hit(particle, body.collider);
        if (hit.penetration > 0.0) {
            let point = contact_point(particle, hit);
            let lever = point - body.center_of_mass.xyz;
            let surface_velocity = body_point_velocity(body, point);
            let normal_speed = dot(particle.velocity - surface_velocity, hit.normal);
            let inverse_effective_mass =
                1.0 / particle.mass + body_inverse_effective_mass(body, lever, hit.normal);
            let reduced_mass = 1.0 / inverse_effective_mass;
            let damping = 2.0 * params.material.w * sqrt(params.material.x * reduced_mass);
            let normal_force = implicit_normal_force(hit.penetration,normal_speed,reduced_mass,params.material.x);
            force = force + hit.normal * normal_force;
            let normal_impulse = normal_force * simulation_dt();
            if (normal_impulse > 0.0) {
                let linear_impulse = -hit.normal * normal_impulse;
                let angular_impulse = cross(lever, linear_impulse);
                add_body_impulse(body_index, true, linear_impulse, angular_impulse);
            }
            atomicAdd(&state[body_state_base(body_index) + BODY_CONTACT_COUNT], 1u);
            contact_count = contact_count + 1u;
        }
    }

    let contacted = f32(contact_count);
    force_records[index] = ForceRecord(
        vec4<f32>(force, contacted),
        vec4<f32>(particle.velocity, 0.0),
        vec4<f32>(0.0),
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
    let retention = exp(-params.material_extra.z * simulation_dt());
    let velocity = (particle.velocity + acceleration * simulation_dt()) * retention;
    particles[index].velocity = velocity;
    let angular_acceleration =
        force_records[index].angular.xyz * particle_inverse_inertia(particle);
    particles[index].angular_velocity =
        (particle.angular_velocity + angular_acceleration * simulation_dt()) * retention;
}

// One Jacobi friction relaxation pass. All reads come from the current linear and angular
// velocities; both velocity deltas are staged for `apply_friction`. Static friction stops a
// sticking contact up to `mu_s * J_n`; a slipping contact is limited by `mu_d * J_n`.
struct FrictionDelta { linear: vec3<f32>, angular: vec3<f32>, }
fn pair_friction(index: u32, other: u32) -> FrictionDelta {
    let particle = particles[index];
    let dt = simulation_dt();
    let static_mu = params.material.y;
    let dynamic_mu = params.material.z;
    let rolling_coefficient = params.material_extra.y;
    let inverse_inertia = particle_inverse_inertia(particle);
    // Symmetric Jacobi relaxation: competing contacts share the stopping budget.
    // The dynamic Coulomb force bound is unchanged; only the no-overshoot cap is distributed.
    let stopping_share = 1.0 / max(1.0,max(force_records[index].force.w,force_records[other].force.w));
    var delta_velocity = vec3<f32>(0.0);
    var delta_angular = vec3<f32>(0.0);
    let pair = pair_normal(index, other, true);
    let radius = min(particle.radius,particles[other].radius);
    // Adhesion contributes tensile traction, but does not erase the compressive friction load.
    let contact_load = max(0.0,pair.force + params.material_extra.x*3.14159265*radius*radius);
    if (pair.contact && contact_load > 0.0) {
        let other_particle = particles[other];
        let other_is_asleep = is_asleep(other);
        let penetration = pair.penetration;
        let first_lever = pair.normal * (particle.radius - 0.5 * penetration);
        let second_lever =
            -pair.normal * (other_particle.radius - 0.5 * penetration);
        let other_linear = select(
            other_particle.velocity,
            vec3<f32>(0.0),
            other_is_asleep,
        );
        let other_angular = select(
            other_particle.angular_velocity,
            vec3<f32>(0.0),
            other_is_asleep,
        );
        let first_contact = particle.velocity
            + cross(particle.angular_velocity, first_lever);
        let second_contact = other_linear
            + cross(other_angular, second_lever);
        let relative_velocity = second_contact - first_contact;
        let normal_speed = dot(relative_velocity, pair.normal);
        let tangential = relative_velocity - pair.normal * normal_speed;
        let tangential_speed = length(tangential);
        if (tangential_speed > 1.0e-6) {
            let tangent = tangential / tangential_speed;
            var inverse_effective_mass = 1.0 / particle.mass
                + rotational_inverse_mass(particle, first_lever, tangent);
            if (!other_is_asleep) {
                inverse_effective_mass = inverse_effective_mass
                    + 1.0 / other_particle.mass
                    + rotational_inverse_mass(
                        other_particle,
                        second_lever,
                        tangent,
                    );
            }
            let normal_impulse = contact_load * dt * params.sleep.w;
            let static_limit = static_mu * normal_impulse;
            let dynamic_limit = dynamic_mu * normal_impulse;
            let stopping_impulse = tangential_speed / inverse_effective_mass * stopping_share;
            let magnitude = select(
                dynamic_limit,
                stopping_impulse,
                stopping_impulse <= static_limit,
            );
            let impulse = tangent * magnitude;
            delta_velocity = delta_velocity + impulse / particle.mass;
            delta_angular = delta_angular
                + cross(first_lever, impulse) * inverse_inertia;
        }

        // Rolling resistance opposes relative spin in the contact plane.
        let relative_spin = other_angular - particle.angular_velocity;
        let rolling = relative_spin;
        let rolling_speed = length(rolling);
        if (rolling_coefficient > 0.0 && rolling_speed > 1.0e-7) {
            var inverse_inertia_sum = inverse_inertia;
            if (!other_is_asleep) {
                inverse_inertia_sum =
                    inverse_inertia_sum + particle_inverse_inertia(other_particle);
            }
            let effective_radius = particle.radius * other_particle.radius
                / (particle.radius + other_particle.radius);
            let limit = rolling_coefficient * effective_radius
                * contact_load * dt * params.sleep.w;
            let magnitude = min(
                rolling_speed / inverse_inertia_sum * stopping_share,
                limit,
            );
            let angular_impulse = rolling * (magnitude / rolling_speed);
            delta_angular = delta_angular
                + angular_impulse * inverse_inertia;
        }
    }
    return FrictionDelta(delta_velocity,delta_angular);
}

@compute @workgroup_size(64)
fn friction_pass(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let index = invocation.x;
    if (index >= params.counts.x || is_asleep(index)) {
        return;
    }

    let particle = particles[index];
    let dt = simulation_dt();
    let static_mu = params.material.y;
    let dynamic_mu = params.material.z;
    let rolling_coefficient = params.material_extra.y;
    let inverse_inertia = particle_inverse_inertia(particle);
    let stopping_share = 1.0 / max(1.0,force_records[index].force.w);
    var delta_velocity = vec3<f32>(0.0);
    var delta_angular = vec3<f32>(0.0);
    let cache_base = contact_cache_base(index);
    let pair_count = atomicLoad(&state[cache_base]);
    if (pair_count <= CONTACT_CACHE_CAPACITY) {
        for (var slot=0u; slot<pair_count; slot+=1u) {
            let other = atomicLoad(&state[cache_base+1u+slot]);
            let delta = pair_friction(index,other);
            delta_velocity += delta.linear;
            delta_angular += delta.angular;
        }
    } else {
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
                        let delta = pair_friction(index,other);
                        delta_velocity += delta.linear;
                        delta_angular += delta.angular;
                    }
                    candidate = grid_entries[other].next;
                }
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
            let lever = -hit.normal * (particle.radius - hit.penetration);
            let contact_velocity =
                particle.velocity + cross(particle.angular_velocity, lever);
            let normal_speed = dot(contact_velocity, hit.normal);
            let tangential = contact_velocity - hit.normal * normal_speed;
            let tangential_speed = length(tangential);
            if (tangential_speed > 1.0e-6 && normal_force > 0.0) {
                let tangent = tangential / tangential_speed;
                let inverse_effective_mass = 1.0 / particle.mass
                    + rotational_inverse_mass(particle, lever, tangent);
                let normal_impulse = normal_force * dt * params.sleep.w;
                let static_limit = static_mu * normal_impulse;
                let dynamic_limit = dynamic_mu * normal_impulse;
                let stopping_impulse = tangential_speed / inverse_effective_mass * stopping_share;
                let magnitude = select(
                    dynamic_limit,
                    stopping_impulse,
                    stopping_impulse <= static_limit,
                );
                let impulse = -tangent * magnitude;
                delta_velocity = delta_velocity + impulse / particle.mass;
                delta_angular = delta_angular
                    + cross(lever, impulse) * inverse_inertia;
            }
            if (rolling_coefficient > 0.0 && normal_force > 0.0) {
                let rolling = particle.angular_velocity;
                let rolling_speed = length(rolling);
                if (rolling_speed > 1.0e-7) {
                    let limit = rolling_coefficient * particle.radius
                        * normal_force * dt * params.sleep.w;
                    let magnitude = min(rolling_speed / inverse_inertia * stopping_share, limit);
                    let angular_impulse = -rolling * (magnitude / rolling_speed);
                    delta_angular = delta_angular
                        + angular_impulse * inverse_inertia;
                }
            }
        }
    }

    let body_count = params.counts.w;
    for (
        var body_index: u32 = 0u;
        body_index < body_count;
        body_index = body_index + 1u
    ) {
            let body = params.bodies[body_index];
            let hit = collider_hit(particle, body.collider);
            if (hit.penetration > 0.0) {
                let point = contact_point(particle, hit);
                let body_lever = point - body.center_of_mass.xyz;
                let particle_lever = point - particle.position;
                let previous_velocity = force_records[index].previous_velocity.xyz;
                let initial_surface_velocity = body_point_velocity(body, point);
                let previous_contact_velocity = previous_velocity
                    + cross(particle.angular_velocity, particle_lever);
                let normal_speed =
                    dot(previous_contact_velocity - initial_surface_velocity, hit.normal);
                let inverse_effective_mass =
                    1.0 / particle.mass
                        + rotational_inverse_mass(particle, particle_lever, hit.normal)
                        + body_inverse_effective_mass(body, body_lever, hit.normal);
                let reduced_mass = 1.0 / inverse_effective_mass;
                let damping = 2.0 * params.material.w * sqrt(params.material.x * reduced_mass);
                let normal_force = implicit_normal_force(hit.penetration,normal_speed,reduced_mass,params.material.x);
                if (normal_force > 0.0) {
                    let surface_velocity = body_post_normal_point_velocity(body_index, body, point);
                    let particle_contact_velocity = particle.velocity
                        + cross(particle.angular_velocity, particle_lever);
                    let relative_velocity = particle_contact_velocity - surface_velocity;
                    let normal_velocity = dot(relative_velocity, hit.normal);
                    let tangential = relative_velocity - hit.normal * normal_velocity;
                    let tangential_speed = length(tangential);
                    if (tangential_speed > 1.0e-6) {
                        let tangent = tangential / tangential_speed;
                        let tangential_inverse_effective_mass = 1.0 / particle.mass
                            + rotational_inverse_mass(particle, particle_lever, tangent)
                            + body_inverse_effective_mass(body, body_lever, tangent);
                        let normal_impulse = normal_force * dt * params.sleep.w;
                        let static_limit = static_mu * normal_impulse;
                        let dynamic_limit = dynamic_mu * normal_impulse;
                        let stopping_impulse =
                            tangential_speed / tangential_inverse_effective_mass * stopping_share;
                        let magnitude = select(
                            dynamic_limit,
                            stopping_impulse,
                            stopping_impulse <= static_limit,
                        );
                        let impulse = tangent * magnitude;
                        delta_velocity = delta_velocity - impulse / particle.mass;
                        delta_angular = delta_angular
                            - cross(particle_lever, impulse) * inverse_inertia;
                        add_body_impulse(
                            body_index,
                            false,
                            impulse,
                            cross(body_lever, impulse),
                        );
                    }
                }
            }
    }

    let contact_flag = force_records[index].force.w;
    force_records[index].force = vec4<f32>(delta_velocity * params.sleep.w, contact_flag);
    force_records[index].angular = vec4<f32>(delta_angular * params.sleep.w, 0.0);
}

@compute @workgroup_size(64)
fn apply_friction(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let index = invocation.x;
    if (index >= params.counts.x || is_asleep(index)) {
        return;
    }
    particles[index].velocity = particles[index].velocity + force_records[index].force.xyz;
    particles[index].angular_velocity =
        particles[index].angular_velocity + force_records[index].angular.xyz;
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
    particles[index].orientation = integrate_orientation(
        particle.orientation,
        particle.angular_velocity,
        dt,
    );

    let speed = length(particle.velocity);
    let spin_speed = length(particle.angular_velocity) * particle.radius;
    let timer_slot = quiet_timer_slot(index);
    if (has_active_bond(index)) {
        // A bonded grain can be supported through its bond network rather than a direct
        // contact. Accumulate the quiet timer only; bond_sleep freezes this grain once its
        // own timer and the timers of all bonded neighbours have reached the threshold.
        if (speed < params.sleep.x && spin_speed < params.sleep.z) {
            let quiet_time = min(
                bitcast<f32>(atomicLoad(&state[timer_slot])) + dt,
                params.sleep.y,
            );
            atomicStore(&state[timer_slot], bitcast<u32>(quiet_time));
        } else {
            atomicStore(&state[timer_slot], bitcast<u32>(0.0));
        }
        return;
    }
    if (force_records[index].force.w > 0.5
        && speed < params.sleep.x
        && spin_speed < params.sleep.z
    ) {
        let quiet_time = bitcast<f32>(atomicLoad(&state[timer_slot])) + dt;
        if (quiet_time >= params.sleep.y) {
            atomicStore(&state[params.counts.y + index], 1u);
            atomicStore(&state[timer_slot], bitcast<u32>(0.0));
            particles[index].velocity = vec3<f32>(0.0);
            particles[index].angular_velocity = vec3<f32>(0.0);
        } else {
            atomicStore(&state[timer_slot], bitcast<u32>(quiet_time));
        }
    } else {
        atomicStore(&state[quiet_timer_slot(index)], bitcast<u32>(0.0));
    }
}

// A bonded grain sleeps only after it and all of its bonded neighbours have been quiet
// for the full sleep time. This is evaluated from timers already updated by
// integrate_positions. A sleeping endpoint remains an immovable support for an awake bonded
// neighbour (bond_forces applies the matching reaction only to the awake grain), which is
// the same approximation the contact solver uses for sleeping particles. Keeping the
// awake-side bonds active avoids a sudden loss of cohesion during a wake-up cascade.
@compute @workgroup_size(64)
fn bond_sleep(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let index = invocation.x;
    if (index >= params.counts.x || is_asleep(index) || !has_active_bond(index)) {
        return;
    }
    let timer = bitcast<f32>(atomicLoad(&state[quiet_timer_slot(index)]));
    if (timer < params.sleep.y) {
        return;
    }
    let particle = particles[index];
    if (length(particle.velocity) >= params.sleep.x
        || length(particle.angular_velocity) * particle.radius >= params.sleep.z) {
        return;
    }
    for (var slot: u32 = 0u; slot < MAX_BONDS_PER_PARTICLE; slot = slot + 1u) {
        let link = atomicLoad(&state[bond_link_slot(index, slot)]);
        if (link == INVALID_BOND || (atomicLoad(&state[bond_active_base() + link]) & 1u) == 0u) {
            continue;
        }
        let bond = bonds[link];
        let other = select(bond.owner, bond.other, bond.owner == index);
        if (!is_asleep(other)) {
            let other_timer = bitcast<f32>(atomicLoad(&state[quiet_timer_slot(other)]));
            if (other_timer < params.sleep.y) {
                return;
            }
        }
    }
    atomicStore(&state[params.counts.y + index], 1u);
    particles[index].velocity = vec3<f32>(0.0);
    particles[index].angular_velocity = vec3<f32>(0.0);
}

@compute @workgroup_size(64)
fn retire_bonds(@builtin(global_invocation_id) invocation: vec3<u32>) {
    if (invocation.x >= params.bonds.x) {
        return;
    }
    let slot = bond_active_base() + invocation.x;
    if ((atomicLoad(&state[slot]) & 3u) == 3u) {
        atomicAnd(&state[slot], 4294967294u);
    }
}

// Adds equal-and-opposite elastic-beam loads for every intact bond incident to this grain.
// Each bond is evaluated from the shared owner/other rest data; both endpoints therefore see
// the same extension, relative orientation and failure decision. A failed bond stays active
// until retire_bonds runs so that both endpoints receive its final, balanced force.
@compute @workgroup_size(64)
fn bond_forces(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let index = invocation.x;
    if (index >= params.counts.x || is_asleep(index) || params.bonds.x == 0u) {
        return;
    }
    let bonds_enabled = params.bond_material.x > 0.0 && params.bond_material.y > 0.0;
    var total_force = vec3<f32>(0.0);
    var total_torque = vec3<f32>(0.0);
    for (var slot: u32 = 0u; slot < MAX_BONDS_PER_PARTICLE; slot = slot + 1u) {
        let link = atomicLoad(&state[bond_link_slot(index, slot)]);
        if (link == INVALID_BOND) {
            continue;
        }
        let flag_slot = bond_active_base() + link;
        if ((atomicLoad(&state[flag_slot]) & 1u) == 0u) {
            continue;
        }
        if (!bonds_enabled) {
            atomicOr(&state[flag_slot], 2u);
            continue;
        }
        let bond = bonds[link];
        let owner_index = bond.owner;
        let other_index = bond.other;
        let owner = particles[owner_index];
        let other = particles[other_index];
        let offset = other.position - owner.position;
        let distance_squared = dot(offset, offset);
        if (distance_squared <= 1.0e-20) {
            continue;
        }
        let distance = sqrt(distance_squared);
        let direction = offset / distance;

        let radius = BOND_RADIUS_FACTOR * min(owner.radius, other.radius);
        let area = 3.14159265 * radius * radius;
        let second_moment =
            0.25 * 3.14159265 * radius * radius * radius * radius;
        let polar_moment = 2.0 * second_moment;
        let rest = bond.rest_length;
        let elastic = params.bond_material.x;
        let axial_stiffness = elastic * area / rest;
        let bend_stiffness = elastic * second_moment / rest;
        let shear_modulus = elastic / (2.0 * (1.0 + BOND_POISSON_RATIO));
        let twist_stiffness = shear_modulus * polar_moment / rest;
        let reduced_mass = owner.mass * other.mass / (owner.mass + other.mass);
        let inertia_owner = 0.4 * owner.mass * owner.radius * owner.radius;
        let inertia_other = 0.4 * other.mass * other.radius * other.radius;
        let reduced_inertia = inertia_owner * inertia_other / (inertia_owner + inertia_other);
        let damping = params.material_extra.w;
        let axial_damping = 2.0 * damping * sqrt(axial_stiffness * reduced_mass);
        let bend_damping = 2.0 * damping * sqrt(bend_stiffness * reduced_inertia);
        let twist_damping = 2.0 * damping * sqrt(twist_stiffness * reduced_inertia);

        let stretch = distance - rest;
        let relative_velocity = other.velocity - owner.velocity;
        let axial_velocity = dot(relative_velocity, direction);
        let tension = axial_stiffness * stretch + axial_damping * axial_velocity;
        let force_on_other = -direction * tension;

        let q_owner = owner.orientation;
        let relative_orientation = quat_mul(quat_conj(q_owner), other.orientation);
        let orientation_error = quat_mul(relative_orientation, quat_conj(bond.rest_relative));
        let rotation_vector_local = quat_log(orientation_error);
        let axis_local = bond.rest_local / rest;
        let twist_angle = dot(rotation_vector_local, axis_local);
        let twist_local = axis_local * twist_angle;
        let bend_local = rotation_vector_local - twist_local;

        let relative_angular_velocity = other.angular_velocity - owner.angular_velocity;
        let relative_spin_local = quat_rotate_inverse(q_owner, relative_angular_velocity);
        let twist_rate = dot(relative_spin_local, axis_local);
        let twist_velocity_local = axis_local * twist_rate;
        let bend_velocity_local = relative_spin_local - twist_velocity_local;

        let bend_moment_local =
            bend_stiffness * bend_local + bend_damping * bend_velocity_local;
        let twist_moment_local =
            twist_stiffness * twist_local + twist_damping * twist_velocity_local;
        let torque_local = bend_moment_local + twist_moment_local;
        let torque_on_other = -quat_rotate(q_owner, torque_local);

        let axial_stress = tension / area;
        let bending_stress = length(bend_moment_local) * radius / second_moment;
        let shear_stress = length(twist_moment_local) * radius / polar_moment;
        if (axial_stress + bending_stress > params.bond_material.y
            || -axial_stress + bending_stress > params.bond_material.z
            || shear_stress > params.bond_material.w
        ) {
            atomicOr(&state[flag_slot], 2u);
        }

        if (index == other_index) {
            total_force = total_force + force_on_other;
            total_torque = total_torque + torque_on_other;
        } else {
            total_force = total_force - force_on_other;
            total_torque = total_torque - torque_on_other;
        }
    }
    force_records[index].force = vec4<f32>(
        force_records[index].force.xyz + total_force,
        force_records[index].force.w,
    );
    force_records[index].angular = vec4<f32>(
        force_records[index].angular.xyz + total_torque,
        0.0,
    );
}

// A single emitter invocation runs only once per packet. It follows the settled bed on GPU,
// excluding fast airborne grains, without synchronous readback or a moving collision floor.
@compute @workgroup_size(1)
fn emit_grains() {
    let first=params.bonds.y;
    let count=params.bonds.z;
    var bed=0.0;
    for (var i=0u;i<first;i+=1u) {
        let p=particles[i];
        if (dot(p.position.xz,p.position.xz)<1.0 && length(p.velocity)<0.15) {
            bed=max(bed,p.position.y+p.radius);
        }
    }
    for (var i=first;i<first+count;i+=1u) {
        particles[i].position.y+=bed;
        atomicStore(&state[params.counts.y+i],0u);
        atomicStore(&state[quiet_timer_slot(i)],bitcast<u32>(0.0));
    }
}
