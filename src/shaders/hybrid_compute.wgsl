// Renderer-owned GPU hybrid soil classification and impact-debris simulation.
//
// This module never writes the DEM particle buffer. Every rendered frame it rebuilds a
// spatial hash from the current physical positions, reclassifies each grain from its live
// neighbourhood as a dense clod member or a sparse billboard, fits one ellipsoidal clod per
// dense seed grain, compacts the clod/billboard lists into indirect draw counters and
// integrates the renderer-owned crumb pool. Nothing is read back to the CPU; the
// classification is valid on the very first frame and a landed clod becomes soil without
// a blended intermediate representation.
//
// Bind groups. The device requests the downlevel limits: at most four bind groups, at most
// five storage bindings per bind group layout / shader stage. Storage is therefore split
// across three groups, and every entry point below statically uses at most five buffers:
//   group 0: binding 0 = ParticleFrame, binding 1 = HybridParams
//   group 1: 0 particles (ro), 1 hash grid (rw atomics), 2 hybrid nodes (rw),
//            3 appearances (ro), 4 clod instances (rw)
//   group 2: 0 clod instance list (rw), 1 clod indirect counter (rw),
//            2 billboard list (rw), 3 billboard indirect counter (rw)
//   group 3: 0 previous velocities (ro), 1 crumb state (rw), 2 crumb pool (rw)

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

struct HybridParams {
    // x = claim radius (m, also the hash cell size), y = 1 / claim radius,
    // z = density radius (m), w = seed fraction in [0, 1].
    grid: vec4<f32>,
    // x = minimum dense neighbours, y = clod padding in grain radii,
    // z = mean speed below which a compacting clod near the floor becomes soil (m/s),
    // w = height above the floor within which that slow clod becomes soil (m).
    clods: vec4<f32>,
    // x = hash table size (power of two), y = hash mask, z = seed salt, w = reversible soil.
    hash: vec4<u32>,
    // x = crumb capacity, y = maximum crumb emissions per frame,
    // z = impact speed threshold (m/s), w = emission probability gain.
    crumbs: vec4<f32>,
    // x = gravity, y = drag, z = floor restitution, w = floor friction.
    crumb_dynamics: vec4<f32>,
    barriers: array<array<vec4<f32>, 3>, 8>,
}

struct HybridNode {
    cluster: u32,
    density: u32,
    flags: u32,
    seed: u32,
    material: u32,
    // Landing state bits: bit 0 = already became soil, bit 1 = this clod has moved fast
    // enough to count as airborne. It persists between frames by seed index.
    reserved: u32,
}

struct ClodInstance {
    // xyz world centre, w nominal grain radius.
    center: vec4<f32>,
    // xyz unit principal axis, w semi-axis length in metres.
    axis_x: vec4<f32>,
    axis_y: vec4<f32>,
    axis_z: vec4<f32>,
    // x appearance seed, y material index, z member count, w active flag.
    identity: vec4<u32>,
    anchor: vec4<f32>,
}

struct DrawIndirect {
    index_count: u32,
    instance_count: atomic<u32>,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
}

struct Crumb {
    // xyz world position, w radius in metres.
    position_and_size: vec4<f32>,
    // xyz velocity, w lifetime in seconds (zero lifetime = inactive slot).
    velocity_and_life: vec4<f32>,
    // Rotation quaternion (xyz imaginary, w real).
    orientation: vec4<f32>,
    // xyz angular velocity, w seed in [0, 1).
    angular_and_seed: vec4<f32>,
    // x age, y material index, z initial radius, w reserved.
    age_and_material: vec4<f32>,
}

struct CrumbState {
    emitted_this_frame: atomic<u32>,
    cursor: atomic<u32>,
}

@group(0) @binding(0) var<uniform> frame: ParticleFrame;
@group(0) @binding(1) var<uniform> params: HybridParams;

@group(1) @binding(0) var<storage, read> particles: array<Particle>;
@group(1) @binding(1) var<storage, read_write> hash_grid: array<atomic<u32>>;
@group(1) @binding(2) var<storage, read_write> hybrid_nodes: array<HybridNode>;
@group(1) @binding(3) var<storage, read> appearances: array<Appearance>;
@group(1) @binding(4) var<storage, read_write> clod_instances: array<ClodInstance>;
@group(2) @binding(0) var<storage, read_write> clod_list: array<u32>;
@group(2) @binding(1) var<storage, read_write> clod_indirect: array<DrawIndirect>;
@group(2) @binding(2) var<storage, read_write> billboard_list: array<u32>;
@group(2) @binding(3) var<storage, read_write> billboard_indirect: array<DrawIndirect>;
@group(3) @binding(0) var<storage, read> previous_velocities: array<vec4<f32>>;
@group(3) @binding(1) var<storage, read_write> crumb_state: CrumbState;
@group(3) @binding(2) var<storage, read_write> crumbs: array<Crumb>;

const INVALID: u32 = 0xffffffffu;
const FLAG_DENSE: u32 = 1u;
const FLAG_SEED: u32 = 2u;
const FLAG_CLOD_MEMBER: u32 = 4u;
const FLAG_STEEL_SUPPORTED: u32 = 8u;
// A hash bucket never contains more than a handful of grains at the demo radius. The cap
// only protects against degenerate inputs (for example every grain at one position).
const MAX_CHAIN_STEPS: u32 = 96u;
// Conservative bound of the solid sparse grain in particle radii.
// Must enclose the deformed geometry in hybrid_billboard.wgsl.
const BILLBOARD_BOUND_RADII: f32 = 1.0;

fn mix32(value: u32) -> u32 {
    var mixed = value;
    mixed = mixed ^ (mixed >> 16u);
    mixed = mixed * 0x7feb352du;
    mixed = mixed ^ (mixed >> 15u);
    mixed = mixed * 0x846ca68bu;
    mixed = mixed ^ (mixed >> 16u);
    return mixed;
}

fn random_unit(value: u32) -> f32 {
    return f32(mix32(value) >> 8u) / 16777216.0;
}

// Use the same editor-selected material as grains, dust and the soil surface.
fn material_for_index(_index: u32) -> u32 {
    return u32(frame.counts.w);
}

fn cell_hash(cell: vec3<i32>, mask: u32) -> u32 {
    let hashed = (bitcast<u32>(cell.x) * 73856093u)
        ^ (bitcast<u32>(cell.y) * 19349663u)
        ^ (bitcast<u32>(cell.z) * 83492791u);
    return hashed & mask;
}

fn is_seed_index(index: u32, salt: u32) -> bool {
    return random_unit(index ^ salt) < params.grid.w;
}

fn nearby_steel(point: vec3<f32>, reach: f32) -> u32 {
    var mask = 0u;
    for (var b = 0u; b < 8u; b += 1u) {
        if (soil_barrier_near(point, reach, params.barriers[b])) { mask |= 1u << b; }
    }
    return mask;
}

fn steel_between(start: vec3<f32>, end: vec3<f32>, mask: u32) -> bool {
    if (mask == 0u) { return false; }
    for (var b = 0u; b < 8u; b += 1u) {
        if ((mask & (1u << b)) != 0u && soil_barrier_hit(start, end, params.barriers[b]).w <= 1.0) { return true; }
    }
    return false;
}

// ---------------------------------------------------------------------------------------
// 1. Spatial hash: linked lists in one storage buffer. The first `table` words are the
//    bucket heads (index + 1, zero = empty); the following `count` words are the per-grain
//    next links. The heads are cleared by the renderer before this dispatch.
// ---------------------------------------------------------------------------------------
@compute @workgroup_size(64)
fn build_hash(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let index = invocation.x;
    let count = u32(frame.counts.x);
    if (index >= count) {
        return;
    }
    let cell = vec3<i32>(floor(particles[index].position * params.grid.y));
    let bucket = cell_hash(cell, params.hash.y);
    let previous = atomicExchange(&hash_grid[bucket], index + 1u);
    atomicStore(&hash_grid[params.hash.x + index], previous);
}

// ---------------------------------------------------------------------------------------
// 2. Per-grain neighbourhood classification. A grain is dense when it has at least
//    `clods.x` neighbours inside the density radius; dense grains pick the nearest dense
//    seed grain (a hash-selected candidate) within the claim radius as their clod centre.
//    Everything else is a sparse billboard. Seeds that are not dense never claim anyone
//    because only dense grains enter the "dense" branch below.
// ---------------------------------------------------------------------------------------
@compute @workgroup_size(64)
fn classify_particles(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let index = invocation.x;
    let count = u32(frame.counts.x);
    if (index >= count) {
        return;
    }
    // Gravel remains discrete stones; soil uses the same hybrid in every scene.
    if (u32(frame.counts.w) == 2u) {
        let appearance = appearances[index];
        hybrid_nodes[index] = HybridNode(INVALID, 0u, 0u, appearance.seed, appearance.material, 0u);
        return;
    }
    let particle = particles[index];
    let own_cell = vec3<i32>(floor(particle.position * params.grid.y));
    let inv_cell = params.grid.y;
    let density_radius_sq = params.grid.z * params.grid.z;
    let claim_radius_sq = params.grid.x * params.grid.x;
    let min_neighbors = u32(params.clods.x);
    let table = params.hash.x;
    let mask = params.hash.y;
    let salt = params.hash.z;
    let seed = is_seed_index(index, salt);
    let previous_node = hybrid_nodes[index];
    let steel_mask = nearby_steel(particle.position, max(params.grid.x, params.grid.z));

    var density = 0u;
    var best_seed = INVALID;
    var best_distance_sq = claim_radius_sq;

    for (var dz = -1; dz <= 1; dz = dz + 1) {
        for (var dy = -1; dy <= 1; dy = dy + 1) {
            for (var dx = -1; dx <= 1; dx = dx + 1) {
                let cell = own_cell + vec3<i32>(dx, dy, dz);
                let bucket = cell_hash(cell, mask);
                var item = atomicLoad(&hash_grid[bucket]);
                var steps = 0u;
                loop {
                    if (item == 0u || steps >= MAX_CHAIN_STEPS) {
                        break;
                    }
                    let other = item - 1u;
                    item = atomicLoad(&hash_grid[table + other]);
                    steps = steps + 1u;
                    let other_position = particles[other].position;
                    let other_cell = vec3<i32>(floor(other_position * inv_cell));
                    // Hash collisions can map several cells onto one bucket and the same
                    // bucket is probed from several neighbour cells. Only accept the grain
                    // once, in its own cell.
                    if (all(other_cell == cell)) {
                        let offset = other_position - particle.position;
                        let distance_sq = dot(offset, offset);
                        // Physical neighbours on the other side of steel cannot share a
                        // visual clod or contribute to this side's apparent density.
                        if (other != index && (distance_sq <= density_radius_sq
                            || (distance_sq < best_distance_sq && is_seed_index(other, salt)))
                            && steel_between(particle.position, other_position, steel_mask)) { continue; }
                        if (other != index && distance_sq <= density_radius_sq) {
                            density = density + 1u;
                        }
                        if (distance_sq < best_distance_sq && is_seed_index(other, salt)) {
                            best_seed = other;
                            best_distance_sq = distance_sq;
                        }
                    }
                }
            }
        }
    }

    var flags = 0u;
    var cluster = INVALID;
    if (density >= min_neighbors) {
        flags = flags | FLAG_DENSE;
        if (seed) {
            flags = flags | FLAG_SEED;
            // A dense seed is its own nearest candidate; this also covers the exact
            // boundary case where the candidate search would reject a zero distance.
            best_seed = index;
        }
        if (best_seed != INVALID) {
            flags = flags | FLAG_CLOD_MEMBER;
            cluster = best_seed;
        }
    }

    let appearance = appearances[index];
    var landing_state = 0u;
    if ((flags & (FLAG_DENSE | FLAG_SEED)) == (FLAG_DENSE | FLAG_SEED)) {
        // Seed indices are stable for a given classification pass, so a clod remembers that
        // it has already been airborne (and, later, that it has become soil).
        landing_state = previous_node.reserved;
        if (params.hash.w != 0u) {
            // A bucket can lift a previously landed group; recompute its soil bit this frame.
            landing_state = landing_state & 2u;
        }
    }
    // Only the ground projection is blocked; retain the normal volumetric soil renderer.
    let floor_point = vec3<f32>(particle.position.x, 0.0, particle.position.z);
    let supported_by_steel = steel_between(particle.position, floor_point, 255u);
    flags = flags | select(0u, FLAG_STEEL_SUPPORTED, supported_by_steel);
    hybrid_nodes[index] = HybridNode(
        cluster,
        density,
        flags,
        appearance.seed,
        appearance.material,
        landing_state,
    );
}

// ---------------------------------------------------------------------------------------
// 3. Fit one ellipsoid to the grains claimed by each dense seed: centroid, principal axes
//    of the covariance matrix and projected extents. The vertex shader turns this into a
//    lumpy volumetric clod. Non-seed grains receive an inactive instance.
// ---------------------------------------------------------------------------------------
struct Basis {
    x: vec3<f32>,
    y: vec3<f32>,
    z: vec3<f32>,
}

fn symmetric_eigen_basis(cov: array<f32, 9>) -> Basis {
    // Cyclic Jacobi rotations on a symmetric 3x3 matrix. `a` is row-major; `v` stores the
    // eigenvector matrix row-major, so the columns of `v` are the principal axes.
    var a = cov;
    var v = array<f32, 9>(
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
        0.0, 0.0, 1.0,
    );
    for (var sweep = 0; sweep < 8; sweep = sweep + 1) {
        for (var p = 0; p < 2; p = p + 1) {
            for (var q = p + 1; q < 3; q = q + 1) {
                let apq = a[p * 3 + q];
                if (abs(apq) > 1.0e-14) {
                    let app = a[p * 3 + p];
                    let aqq = a[q * 3 + q];
                    let theta = (aqq - app) / (2.0 * apq);
                    let sgn = select(-1.0, 1.0, theta >= 0.0);
                    let t = sgn / (abs(theta) + sqrt(theta * theta + 1.0));
                    let c = 1.0 / sqrt(t * t + 1.0);
                    let s = t * c;
                    let tau = s / (1.0 + c);
                    a[p * 3 + p] = app - t * apq;
                    a[q * 3 + q] = aqq + t * apq;
                    a[p * 3 + q] = 0.0;
                    a[q * 3 + p] = 0.0;
                    for (var r = 0; r < 3; r = r + 1) {
                        if (r != p && r != q) {
                            let g = a[r * 3 + p];
                            let h = a[r * 3 + q];
                            let next_p = g - s * (h + g * tau);
                            let next_q = h + s * (g - h * tau);
                            a[r * 3 + p] = next_p;
                            a[p * 3 + r] = next_p;
                            a[r * 3 + q] = next_q;
                            a[q * 3 + r] = next_q;
                        }
                        let column_p = v[r * 3 + p];
                        let column_q = v[r * 3 + q];
                        v[r * 3 + p] = column_p - s * (column_q + column_p * tau);
                        v[r * 3 + q] = column_q + s * (column_p - column_q * tau);
                    }
                }
            }
        }
    }
    return Basis(
        vec3<f32>(v[0], v[3], v[6]),
        vec3<f32>(v[1], v[4], v[7]),
        vec3<f32>(v[2], v[5], v[8]),
    );
}

fn inactive_clod() -> ClodInstance {
    return ClodInstance(
        vec4<f32>(0.0),
        vec4<f32>(0.0),
        vec4<f32>(0.0),
        vec4<f32>(0.0),
        vec4<u32>(0u),
        vec4<f32>(0.0),
    );
}

@compute @workgroup_size(64)
fn fit_clods(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let index = invocation.x;
    let count = u32(frame.counts.x);
    if (index >= count) {
        return;
    }
    let node = hybrid_nodes[index];
    if ((node.flags & (FLAG_DENSE | FLAG_SEED)) != (FLAG_DENSE | FLAG_SEED)) {
        clod_instances[index] = inactive_clod();
        return;
    }

    // Landed seeds stay soil until reset; no centroid/covariance fit is needed again.
    if ((node.reserved & 1u) != 0u && params.hash.w == 0u) {
        clod_instances[index] = inactive_clod();
        return;
    }
    let grain = particles[index];
    let own_cell = vec3<i32>(floor(grain.position * params.grid.y));
    let inv_cell = params.grid.y;
    let table = params.hash.x;
    let mask = params.hash.y;

    // Pass 1: member count and centroid. Every grain claimed by this seed is visited; no
    // fixed-size member array is used, so large clods are fitted without dropping grains.
    var member_count = 0u;
    var sum = vec3<f32>(0.0);
    var sum_speed = 0.0;
    var lowest_surface = 1.0e9;
    var steel_supported = false;
    for (var dz = -1; dz <= 1; dz = dz + 1) {
        for (var dy = -1; dy <= 1; dy = dy + 1) {
            for (var dx = -1; dx <= 1; dx = dx + 1) {
                let cell = own_cell + vec3<i32>(dx, dy, dz);
                let bucket = cell_hash(cell, mask);
                var item = atomicLoad(&hash_grid[bucket]);
                var steps = 0u;
                loop {
                    if (item == 0u || steps >= MAX_CHAIN_STEPS) {
                        break;
                    }
                    let other = item - 1u;
                    item = atomicLoad(&hash_grid[table + other]);
                    steps = steps + 1u;
                    if (hybrid_nodes[other].cluster != index) {
                        continue;
                    }
                    let other_particle = particles[other];
                    let other_position = other_particle.position;
                    let other_cell = vec3<i32>(floor(other_position * inv_cell));
                    if (all(other_cell == cell)) {
                        member_count = member_count + 1u;
                        sum = sum + other_position;
                        steel_supported = steel_supported || (hybrid_nodes[other].flags & FLAG_STEEL_SUPPORTED) != 0u;
                        sum_speed = sum_speed + length(other_particle.velocity);
                        lowest_surface = min(
                            lowest_surface,
                            other_position.y - other_particle.radius,
                        );
                    }
                }
            }
        }
    }
    if (member_count == 0u) {
        clod_instances[index] = inactive_clod();
        hybrid_nodes[index].reserved = 0u;
        return;
    }
    let inverse_count = 1.0 / f32(member_count);
    let centroid = sum * inverse_count;
    // A clod is volumetric soil only until it lands. Touching the floor, or slowing down
    // near it after having been airborne, hands the same grains over to the soil renderer on
    // this frame: its fitted clod is deactivated, and both `cull_billboards` and
    // `splat_surface` see the soil bit through its seed node. There is no blended state.
    let land_speed = max(params.clods.z, 0.05);
    let land_depth = max(params.clods.w, 0.0);
    let mean_speed = sum_speed * inverse_count;
    let previous_state = hybrid_nodes[index].reserved;
    let seen_fast = (previous_state & 2u) != 0u || mean_speed > land_speed * 1.5;
    let touching_floor = lowest_surface <= grain.radius * 0.18;
    let resting_near_floor = seen_fast
        && mean_speed <= land_speed
        && lowest_surface <= land_depth;
    let reversible = params.hash.w != 0u;
    let resting_soil = mean_speed <= land_speed && lowest_surface <= land_depth;
    let landed = !steel_supported && select(
        (previous_state & 1u) != 0u || touching_floor || resting_near_floor,
        touching_floor || resting_soil,
        reversible,
    );
    hybrid_nodes[index].reserved = select(0u, 1u, landed) | select(0u, 2u, seen_fast);
    if (landed) {
        clod_instances[index] = inactive_clod();
        return;
    }

    // Pass 2: symmetric covariance of the members around the centroid.
    var cxx = 0.0;
    var cxy = 0.0;
    var cxz = 0.0;
    var cyy = 0.0;
    var cyz = 0.0;
    var czz = 0.0;
    for (var dz = -1; dz <= 1; dz = dz + 1) {
        for (var dy = -1; dy <= 1; dy = dy + 1) {
            for (var dx = -1; dx <= 1; dx = dx + 1) {
                let cell = own_cell + vec3<i32>(dx, dy, dz);
                let bucket = cell_hash(cell, mask);
                var item = atomicLoad(&hash_grid[bucket]);
                var steps = 0u;
                loop {
                    if (item == 0u || steps >= MAX_CHAIN_STEPS) {
                        break;
                    }
                    let other = item - 1u;
                    item = atomicLoad(&hash_grid[table + other]);
                    steps = steps + 1u;
                    if (hybrid_nodes[other].cluster != index) {
                        continue;
                    }
                    let other_position = particles[other].position;
                    let other_cell = vec3<i32>(floor(other_position * inv_cell));
                    if (all(other_cell == cell)) {
                        let offset = other_position - centroid;
                        cxx = cxx + offset.x * offset.x;
                        cxy = cxy + offset.x * offset.y;
                        cxz = cxz + offset.x * offset.z;
                        cyy = cyy + offset.y * offset.y;
                        cyz = cyz + offset.y * offset.z;
                        czz = czz + offset.z * offset.z;
                    }
                }
            }
        }
    }
    let radius = grain.radius;
    // Regularise the covariance so even a one-grain clod has a well-conditioned basis.
    let regularization = radius * radius * 0.30;
    let covariance = array<f32, 9>(
        cxx * inverse_count + regularization, cxy * inverse_count, cxz * inverse_count,
        cxy * inverse_count, cyy * inverse_count + regularization, cyz * inverse_count,
        cxz * inverse_count, cyz * inverse_count, czz * inverse_count + regularization,
    );
    let basis = symmetric_eigen_basis(covariance);

    // Pass 3: extents of the member positions projected onto the principal axes.
    var minimum = vec3<f32>(1.0e9);
    var maximum = vec3<f32>(-1.0e9);
    for (var dz = -1; dz <= 1; dz = dz + 1) {
        for (var dy = -1; dy <= 1; dy = dy + 1) {
            for (var dx = -1; dx <= 1; dx = dx + 1) {
                let cell = own_cell + vec3<i32>(dx, dy, dz);
                let bucket = cell_hash(cell, mask);
                var item = atomicLoad(&hash_grid[bucket]);
                var steps = 0u;
                loop {
                    if (item == 0u || steps >= MAX_CHAIN_STEPS) {
                        break;
                    }
                    let other = item - 1u;
                    item = atomicLoad(&hash_grid[table + other]);
                    steps = steps + 1u;
                    if (hybrid_nodes[other].cluster != index) {
                        continue;
                    }
                    let other_position = particles[other].position;
                    let other_cell = vec3<i32>(floor(other_position * inv_cell));
                    if (all(other_cell == cell)) {
                        let offset = other_position - centroid;
                        let projected = vec3<f32>(
                            dot(offset, basis.x),
                            dot(offset, basis.y),
                            dot(offset, basis.z),
                        );
                        minimum = min(minimum, projected);
                        maximum = max(maximum, projected);
                    }
                }
            }
        }
    }
    let padding = radius * params.clods.y;
    var half_extents = max(
        (maximum - minimum) * 0.5 + vec3<f32>(padding),
        vec3<f32>(radius),
    );
    half_extents = min(half_extents, vec3<f32>(radius * 7.0));
    let middle = (maximum + minimum) * 0.5;
    let center = centroid + basis.x * middle.x + basis.y * middle.y + basis.z * middle.z;

    clod_instances[index] = ClodInstance(
        vec4<f32>(center, radius),
        vec4<f32>(basis.x, half_extents.x),
        vec4<f32>(basis.y, half_extents.y),
        vec4<f32>(basis.z, half_extents.z),
        vec4<u32>(node.seed, node.material, member_count, 1u),
        vec4<f32>(grain.position, bitcast<f32>(nearby_steel(grain.position,
            distance(grain.position, center) + length(half_extents) * 1.2))),
    );
}

// ---------------------------------------------------------------------------------------
// 4. Compact the active clod instances into an indirect draw counter and instance list.
// ---------------------------------------------------------------------------------------
@compute @workgroup_size(64)
fn compact_clods(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let index = invocation.x;
    let count = u32(frame.counts.x);
    if (index >= count) {
        return;
    }
    if (clod_instances[index].identity.w == 0u) {
        return;
    }
    let slot = atomicAdd(&clod_indirect[0].instance_count, 1u);
    if (slot < count) {
        clod_list[slot] = index;
    }
}

// ---------------------------------------------------------------------------------------
// 5. Billboard compaction for sparse grains. A grain claimed by an airborne clod is inside
//    that volumetric mesh and is skipped. A landed clod is no longer volumetric: its grains
//    are handed to the soil heightfield, so they are not turned back into loose billboards.
//    A dense grain whose seed never produced a clod still falls back to a billboard.
// ---------------------------------------------------------------------------------------
@compute @workgroup_size(64)
fn cull_billboards(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let index = invocation.x;
    let count = u32(frame.counts.x);
    if (index >= count) {
        return;
    }
    let node = hybrid_nodes[index];
    if ((node.flags & FLAG_CLOD_MEMBER) != 0u && node.cluster != INVALID) {
        let clod_active = clod_instances[node.cluster].identity.w != 0u;
        let clod_landed = (hybrid_nodes[node.cluster].reserved & 1u) != 0u;
        if (clod_active || clod_landed) {
            return;
        }
    }
    let particle = particles[index];
    let clip = frame.view_proj * vec4<f32>(particle.position, 1.0);
    if (clip.w <= 0.0001) {
        return;
    }
    let radius_px = particle.radius * BILLBOARD_BOUND_RADII * frame.lod.w / clip.w;
    if (radius_px < frame.lod.z) {
        return;
    }
    let margin = vec2<f32>(
        2.0 * radius_px * frame.viewport.z,
        2.0 * radius_px * frame.viewport.w,
    );
    if (abs(clip.x) > clip.w * (1.0 + margin.x)
        || abs(clip.y) > clip.w * (1.0 + margin.y)) {
        return;
    }
    let slot = atomicAdd(&billboard_indirect[0].instance_count, 1u);
    if (slot < count) {
        billboard_list[slot] = index;
    }
}

// ---------------------------------------------------------------------------------------
// 6. Impact crumbs: small solid soil fragments emitted by strong deceleration, integrated
//    ballistically with floor bounces and spin. Renderer-owned, pooled, never feeds back.
// ---------------------------------------------------------------------------------------
@compute @workgroup_size(64)
fn emit_crumbs(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let index = invocation.x;
    let count = u32(frame.counts.x);
    if (index >= count) {
        return;
    }
    let frame_index = u32(frame.camera_up.w);
    if (frame_index == 0u) {
        return;
    }
    let particle = particles[index];
    let previous = previous_velocities[index];
    let velocity = particle.velocity;
    let impact = length(velocity - previous.xyz);
    if (impact <= params.crumbs.z) {
        return;
    }
    let probability = clamp((impact - params.crumbs.z) * params.crumbs.w, 0.0, 0.16);
    let random = random_unit(index ^ (frame_index * 747796405u) ^ 0xc2b2ae35u);
    if (random >= probability) {
        return;
    }
    let reservation = atomicAdd(&crumb_state.emitted_this_frame, 1u);
    if (reservation >= u32(params.crumbs.y)) {
        return;
    }
    let capacity = max(u32(params.crumbs.x), 1u);
    let slot = atomicAdd(&crumb_state.cursor, 1u) % capacity;

    let random_a = random_unit(index ^ (frame_index * 2246822519u) ^ 0x51ed270bu);
    let random_b = random_unit(index ^ (frame_index * 3266489917u) ^ 0x9e3779b9u);
    let random_c = random_unit(index ^ (frame_index * 668265263u) ^ 0x7f4a7c15u);
    let angle = random_unit(index ^ (frame_index * 374761393u) ^ 0x3c6ef372u) * 6.283185307;
    let radial = vec3<f32>(cos(angle), 0.0, sin(angle));
    let power = clamp(impact * 0.42, 0.3, 1.9);
    let grain_radius = particle.radius;

    var position = particle.position;
    position += vec3<f32>(
        (random_a - 0.5) * grain_radius * 1.2,
        0.15 * grain_radius + random_b * grain_radius * 0.5,
        (random_c - 0.5) * grain_radius * 1.2,
    );
    position.y = max(position.y, grain_radius * 0.5);

    let upward = (0.6 + 1.1 * power) * (0.45 + 0.8 * random_b);
    var crumb_velocity = velocity * 0.05
        + radial * (0.9 + 1.5 * power) * (0.55 + 0.75 * random_a)
        + vec3<f32>(0.0, upward, 0.0);
    crumb_velocity.y = max(crumb_velocity.y, velocity.y * 0.12 + 0.35);
    let size = grain_radius * (0.26 + 0.34 * random_c) * (0.85 + 0.25 * power);
    let lifetime = 0.75 + 1.35 * random_a;
    let spin_axis = normalize(vec3<f32>(
        random_b - 0.5,
        random_c + 0.35,
        random_a - 0.5,
    ) + vec3<f32>(0.0, 0.15, 0.0));
    let spin_speed = (5.0 + 14.0 * random_b) * (0.6 + 0.5 * power);

    crumbs[slot].position_and_size = vec4<f32>(position, size);
    crumbs[slot].velocity_and_life = vec4<f32>(crumb_velocity, lifetime);
    crumbs[slot].orientation = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    crumbs[slot].angular_and_seed = vec4<f32>(spin_axis * spin_speed, random_a);
    crumbs[slot].age_and_material = vec4<f32>(
        0.0,
        f32(material_for_index(index)),
        size,
        0.0,
    );
}

fn quat_multiply(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(
        a.w * b.xyz + b.w * a.xyz + cross(a.xyz, b.xyz),
        a.w * b.w - dot(a.xyz, b.xyz),
    );
}

@compute @workgroup_size(64)
fn integrate_crumbs(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let index = invocation.x;
    let capacity = u32(params.crumbs.x);
    if (index >= capacity) {
        return;
    }
    let lifetime = crumbs[index].velocity_and_life.w;
    let age = crumbs[index].age_and_material.x;
    if (lifetime <= 0.0 || age >= lifetime) {
        return;
    }
    let dt = max(frame.camera_right.w, 0.0);
    let new_age = age + dt;
    if (new_age >= lifetime) {
        crumbs[index].velocity_and_life.w = 0.0;
        crumbs[index].position_and_size.w = 0.0;
        return;
    }

    var velocity = crumbs[index].velocity_and_life.xyz;
    velocity = velocity * exp(-params.crumb_dynamics.y * dt);
    velocity.y -= params.crumb_dynamics.x * dt;
    var position = crumbs[index].position_and_size.xyz + velocity * dt;
    let radius = crumbs[index].age_and_material.z;
    let floor_height = radius * 0.62;
    var angular = crumbs[index].angular_and_seed.xyz;
    if (position.y < floor_height) {
        position.y = floor_height;
        if (velocity.y < 0.0) {
            velocity.y = -velocity.y * params.crumb_dynamics.z;
            if (velocity.y < 0.4) {
                velocity.y = 0.0;
            }
            let friction = params.crumb_dynamics.w;
            velocity.x *= 1.0 - friction;
            velocity.z *= 1.0 - friction;
            angular *= 0.72;
        }
    }
    var orientation = crumbs[index].orientation;
    let spin = vec4<f32>(angular, 0.0);
    let delta = quat_multiply(spin, orientation);
    orientation = normalize(orientation + delta * (0.5 * dt));

    crumbs[index].position_and_size = vec4<f32>(position, radius);
    crumbs[index].velocity_and_life = vec4<f32>(velocity, lifetime);
    crumbs[index].orientation = orientation;
    crumbs[index].angular_and_seed = vec4<f32>(angular, crumbs[index].angular_and_seed.w);
    crumbs[index].age_and_material.x = new_age;
}
