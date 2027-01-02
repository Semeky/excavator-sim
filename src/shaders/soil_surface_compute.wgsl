// Renderer-only coarse soil surface. Particles remain the physical DEM bodies; this compute
// pass splats the grain column tops into a low-resolution height/occupancy field. Normally
// only slow grains contribute, so sparse falling grains stay below the occupancy threshold
// and no skin follows the cloud. A clod that has landed is handed to this pass directly:
// its members are already hidden from the volumetric and billboard renderers and become
// soil on the frame of impact, even while their grains still carry impact velocity.

const SOIL_GRID_SIZE: u32 = 192u;

struct Particle {
    position: vec3<f32>,
    radius: f32,
    velocity: vec3<f32>,
    mass: f32,
    orientation: vec4<f32>,
    angular_velocity: vec3<f32>,
    clump_seed: u32,
}

struct HybridNode {
    cluster: u32,
    density: u32,
    flags: u32,
    seed: u32,
    material: u32,
    reserved: u32,
}

const CLOD_MEMBER_FLAG: u32 = 4u;
const NO_CLUSTER: u32 = 0xffffffffu;

struct SoilSurfaceParams {
    // x = half extent (m), y = cell size, z = inverse cell size, w = splat radius.
    grid: vec4<f32>,
    // xy = world-space x/z centre of the cell-aligned soil field.
    origin: vec4<f32>,
    // x = fraction of particle radius added to the column top, y = particle count,
    // z = maximum grain speed for inclusion, w = 1 once the visual skin is allowed to form.
    surface: vec4<f32>,
    // x = frame delta seconds, y = rising response (1/s), z = retreat response (1/s),
    // w = reversible excavatable surface, rebuilt without stale history.
    motion: vec4<f32>,
}

const SURFACE_BASE_HEIGHT: f32 = -0.015;

@group(0) @binding(0) var<uniform> surface_params: SoilSurfaceParams;
@group(0) @binding(1) var<uniform> steel: SoilBarrierParams;
@group(1) @binding(0) var<storage, read> particles: array<Particle>;
@group(1) @binding(1) var<storage, read_write> surface_heights: array<atomic<u32>>;
@group(1) @binding(2) var<storage, read_write> surface_density: array<atomic<u32>>;
@group(1) @binding(3) var<storage, read_write> surface_state: array<vec4<f32>>;
@group(1) @binding(4) var<storage, read> hybrid_nodes: array<HybridNode>;

@compute @workgroup_size(64)
fn splat_surface(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let index = invocation.x;
    if (index >= u32(surface_params.surface.y)) {
        return;
    }
    if (surface_params.surface.w < 0.5) {
        return;
    }
    let particle = particles[index];
    let node = hybrid_nodes[index];
    // Grains above steel stay volumetric; the ground on its other side keeps its skin.
    if ((node.flags & 8u) != 0u) { return; }
    var landed_soil = false;
    if ((node.flags & CLOD_MEMBER_FLAG) != 0u && node.cluster != NO_CLUSTER) {
        landed_soil = (hybrid_nodes[node.cluster].reserved & 1u) != 0u;
    }
    if (surface_params.motion.w > 0.5 && !landed_soil
        && particle.position.y > particle.radius * 2.0) {
        // Detached soil belongs to its volumetric clod/grain, even if a raised bucket stops.
        // Splatting it into a ground heightfield would create a tall solid column below it.
        return;
    }
    if (!landed_soil
        && dot(particle.velocity, particle.velocity)
            > surface_params.surface.z * surface_params.surface.z) {
        return;
    }
    let top = max(0.0, particle.position.y + particle.radius * surface_params.surface.x);
    let top_bits = bitcast<u32>(top);
    let cell_size = surface_params.grid.y;
    let origin = surface_params.origin.xy;
    let shifted_xz = particle.position.xz - origin
        + vec2<f32>(surface_params.grid.x, surface_params.grid.x);
    let base = vec2<i32>(floor(shifted_xz * surface_params.grid.z));
    var steel_mask = 0u;
    let reach = surface_params.grid.w + particle.radius * surface_params.surface.x;
    for (var b = 0u; b < 8u; b += 1u) {
        if (soil_barrier_near(particle.position, reach, steel.barriers[b])) { steel_mask |= 1u << b; }
    }

    for (var offset_z: i32 = -2; offset_z <= 2; offset_z = offset_z + 1) {
        for (var offset_x: i32 = -2; offset_x <= 2; offset_x = offset_x + 1) {
            let cell = base + vec2<i32>(offset_x, offset_z);
            if (
                cell.x < 0 || cell.y < 0
                || cell.x >= i32(SOIL_GRID_SIZE) || cell.y >= i32(SOIL_GRID_SIZE)
            ) {
                continue;
            }
            let center = origin + (vec2<f32>(cell) + vec2<f32>(0.5)) * cell_size
                - vec2<f32>(surface_params.grid.x, surface_params.grid.x);
            if (distance(center, particle.position.xz) > surface_params.grid.w) {
                continue;
            }
            // A splat must not spread a ground column laterally through a bucket plate.
            var blocked = false;
            let splat_point = vec3<f32>(center.x, top, center.y);
            for (var b = 0u; b < 8u; b += 1u) {
                if ((steel_mask & (1u << b)) == 0u) { continue; }
                blocked = blocked || soil_barrier_hit(particle.position, splat_point, steel.barriers[b]).w <= 1.0;
            }
            if (blocked) { continue; }
            let slot = u32(cell.y) * SOIL_GRID_SIZE + u32(cell.x);
            atomicMax(&surface_heights[slot], top_bits);
            atomicAdd(&surface_density[slot], 1u);
        }
    }
}

// The raw splat is rebuilt from live DEM positions every frame. This history pass is what
// makes the visual bed continuous in time: newly settled columns rise smoothly, and columns
// uncovered by moving grains retreat instead of snapping flat. Only the renderer reads it.
@compute @workgroup_size(64)
fn settle_surface(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let index = invocation.x;
    if (index >= SOIL_GRID_SIZE * SOIL_GRID_SIZE) {
        return;
    }
    let previous = surface_state[index];
    let density = f32(surface_density[index]);
    let target_coverage = smoothstep(0.6, 1.8, density);
    let raw_height = bitcast<f32>(surface_heights[index]);
    let target_height = mix(SURFACE_BASE_HEIGHT, raw_height, target_coverage);
    let dt = clamp(surface_params.motion.x, 0.0, 0.05);
    let rising = target_coverage >= previous.y || target_height > previous.x;
    let rate = select(surface_params.motion.z, surface_params.motion.y, rising);
    let weight = select(1.0 - exp(-max(rate, 0.0) * dt), 1.0, surface_params.motion.w > 0.5);
    let height = mix(previous.x, target_height, weight);
    let coverage = mix(previous.y, target_coverage, weight);
    surface_state[index] = vec4<f32>(
        height,
        clamp(coverage, 0.0, 1.0),
        target_coverage,
        0.0,
    );
}
