// Renderer-only coarse soil surface. Particles remain the physical DEM bodies; this compute
// pass splats the settled grain column tops into a low-resolution height/occupancy field.
// Sparse falling grains stay below the occupancy threshold, so no skin follows the cloud.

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

struct SoilSurfaceParams {
    // x = half extent (m), y = cell size, z = inverse cell size, w = splat radius.
    grid: vec4<f32>,
    // x = fraction of particle radius added to the column top, y = particle count,
    // z = maximum grain speed for inclusion, w = 1 once the visual skin is allowed to form.
    surface: vec4<f32>,
}

@group(0) @binding(0) var<uniform> surface_params: SoilSurfaceParams;
@group(1) @binding(0) var<storage, read> particles: array<Particle>;
@group(1) @binding(1) var<storage, read_write> surface_heights: array<atomic<u32>>;
@group(1) @binding(2) var<storage, read_write> surface_density: array<atomic<u32>>;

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
    if (dot(particle.velocity, particle.velocity) > surface_params.surface.z * surface_params.surface.z) {
        return;
    }
    let top = max(0.0, particle.position.y + particle.radius * surface_params.surface.x);
    let top_bits = bitcast<u32>(top);
    let cell_size = surface_params.grid.y;
    let shifted_xz = particle.position.xz
        + vec2<f32>(surface_params.grid.x, surface_params.grid.x);
    let base = vec2<i32>(floor(shifted_xz * surface_params.grid.z));

    for (var offset_z: i32 = -2; offset_z <= 2; offset_z = offset_z + 1) {
        for (var offset_x: i32 = -2; offset_x <= 2; offset_x = offset_x + 1) {
            let cell = base + vec2<i32>(offset_x, offset_z);
            if (
                cell.x < 0 || cell.y < 0
                || cell.x >= i32(SOIL_GRID_SIZE) || cell.y >= i32(SOIL_GRID_SIZE)
            ) {
                continue;
            }
            let center = (vec2<f32>(cell) + vec2<f32>(0.5)) * cell_size
                - vec2<f32>(surface_params.grid.x, surface_params.grid.x);
            if (distance(center, particle.position.xz) > surface_params.grid.w) {
                continue;
            }
            let slot = u32(cell.y) * SOIL_GRID_SIZE + u32(cell.x);
            atomicMax(&surface_heights[slot], top_bits);
            atomicAdd(&surface_density[slot], 1u);
        }
    }
}
