//! Continuous deposition benchmark: count, seconds. No moving container or lateral walls.
use simp_particles::{ground, Particle, ParticleWorld, SoilMaterial, DEFAULT_STEP_SECONDS};
use std::time::Instant;
fn main() {
    let mut args = std::env::args().skip(1);
    let count: usize = args.next().and_then(|v| v.parse().ok()).unwrap_or(8192);
    let seconds: f32 = args.next().and_then(|v| v.parse().ok()).unwrap_or(30.0);
    let material = SoilMaterial::DRY_SOIL;
    let mut world = ParticleWorld::new(Vec::new(), material, vec![ground(0.0)]);
    let start = Instant::now();
    let steps = (seconds / DEFAULT_STEP_SECONDS) as usize;
    for step in 0..steps {
        // 36 grains per 0.1 s, leaving vertical clearance between successive layers.
        if step % 48 == 0 && world.particles().len() < count {
            let height = 3.0;
            let remaining = (count - world.particles().len()).min(36);
            let grains: Vec<_> = (0..remaining)
                .map(|i| {
                    Particle::from_material(
                        [
                            (i % 6) as f32 * 0.14 - 0.35 + ((step + i * 17) % 13) as f32 * 0.001,
                            height,
                            (i / 6) as f32 * 0.14 - 0.35
                                + ((step * 7 + i * 31) % 17) as f32 * 0.001,
                        ],
                        0.065,
                        &material,
                    )
                })
                .collect();
            world.append_particles(&grains);
        }
        world.step(DEFAULT_STEP_SECONDS);
    }
    let d = world.diagnostics();
    println!(
        "count={} height={:.3} width={:.3} depth={:.3} vmax={:.3} wall={:.3}s",
        d.count,
        d.max_position[1],
        d.max_position[0] - d.min_position[0],
        d.max_position[2] - d.min_position[2],
        d.max_speed,
        start.elapsed().as_secs_f32()
    );
}
