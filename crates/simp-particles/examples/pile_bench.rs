//! Headless CPU pile benchmark:
//! `cargo run --release -p simp-particles --example pile_bench -- [count] [seconds]`

use simp_particles::{ground, pour_pile, ParticleMaterial, ParticleWorld, DEFAULT_STEP_SECONDS};
use std::time::Instant;

fn main() {
    let mut arguments = std::env::args().skip(1);
    let count: usize = arguments
        .next()
        .and_then(|value| value.parse().ok())
        .unwrap_or(3_072);
    let seconds: f32 = arguments
        .next()
        .and_then(|value| value.parse().ok())
        .unwrap_or(10.0);

    let material = ParticleMaterial::default();
    let radius = 0.065;
    let particles = pour_pile(count, radius, &material, 0.0);
    let mut world = ParticleWorld::new(particles, material, vec![ground(0.0)]);
    let steps = (seconds / DEFAULT_STEP_SECONDS).round() as u32;
    let report_every = (1.0 / DEFAULT_STEP_SECONDS).round() as u32;
    let started = Instant::now();
    let mut elapsed_steps = 0_u32;

    println!(
        "CPU DEM benchmark: {count} particles, radius {radius} m, {steps} steps at {} Hz",
        (1.0 / DEFAULT_STEP_SECONDS).round()
    );
    while elapsed_steps < steps {
        world.step(DEFAULT_STEP_SECONDS);
        elapsed_steps += 1;
        if elapsed_steps % report_every == 0 || elapsed_steps == steps {
            let diagnostics = world.diagnostics();
            println!(
                "t={:5.2}s  ke={:9.3} J  vmax={:7.3}  vmean={:7.4}  y=[{:6.2}, {:6.2}]  contacts={}  asleep={}",
                elapsed_steps as f32 * DEFAULT_STEP_SECONDS,
                diagnostics.kinetic_energy,
                diagnostics.max_speed,
                diagnostics.mean_speed,
                diagnostics.min_position[1],
                diagnostics.max_position[1],
                world.solver().last_contact_count(),
                world.solver().sleeping_count(),
            );
        }
    }

    let wall_time = started.elapsed();
    let diagnostics = world.diagnostics();
    println!(
        "wall={:.3}s  realtime_factor={:.2}x  max_penetration={:.4}m",
        wall_time.as_secs_f32(),
        seconds / wall_time.as_secs_f32(),
        world.max_penetration()
    );
    println!(
        "bounds: x=[{:.3}, {:.3}] y=[{:.3}, {:.3}] z=[{:.3}, {:.3}]",
        diagnostics.min_position[0],
        diagnostics.max_position[0],
        diagnostics.min_position[1],
        diagnostics.max_position[1],
        diagnostics.min_position[2],
        diagnostics.max_position[2],
    );
}
