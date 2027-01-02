//! Headless GPU benchmark for the bonded soil clod:
//! `cargo run --release -p simp-particles --features gpu --example gpu_clod_bench -- [count] [seconds] [preset]`
//!
//! `preset` is one of `dry_soil` (default), `wet_sand`, `dry_sand`, `gravel`.

use simp_particles::gpu::{compute_device_limits, GpuParticleWorld};
use simp_particles::{cohesive_clod, ground, Particle, SoilPreset, DEFAULT_STEP_SECONDS};
use std::time::Instant;

fn main() {
    let mut arguments = std::env::args().skip(1);
    let count: usize = arguments
        .next()
        .and_then(|value| value.parse().ok())
        .unwrap_or(2_048);
    let seconds: f32 = arguments
        .next()
        .and_then(|value| value.parse().ok())
        .unwrap_or(10.0);
    let preset_name = arguments.next().unwrap_or_else(|| "dry_soil".to_owned());
    let material = match preset_name.as_str() {
        "dry_soil" => SoilPreset::DrySoil.material(),
        "wet_sand" => SoilPreset::WetSand.material(),
        "dry_sand" => SoilPreset::DrySand.material(),
        "gravel" => SoilPreset::Gravel.material(),
        other => panic!("unknown soil preset {other:?}"),
    };

    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::from_env_or_default());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        force_fallback_adapter: false,
        compatible_surface: None,
    }))
    .expect("no compute-capable graphics adapter");
    let info = adapter.get_info();
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("SIMP Particles GPU clod benchmark device"),
        required_features: wgpu::Features::empty(),
        required_limits: compute_device_limits(&adapter),
        memory_hints: wgpu::MemoryHints::Performance,
        trace: wgpu::Trace::Off,
    }))
    .expect("failed to create a GPU device");
    device.on_uncaptured_error(Box::new(|error| {
        eprintln!("GPU validation error: {error}");
        std::process::exit(1);
    }));

    let clod = cohesive_clod(count, 0.065, &material, 0.0);
    let total_bonds = clod.bonds.len();
    let mut world = GpuParticleWorld::new_with_bonds(
        &device,
        &queue,
        &clod.particles,
        &clod.bonds,
        &material,
        &[ground(0.0)],
    );
    let steps = (seconds / DEFAULT_STEP_SECONDS).round() as u32;
    let report_every = (0.5 / DEFAULT_STEP_SECONDS).round() as u32;

    println!(
        "GPU bonded clod: {count} grains, {total_bonds} bonds, {preset_name} at {} Hz on {} ({:?})",
        (1.0 / DEFAULT_STEP_SECONDS).round(),
        info.name,
        info.backend
    );
    let started = Instant::now();
    let mut step = 0;
    while step < steps {
        let batch = 8.min(steps - step).min(report_every - step % report_every);
        world.step_many(DEFAULT_STEP_SECONDS, batch);
        step += batch;
        if step % report_every == 0 || step == steps {
            let states = world.read_particles();
            let asleep = world.sleeping_count();
            let active_bonds = world.active_bond_count();
            let diagnostics = diagnostics(&states);
            println!(
                "t={:5.2}s  ke={:9.3} J  vmax={:7.3}  vmean={:7.4}  spinmax={:6.3}  y=[{:6.2}, {:6.2}]  x=[{:6.2}, {:6.2}]  z=[{:6.2}, {:6.2}]  bonds={}/{}  asleep={}",
                step as f32 * DEFAULT_STEP_SECONDS,
                diagnostics.kinetic_energy,
                diagnostics.max_speed,
                diagnostics.mean_speed,
                diagnostics.max_spin_speed,
                diagnostics.min_y,
                diagnostics.max_y,
                diagnostics.min_x,
                diagnostics.max_x,
                diagnostics.min_z,
                diagnostics.max_z,
                active_bonds,
                total_bonds,
                asleep
            );
        }
    }
    let wall_time = started.elapsed();
    println!(
        "wall={:.3}s  realtime_factor={:.2}x  steps={}  active_bonds={}  broken_bonds={}",
        wall_time.as_secs_f32(),
        seconds / wall_time.as_secs_f32(),
        world.steps(),
        world.active_bond_count(),
        world.broken_bond_count()
    );
}

struct Diagnostics {
    kinetic_energy: f32,
    max_speed: f32,
    max_spin_speed: f32,
    mean_speed: f32,
    min_y: f32,
    max_y: f32,
    min_x: f32,
    max_x: f32,
    min_z: f32,
    max_z: f32,
}

fn diagnostics(particles: &[Particle]) -> Diagnostics {
    let mut kinetic_energy = 0.0;
    let mut max_speed = 0.0_f32;
    let mut max_spin_speed = 0.0_f32;
    let mut speed_sum = 0.0;
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    let mut min_x = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut min_z = f32::INFINITY;
    let mut max_z = f32::NEG_INFINITY;
    for particle in particles {
        assert!(
            particle.position.iter().all(|value| value.is_finite())
                && particle.velocity.iter().all(|value| value.is_finite())
                && particle
                    .angular_velocity
                    .iter()
                    .all(|value| value.is_finite()),
            "GPU simulation produced a non-finite particle state"
        );
        kinetic_energy += particle.kinetic_energy();
        let speed = particle.speed();
        max_speed = max_speed.max(speed);
        max_spin_speed = max_spin_speed.max(particle.angular_speed() * particle.radius);
        speed_sum += speed;
        min_y = min_y.min(particle.position[1]);
        max_y = max_y.max(particle.position[1]);
        min_x = min_x.min(particle.position[0]);
        max_x = max_x.max(particle.position[0]);
        min_z = min_z.min(particle.position[2]);
        max_z = max_z.max(particle.position[2]);
    }
    Diagnostics {
        kinetic_energy,
        max_speed,
        max_spin_speed,
        mean_speed: speed_sum / particles.len() as f32,
        min_y,
        max_y,
        min_x,
        max_x,
        min_z,
        max_z,
    }
}
