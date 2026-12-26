//! Headless wgpu compute benchmark and correctness check:
//! `cargo run --release -p simp-particles --features gpu --example gpu_bench -- [count] [seconds]`

use simp_particles::gpu::GpuParticleWorld;
use simp_particles::{ground, pour_pile, Particle, ParticleMaterial, DEFAULT_STEP_SECONDS};
use std::time::Instant;

fn main() {
    let mut arguments = std::env::args().skip(1);
    let count: usize = arguments
        .next()
        .and_then(|value| value.parse().ok())
        .unwrap_or(12_288);
    let seconds: f32 = arguments
        .next()
        .and_then(|value| value.parse().ok())
        .unwrap_or(12.0);

    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::from_env_or_default());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        force_fallback_adapter: false,
        compatible_surface: None,
    }))
    .expect("no compute-capable graphics adapter");
    let info = adapter.get_info();
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("SIMP Particles GPU benchmark device"),
        required_features: wgpu::Features::empty(),
        required_limits: wgpu::Limits::downlevel_defaults().using_resolution(adapter.limits()),
        memory_hints: wgpu::MemoryHints::Performance,
        trace: wgpu::Trace::Off,
    }))
    .expect("failed to create a GPU device");
    device.on_uncaptured_error(Box::new(|error| {
        eprintln!("GPU validation error: {error}");
        std::process::exit(1);
    }));

    let material = ParticleMaterial::default();
    let particles = pour_pile(count, 0.065, &material, 0.0);
    let mut world = GpuParticleWorld::new(&device, &queue, &particles, &material, &[ground(0.0)]);
    let steps = (seconds / DEFAULT_STEP_SECONDS).round() as u32;
    let report_every = (1.0 / DEFAULT_STEP_SECONDS).round() as u32;

    println!(
        "GPU DEM benchmark: {count} particles at {} Hz on {} ({:?})",
        (1.0 / DEFAULT_STEP_SECONDS).round(),
        info.name,
        info.backend
    );
    let started = Instant::now();
    for step in 1..=steps {
        world.step(DEFAULT_STEP_SECONDS);
        if step % report_every == 0 || step == steps {
            let states = world.read_particles();
            let asleep = world.sleeping_count();
            let contacted = world.contacted_particle_count();
            assert!(world.gravity()[1] < 0.0);
            let diagnostics = diagnostics(&states);
            println!(
                "t={:5.2}s  ke={:9.3} J  vmax={:7.3}  vmean={:7.4}  spinmax={:6.3}  y=[{:6.2}, {:6.2}]  contacted={}  asleep={}",
                step as f32 * DEFAULT_STEP_SECONDS,
                diagnostics.kinetic_energy,
                diagnostics.max_speed,
                diagnostics.mean_speed,
                diagnostics.max_spin_speed,
                diagnostics.min_y,
                diagnostics.max_y,
                contacted,
                asleep
            );
        }
    }
    let wall_time = started.elapsed();
    println!(
        "wall={:.3}s  realtime_factor={:.2}x  steps={}",
        wall_time.as_secs_f32(),
        seconds / wall_time.as_secs_f32(),
        world.steps()
    );
}

struct Diagnostics {
    kinetic_energy: f32,
    max_speed: f32,
    max_spin_speed: f32,
    mean_speed: f32,
    min_y: f32,
    max_y: f32,
}

fn diagnostics(particles: &[Particle]) -> Diagnostics {
    let mut kinetic_energy = 0.0;
    let mut max_speed = 0.0_f32;
    let mut max_spin_speed = 0.0_f32;
    let mut speed_sum = 0.0;
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;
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
    }
    Diagnostics {
        kinetic_energy,
        max_speed,
        max_spin_speed,
        mean_speed: speed_sum / particles.len() as f32,
        min_y,
        max_y,
    }
}
