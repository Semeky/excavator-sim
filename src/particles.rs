//! Particle demo: a heap of soil grains on an open floor, with CPU and GPU backends.

use crate::editor::SimulationConfig;
use crate::math::{Quat, Vec3};
use crate::scene::RenderBox;
use simp_particles::gpu::GpuParticleWorld;
use simp_particles::{
    cohesive_clod_with_drop_height, ground, Particle, ParticleWorld, DEFAULT_STEP_SECONDS,
};

/// Grains in the default GPU bonded clod. A single 12k-particle clod is twelve times heavier
/// at the same grain size and impact speed: its brittle fragments are thrown across the whole
/// floor instead of forming a heap. A 2048-grain clod is the same physical scale as the
/// 1024-grain CPU clod, so both backends show the same bonded-soil behaviour.
pub const GPU_PARTICLE_COUNT: usize = 2_048;
/// Legacy default size of a CPU bonded pile, kept for benchmarks and CPU-oriented defaults.
/// The interactive editor always builds the CPU backend from its staged particle count.
#[allow(dead_code)]
pub const CPU_PARTICLE_COUNT: usize = 1_024;
pub const PARTICLE_RADIUS: f32 = 0.065;
pub const GROUND_HALF_EXTENTS: Vec3 = Vec3::new(12.0, 0.22, 12.0);
pub const GROUND_ALBEDO_SRGB: [u8; 3] = [0x46, 0x42, 0x3B];

/// One frame of particle render input.
pub enum ParticleRenderSource<'a> {
    /// CPU particles uploaded to a renderer-owned storage buffer.
    Cpu(&'a [Particle]),
    /// Buffer already filled by the GPU DEM compute path.
    Gpu {
        buffer: &'a wgpu::Buffer,
        count: u32,
    },
}

enum Backend {
    Cpu(Box<ParticleWorld>),
    Gpu(Box<GpuParticleWorld>),
}

/// Owns the live particle simulation and the static geometry drawn alongside it.
pub struct ParticleDemo {
    backend: Backend,
    particle_count: usize,
    ground: [RenderBox; 1],
}

impl ParticleDemo {
    /// Builds the CPU bonded clod from the editor configuration.
    ///
    /// The configuration is sanitized first, so out-of-range counts, non-finite heights and
    /// invalid materials can never reach an assertion in the particle crate.
    pub fn cpu(config: SimulationConfig) -> Self {
        let config = config.sanitized();
        let clod = cohesive_clod_with_drop_height(
            config.particle_count,
            PARTICLE_RADIUS,
            &config.material,
            0.0,
            config.drop_height,
        );
        let particle_count = clod.particles.len();
        let world = ParticleWorld::new_with_bonds(
            clod.particles,
            clod.bonds,
            config.material,
            vec![ground(0.0)],
        );
        Self::from_backend(Backend::Cpu(Box::new(world)), particle_count)
    }

    /// Builds the GPU bonded clod from the editor configuration, uploading particles, bonds
    /// and one floor. Buffer sizes follow the configured count; the renderer grows its own
    /// storage buffers as well.
    pub fn gpu(device: &wgpu::Device, queue: &wgpu::Queue, config: SimulationConfig) -> Self {
        let config = config.sanitized();
        let clod = cohesive_clod_with_drop_height(
            config.particle_count,
            PARTICLE_RADIUS,
            &config.material,
            0.0,
            config.drop_height,
        );
        let particle_count = clod.particles.len();
        let world = GpuParticleWorld::new_with_bonds(
            device,
            queue,
            &clod.particles,
            &clod.bonds,
            &config.material,
            &[ground(0.0)],
        );
        Self::from_backend(Backend::Gpu(Box::new(world)), particle_count)
    }

    fn from_backend(backend: Backend, particle_count: usize) -> Self {
        Self {
            backend,
            particle_count,
            ground: [RenderBox {
                center: Vec3::new(0.0, -GROUND_HALF_EXTENTS.y, 0.0),
                orientation: Quat::IDENTITY,
                half_extents: GROUND_HALF_EXTENTS,
                albedo_srgb: GROUND_ALBEDO_SRGB,
            }],
        }
    }

    pub fn step(&mut self, dt: f32) {
        debug_assert!((dt - DEFAULT_STEP_SECONDS).abs() < 1.0e-7);
        match &mut self.backend {
            Backend::Cpu(world) => world.step(dt),
            Backend::Gpu(world) => world.step(dt),
        }
    }

    pub fn particle_count(&self) -> usize {
        self.particle_count
    }

    pub fn render_source(&self) -> ParticleRenderSource<'_> {
        match &self.backend {
            Backend::Cpu(world) => ParticleRenderSource::Cpu(world.particles()),
            Backend::Gpu(world) => ParticleRenderSource::Gpu {
                buffer: world.particle_buffer(),
                count: world.particle_count() as u32,
            },
        }
    }

    pub fn render_boxes(&self) -> &[RenderBox] {
        &self.ground
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::editor::{
        EditorState, MAX_DROP_HEIGHT, MAX_PARTICLE_COUNT, MIN_DROP_HEIGHT, MIN_PARTICLE_COUNT,
    };
    use simp_particles::ParticleMaterial;

    #[test]
    fn default_gpu_count_matches_the_editor_start_state() {
        assert_eq!(GPU_PARTICLE_COUNT, crate::editor::DEFAULT_PARTICLE_COUNT);
        assert_eq!(EditorState::default().particle_count(), GPU_PARTICLE_COUNT);
        assert_eq!(EditorState::default().drop_height(), 2.0);
    }

    #[test]
    fn cpu_demo_uses_the_configured_count_material_and_drop_height() {
        let state = EditorState::default();
        let demo = ParticleDemo::cpu(state.config());
        assert_eq!(demo.particle_count(), GPU_PARTICLE_COUNT);
        assert_eq!(demo.render_boxes().len(), 1);
        let ground = demo.render_boxes()[0];
        assert!((ground.center.y + ground.half_extents.y).abs() < 1.0e-6);
        match demo.render_source() {
            ParticleRenderSource::Cpu(particles) => {
                assert_eq!(particles.len(), GPU_PARTICLE_COUNT);
                assert!(particles
                    .iter()
                    .all(|particle| particle.position[1] > PARTICLE_RADIUS));
                let lowest_surface = particles
                    .iter()
                    .map(|particle| particle.position[1] - particle.radius)
                    .fold(f32::INFINITY, f32::min);
                assert!(
                    (lowest_surface - 2.0).abs() < 1.0e-4,
                    "default clod should start 2.0 m above the floor, got {lowest_surface}"
                );
                // The density of the configured material is baked into each grain's mass.
                let expected_mass = ParticleMaterial::DRY_SOIL.mass_for_radius(PARTICLE_RADIUS);
                assert!(particles
                    .iter()
                    .all(|particle| (particle.mass - expected_mass).abs() < 1.0e-4));
            }
            ParticleRenderSource::Gpu { .. } => panic!("CPU demo returned a GPU source"),
        }
    }

    #[test]
    fn cpu_demo_follows_editor_edits_for_count_material_and_height() {
        let mut state = EditorState::default();
        for _ in 0..8 {
            state.adjust_particle_count(-1, false); // 2048 -> 0? clamped at 256
        }
        assert_eq!(state.particle_count(), MIN_PARTICLE_COUNT);
        let mut config = state.config();
        config.drop_height = MAX_DROP_HEIGHT;
        config.material.density = 2_000.0;
        config.material.static_friction = 0.80;
        config.material.cohesion = 500.0;
        config.material.bond_modulus = 1_000_000.0;
        config.material.bond_compressive_strength = 100_000.0;
        assert!(config.is_valid());

        let demo = ParticleDemo::cpu(config);
        assert_eq!(demo.particle_count(), MIN_PARTICLE_COUNT);
        match demo.render_source() {
            ParticleRenderSource::Cpu(particles) => {
                assert_eq!(particles.len(), MIN_PARTICLE_COUNT);
                let lowest_surface = particles
                    .iter()
                    .map(|particle| particle.position[1] - particle.radius)
                    .fold(f32::INFINITY, f32::min);
                assert!(
                    (lowest_surface - MAX_DROP_HEIGHT).abs() < 1.0e-4,
                    "custom drop height was not applied: {lowest_surface}"
                );
                let expected_mass = config.material.mass_for_radius(PARTICLE_RADIUS);
                assert!(particles
                    .iter()
                    .all(|particle| (particle.mass - expected_mass).abs() < 1.0e-4));
            }
            ParticleRenderSource::Gpu { .. } => panic!("CPU demo returned a GPU source"),
        }
    }

    #[test]
    fn lowest_configurable_drop_height_places_the_clod_near_the_floor() {
        let mut state = EditorState::default();
        for _ in 0..100 {
            state.adjust_drop_height(-1, true);
        }
        assert_eq!(state.drop_height(), MIN_DROP_HEIGHT);
        let demo = ParticleDemo::cpu(state.config());
        match demo.render_source() {
            ParticleRenderSource::Cpu(particles) => {
                let lowest_surface = particles
                    .iter()
                    .map(|particle| particle.position[1] - particle.radius)
                    .fold(f32::INFINITY, f32::min);
                assert!((lowest_surface - MIN_DROP_HEIGHT).abs() < 1.0e-4);
                assert!(particles
                    .iter()
                    .all(|particle| particle.position[1] > particle.radius));
            }
            ParticleRenderSource::Gpu { .. } => panic!("CPU demo returned a GPU source"),
        }
    }

    #[test]
    fn cpu_demo_sanitizes_an_out_of_range_config_instead_of_panicking() {
        let config = SimulationConfig {
            particle_count: 1,
            drop_height: f32::NAN,
            material: ParticleMaterial {
                density: f32::NAN,
                dynamic_friction: 5.0,
                ..ParticleMaterial::DRY_SOIL
            },
        };
        assert!(!config.is_valid());
        let demo = ParticleDemo::cpu(config);
        assert_eq!(demo.particle_count(), MIN_PARTICLE_COUNT);
        assert_eq!(MAX_PARTICLE_COUNT, 8_192);
        match demo.render_source() {
            ParticleRenderSource::Cpu(particles) => {
                assert_eq!(particles.len(), MIN_PARTICLE_COUNT);
                let lowest_surface = particles
                    .iter()
                    .map(|particle| particle.position[1] - particle.radius)
                    .fold(f32::INFINITY, f32::min);
                assert!((lowest_surface - 2.0).abs() < 1.0e-4);
            }
            ParticleRenderSource::Gpu { .. } => panic!("CPU demo returned a GPU source"),
        }
    }
}
