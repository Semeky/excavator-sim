//! Particle demo: a heap of soil grains on an open floor, with CPU and GPU backends.

use crate::math::{Quat, Vec3};
use crate::scene::RenderBox;
use simp_particles::gpu::GpuParticleWorld;
use simp_particles::{
    cohesive_clod, ground, Particle, ParticleMaterial, ParticleWorld, DEFAULT_STEP_SECONDS,
};

/// Grains in the GPU bonded clod. A single 12k-particle clod is twelve times heavier at
/// the same grain size and impact speed: its brittle fragments are thrown across the whole
/// floor instead of forming a heap. A 2048-grain clod is the same physical scale as the
/// 1024-grain CPU clod, so both backends show the same bonded-soil behaviour.
pub const GPU_PARTICLE_COUNT: usize = 2_048;
/// A lighter pile keeps the interactive CPU comparison responsive.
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
    /// Builds the CPU pile. One thousand grains fit a real-time CPU demo.
    pub fn cpu() -> Self {
        let material = ParticleMaterial::default();
        let clod = cohesive_clod(CPU_PARTICLE_COUNT, PARTICLE_RADIUS, &material, 0.0);
        let world =
            ParticleWorld::new_with_bonds(clod.particles, clod.bonds, material, vec![ground(0.0)]);
        Self::from_backend(Backend::Cpu(Box::new(world)), CPU_PARTICLE_COUNT)
    }

    /// Builds the GPU bonded clod, uploading its particles and bond network plus one floor.
    pub fn gpu(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let material = ParticleMaterial::default();
        let clod = cohesive_clod(GPU_PARTICLE_COUNT, PARTICLE_RADIUS, &material, 0.0);
        let world = GpuParticleWorld::new_with_bonds(
            device,
            queue,
            &clod.particles,
            &clod.bonds,
            &material,
            &[ground(0.0)],
        );
        Self::from_backend(Backend::Gpu(Box::new(world)), GPU_PARTICLE_COUNT)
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

    #[test]
    fn cpu_demo_has_a_thousand_grains_and_ground_aligned_with_y_zero() {
        let demo = ParticleDemo::cpu();
        assert_eq!(demo.particle_count(), CPU_PARTICLE_COUNT);
        assert_eq!(demo.render_boxes().len(), 1);
        let ground = demo.render_boxes()[0];
        assert!((ground.center.y + ground.half_extents.y).abs() < 1.0e-6);
        match demo.render_source() {
            ParticleRenderSource::Cpu(particles) => {
                assert_eq!(particles.len(), CPU_PARTICLE_COUNT);
                assert!(particles
                    .iter()
                    .all(|particle| particle.position[1] > PARTICLE_RADIUS));
            }
            ParticleRenderSource::Gpu { .. } => panic!("CPU demo returned a GPU source"),
        }
    }
}
