//! `simp-particles` — a self-contained clump-grain DEM subsystem for SIMP Engine.
//!
//! The CPU path in this crate is always available and has no graphics dependency. Enabling
//! the `gpu` feature adds a wgpu compute backend which evaluates the same contact law on the
//! particle storage buffer. See [`Particle`], [`ParticleMaterial`], [`SpatialGrid`],
//! [`DemSolver`], [`ParticleCollider`], [`ParticleContactBody`], [`ParticleBodyImpulse`] and
//! [`ParticleWorld`]. The CPU path supports oriented boxes, moving/dynamic contact bodies and
//! equal-and-opposite body impulses. The GPU path supports static plane/sphere/AABB/OBB shapes
//! and up to eight moving/dynamic contact bodies, with per-body impulses read back for a
//! rigid-body world.

mod math;

pub mod bond;
pub mod clod;
pub mod clump;
pub mod collision;
pub mod grid;
pub mod material;
pub mod particle;
pub mod solver;
pub mod world;

#[cfg(feature = "gpu")]
pub mod gpu;

pub use bond::{
    bond_links, create_bonds, Bond, BondStiffness, BOND_POISSON_RATIO, BOND_RADIUS_FACTOR,
    INVALID_BOND, MAX_BONDS_PER_PARTICLE,
};
pub use clod::{cohesive_clod, cohesive_clod_with_drop_height, SoilClod};
pub use clump::{clump_seed_for_index, clump_shape, ClumpShape, ClumpSphere};
pub use collision::{
    contact_with, ground, tray_colliders, ObbCollider, ParticleCollider, ParticleContactBody,
    PlaneCollider, SurfaceContact,
};
pub use grid::SpatialGrid;
pub use material::{ParticleMaterial, SoilMaterial, SoilPreset};
pub use particle::Particle;
pub use solver::{DemSolver, ParticleBodyImpulse, STANDARD_GRAVITY};
pub use world::{ParticleDiagnostics, ParticleWorld};

/// Recommended DEM step: 480 Hz resolves the stiff contacts of the default soil material.
pub const DEFAULT_STEP_SECONDS: f32 = 1.0 / 480.0;
/// Upper bound on particle steps in one rendered frame.
pub const DEFAULT_MAX_STEPS_PER_FRAME: u32 = 16;
/// Longest rendered-frame delta fed into the particle accumulator.
pub const DEFAULT_MAX_FRAME_DELTA_SECONDS: f32 = 0.05;

/// Deterministic 32-bit uniform generator used to seed reproducible demo piles.
#[derive(Clone, Copy, Debug)]
pub struct DemoRng(u32);

impl DemoRng {
    pub fn new(seed: u32) -> Self {
        Self(seed)
    }

    pub fn next_u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        self.0
    }

    /// Uniform value in `0..1`.
    pub fn next_f32(&mut self) -> f32 {
        (self.next_u32() >> 8) as f32 / 16_777_216.0
    }
}

/// Builds a reproducible loosely packed cloud of `count` particles above an infinite floor.
///
/// Particles use a square grid with gaps slightly larger than their diameter, a small random
/// jitter and a gentle horizontal kick. They fall as a loose block and collapse into a pile.
pub fn pour_pile(
    count: usize,
    radius: f32,
    material: &ParticleMaterial,
    floor_height: f32,
) -> Vec<Particle> {
    material.validate();
    assert!(
        radius.is_finite() && radius > 0.0,
        "particle radius must be positive"
    );
    if count == 0 {
        return Vec::new();
    }

    let side = (count as f32).cbrt().ceil() as usize;
    let spacing = radius * 2.16;
    let layers = count.div_ceil(side * side);
    let mid = (side.saturating_sub(1)) as f32 * 0.5;
    // Leave a visible drop before the block reaches the floor.
    let base_y = floor_height + 0.3 + radius + (layers.saturating_sub(1)) as f32 * spacing;

    let mut rng = DemoRng::new(1_364_021_298);
    let mut particles = Vec::with_capacity(count);
    let mut index = 0;
    for layer in 0..layers {
        for z in 0..side {
            for x in 0..side {
                if index == count {
                    break;
                }
                let jitter = |rng: &mut DemoRng| (rng.next_f32() - 0.5) * radius * 0.12;
                let position = [
                    (x as f32 - mid) * spacing + jitter(&mut rng),
                    base_y - layer as f32 * spacing + jitter(&mut rng) * 0.2,
                    (z as f32 - mid) * spacing + jitter(&mut rng),
                ];
                let mut particle = Particle::from_material(position, radius, material)
                    .with_clump_seed(clump_seed_for_index(index as u32));
                particle.velocity = [
                    (rng.next_f32() - 0.5) * 0.25,
                    -0.15,
                    (rng.next_f32() - 0.5) * 0.25,
                ];
                particles.push(particle);
                index += 1;
            }
        }
    }
    particles
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::length_squared;

    #[test]
    fn demo_cloud_is_seeded_and_non_overlapping() {
        let material = ParticleMaterial::default();
        let first = pour_pile(500, 0.06, &material, 0.0);
        let second = pour_pile(500, 0.06, &material, 0.0);
        assert_eq!(first.len(), 500);
        assert_eq!(first, second);
        for (i, particle) in first.iter().enumerate() {
            assert!(particle.position[1] > particle.radius + 0.25);
            for other in first.iter().skip(i + 1) {
                let delta = [
                    particle.position[0] - other.position[0],
                    particle.position[1] - other.position[1],
                    particle.position[2] - other.position[2],
                ];
                assert!(length_squared(delta) > (particle.radius + other.radius).powi(2));
            }
        }
    }

    #[test]
    #[ignore = "large CPU regression; run with --release -- --ignored"]
    fn large_cpu_pile_settles_completely() {
        let material = ParticleMaterial::default();
        let particles = pour_pile(3_072, 0.065, &material, 0.0);
        let mut world = ParticleWorld::new(particles, material, vec![ground(0.0)]);
        let steps = (6.0 / DEFAULT_STEP_SECONDS).round() as u32;
        for _ in 0..steps {
            world.step(DEFAULT_STEP_SECONDS);
        }

        assert_eq!(world.solver().sleeping_count(), 3_072);
        assert!(world.diagnostics().max_speed == 0.0);
        assert!(world.max_penetration() < 0.02);
        let diagnostics = world.diagnostics();
        assert!(diagnostics.max_position[1] > 0.4, "the heap collapsed flat");
        assert!(
            diagnostics.min_position[1] > 0.05,
            "a particle sank through the floor"
        );
    }
}
