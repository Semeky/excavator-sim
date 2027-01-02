//! A CPU particle world: particles, material, static colliders and a reusable DEM solver.

use crate::bond::Bond;
use crate::collision::{contact_with, ParticleCollider, ParticleContactBody};
use crate::material::ParticleMaterial;
use crate::math::length_squared;
use crate::particle::Particle;
use crate::solver::DemSolver;

/// Summary values useful for tests, logging and deciding whether a pile has settled.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ParticleDiagnostics {
    pub count: usize,
    pub kinetic_energy: f32,
    pub potential_energy: f32,
    pub max_speed: f32,
    pub mean_speed: f32,
    pub min_position: [f32; 3],
    pub max_position: [f32; 3],
}

/// Complete CPU simulation state for one granular material.
pub struct ParticleWorld {
    particles: Vec<Particle>,
    material: ParticleMaterial,
    colliders: Vec<ParticleCollider>,
    solver: DemSolver,
}

impl ParticleWorld {
    pub fn new(
        particles: Vec<Particle>,
        material: ParticleMaterial,
        colliders: Vec<ParticleCollider>,
    ) -> Self {
        Self::new_with_bonds(particles, Vec::new(), material, colliders)
    }

    /// Creates a world whose particles start connected by intact cohesive bonds.
    ///
    /// The rest pose of every bond is taken from the supplied particles. Use
    /// [`crate::cohesive_clod`] to build an irregular bonded soil volume, or
    /// [`crate::create_bonds`] to connect an arbitrary packing.
    pub fn new_with_bonds(
        particles: Vec<Particle>,
        bonds: Vec<Bond>,
        material: ParticleMaterial,
        colliders: Vec<ParticleCollider>,
    ) -> Self {
        material.validate();
        for particle in &particles {
            assert!(
                particle
                    .position
                    .iter()
                    .all(|component| component.is_finite()),
                "particle position must be finite"
            );
            assert!(
                particle.speed().is_finite(),
                "particle velocity must be finite"
            );
        }
        let solver = DemSolver::new_with_bonds(&particles, bonds);
        Self {
            particles,
            material,
            colliders,
            solver,
        }
    }

    /// Adds fresh grains without discarding existing contacts, bonds or sleeping state.
    pub fn append_particles(&mut self, grains: &[Particle]) {
        assert!(grains.iter().all(|p| p.mass.is_finite()
            && p.mass > 0.0
            && p.radius.is_finite()
            && p.radius > 0.0
            && p.position.iter().chain(&p.velocity).all(|v| v.is_finite())));
        self.particles.extend_from_slice(grains);
    }

    pub fn particles(&self) -> &[Particle] {
        &self.particles
    }

    pub fn particles_mut(&mut self) -> &mut [Particle] {
        &mut self.particles
    }

    pub fn material(&self) -> &ParticleMaterial {
        &self.material
    }

    pub fn set_material(&mut self, material: ParticleMaterial) {
        material.validate();
        self.material = material;
    }

    pub fn colliders(&self) -> &[ParticleCollider] {
        &self.colliders
    }

    pub fn colliders_mut(&mut self) -> &mut Vec<ParticleCollider> {
        &mut self.colliders
    }

    pub fn solver(&self) -> &DemSolver {
        &self.solver
    }

    pub fn solver_mut(&mut self) -> &mut DemSolver {
        &mut self.solver
    }

    /// Static rest geometry of the cohesive bond network (empty for a loose pile).
    pub fn bonds(&self) -> &[Bond] {
        self.solver.bonds()
    }

    pub fn active_bond_count(&self) -> usize {
        self.solver.active_bond_count()
    }

    pub fn broken_bond_count(&self) -> usize {
        self.solver.broken_bond_count()
    }

    /// Advances the simulation by one fixed DEM step.
    pub fn step(&mut self, dt: f32) {
        self.solver
            .step(&mut self.particles, &self.material, &self.colliders, dt);
    }

    /// Advances one step with static colliders plus moving or dynamic contact bodies.
    ///
    /// Per-body reactions from this step are available through
    /// [`crate::DemSolver::body_impulses`].
    pub fn step_with_bodies(&mut self, bodies: &[ParticleContactBody], dt: f32) {
        self.solver.step_with_bodies(
            &mut self.particles,
            &self.material,
            &self.colliders,
            bodies,
            dt,
        );
    }

    pub fn diagnostics(&self) -> ParticleDiagnostics {
        let mut min_position = [f32::INFINITY; 3];
        let mut max_position = [f32::NEG_INFINITY; 3];
        let mut kinetic_energy = 0.0;
        let mut potential_energy = 0.0;
        let mut max_speed = 0.0_f32;
        let mut speed_sum = 0.0;
        let gravity = self.solver.gravity();

        for particle in &self.particles {
            kinetic_energy += particle.kinetic_energy();
            potential_energy -= particle.mass
                * (gravity[0] * particle.position[0]
                    + gravity[1] * particle.position[1]
                    + gravity[2] * particle.position[2]);
            let speed = particle.speed();
            max_speed = max_speed.max(speed);
            speed_sum += speed;
            for axis in 0..3 {
                min_position[axis] = min_position[axis].min(particle.position[axis]);
                max_position[axis] = max_position[axis].max(particle.position[axis]);
            }
        }

        ParticleDiagnostics {
            count: self.particles.len(),
            kinetic_energy,
            potential_energy,
            max_speed,
            mean_speed: if self.particles.is_empty() {
                0.0
            } else {
                speed_sum / self.particles.len() as f32
            },
            min_position,
            max_position,
        }
    }

    /// Largest current overlap between a particle and another particle or a static collider.
    pub fn max_penetration(&self) -> f32 {
        let mut max_penetration = 0.0_f32;
        for (index, particle) in self.particles.iter().enumerate() {
            for (other_index, other) in self.particles.iter().enumerate() {
                if other_index == index {
                    continue;
                }
                let combined = particle.radius + other.radius;
                let distance_squared = length_squared([
                    other.position[0] - particle.position[0],
                    other.position[1] - particle.position[1],
                    other.position[2] - particle.position[2],
                ]);
                if distance_squared < combined * combined {
                    max_penetration = max_penetration.max(combined - distance_squared.sqrt());
                }
            }
            for collider in &self.colliders {
                if let Some(contact) = contact_with(particle, collider) {
                    max_penetration = max_penetration.max(contact.penetration);
                }
            }
        }
        max_penetration
    }
}
