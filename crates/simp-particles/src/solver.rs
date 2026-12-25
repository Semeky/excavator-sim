//! CPU soft-sphere discrete-element solver.
//!
//! Contacts use a linear normal spring with a restitution-derived dashpot. Tangential motion
//! is opposed by Coulomb friction impulses, applied sequentially after the normal forces have
//! been accumulated. The cap is `mu * J_n`; updating velocities between contacts avoids the
//! over-correction (and energy injection) that independent simultaneous friction can cause
//! inside a dense pile. No per-contact history or dynamic contact map is needed.

use crate::collision::{contact_with, ParticleCollider};
use crate::grid::SpatialGrid;
use crate::material::ParticleMaterial;
use crate::math::{add, dot, length, length_squared, scale, sub, V3, ZERO};
use crate::particle::Particle;

/// Standard gravitational acceleration in m/s².
pub const STANDARD_GRAVITY: V3 = [0.0, -9.81, 0.0];
/// Speed below which a supported particle accumulates sleep time.
pub const DEFAULT_SLEEP_SPEED: f32 = 0.06;
/// How long a particle must stay slow and supported before it freezes.
pub const DEFAULT_SLEEP_TIME: f32 = 0.5;

#[derive(Clone, Copy, Debug)]
struct ContactConstraint {
    first: usize,
    second: Option<usize>,
    /// For pairs this points from `first` to `second`; for solids it points out of the wall.
    normal: V3,
    /// Compressive normal impulse accumulated for this contact during the step.
    normal_impulse: f32,
}

/// Reusable CPU solver for particle/particle and particle/environment contacts.
#[derive(Clone, Debug)]
pub struct DemSolver {
    grid: SpatialGrid,
    forces: Vec<V3>,
    contacts: Vec<ContactConstraint>,
    in_contact: Vec<bool>,
    asleep: Vec<bool>,
    quiet_time: Vec<f32>,
    gravity: V3,
    last_contact_count: usize,
}

impl DemSolver {
    /// Creates the solver and sizes the spatial grid for the given particles.
    pub fn new(particles: &[Particle]) -> Self {
        let cell_size = required_cell_size(particles);
        Self {
            grid: SpatialGrid::new(cell_size, particles.len()),
            forces: vec![ZERO; particles.len()],
            contacts: Vec::new(),
            in_contact: vec![false; particles.len()],
            asleep: vec![false; particles.len()],
            quiet_time: vec![0.0; particles.len()],
            gravity: STANDARD_GRAVITY,
            last_contact_count: 0,
        }
    }

    pub fn gravity(&self) -> V3 {
        self.gravity
    }

    pub fn set_gravity(&mut self, gravity: V3) {
        assert!(
            gravity.iter().all(|component| component.is_finite()),
            "gravity must be finite"
        );
        self.gravity = gravity;
    }

    /// Number of touching particle pairs and particle/solid contacts on the last step.
    pub fn last_contact_count(&self) -> usize {
        self.last_contact_count
    }

    pub fn grid(&self) -> &SpatialGrid {
        &self.grid
    }

    /// Number of particles currently frozen by the sleep heuristic.
    pub fn sleeping_count(&self) -> usize {
        self.asleep.iter().filter(|sleeping| **sleeping).count()
    }

    /// Wakes every sleeping particle, for example after resetting or shaking the pile.
    pub fn wake_all(&mut self) {
        self.asleep.fill(false);
        self.quiet_time.fill(0.0);
    }

    /// Advances positions and velocities by one explicit DEM step.
    pub fn step(
        &mut self,
        particles: &mut [Particle],
        material: &ParticleMaterial,
        colliders: &[ParticleCollider],
        dt: f32,
    ) {
        material.validate();
        assert!(
            dt.is_finite() && dt > 0.0,
            "the DEM time step must be finite and positive"
        );
        if particles.is_empty() {
            self.last_contact_count = 0;
            return;
        }
        if self.asleep.len() != particles.len() {
            self.asleep.resize(particles.len(), false);
            self.quiet_time.resize(particles.len(), 0.0);
            self.in_contact.resize(particles.len(), false);
        }

        let required_cell_size = required_cell_size(particles);
        if required_cell_size > self.grid.cell_size() {
            self.grid = SpatialGrid::new(required_cell_size, particles.len());
        }
        self.grid.rebuild(particles);

        // Fast bodies wake sleeping neighbours. A sleeping particle sees awake particles
        // through the same grid; nothing is removed, so an impact cannot tunnel through.
        let wake_speed = DEFAULT_SLEEP_SPEED * 2.0;
        for index in 0..particles.len() {
            if !self.asleep[index] {
                continue;
            }
            let mut wakes = particles[index].speed() > 1.0e-6;
            if !wakes {
                self.grid.for_each_neighbor(index, |other_index| {
                    if !self.asleep[other_index] && particles[other_index].speed() > wake_speed {
                        wakes = true;
                    }
                });
            }
            if wakes {
                self.asleep[index] = false;
                self.quiet_time[index] = 0.0;
            }
        }

        self.forces.clear();
        self.forces.extend((0..particles.len()).map(|index| {
            if self.asleep[index] {
                ZERO
            } else {
                scale(self.gravity, particles[index].mass)
            }
        }));
        self.contacts.clear();
        self.in_contact.clear();
        self.in_contact.resize(particles.len(), false);

        for index in 0..particles.len() {
            let particle = particles[index];
            self.grid.for_each_neighbor(index, |other_index| {
                // Visit every unordered pair exactly once on the CPU and apply the equal and
                // opposite force immediately. The GPU computes both sides independently.
                if other_index <= index || (self.asleep[index] && self.asleep[other_index]) {
                    return;
                }
                let first_sleeping = self.asleep[index];
                let second_sleeping = self.asleep[other_index];
                let reduced_mass = if first_sleeping || second_sleeping {
                    if first_sleeping {
                        particles[other_index].mass
                    } else {
                        particle.mass
                    }
                } else {
                    particle.mass * particles[other_index].mass
                        / (particle.mass + particles[other_index].mass)
                };
                if let Some((normal, normal_force)) = particle_pair_normal_force(
                    &particle,
                    &particles[other_index],
                    material,
                    reduced_mass,
                ) {
                    if first_sleeping || second_sleeping {
                        // A sleeping neighbour is an immovable support for the awake one.
                        let (awake, support_normal) = if first_sleeping {
                            (other_index, normal)
                        } else {
                            (index, scale(normal, -1.0))
                        };
                        self.forces[awake] =
                            add(self.forces[awake], scale(support_normal, normal_force));
                        self.contacts.push(ContactConstraint {
                            first: awake,
                            second: None,
                            normal: support_normal,
                            normal_impulse: normal_force * dt,
                        });
                        self.in_contact[awake] = true;
                        return;
                    }
                    // `normal` points from index to other_index. The reaction pushes index
                    // backwards and the neighbour forwards.
                    self.forces[index] = add(self.forces[index], scale(normal, -normal_force));
                    self.forces[other_index] =
                        add(self.forces[other_index], scale(normal, normal_force));
                    self.contacts.push(ContactConstraint {
                        first: index,
                        second: Some(other_index),
                        normal,
                        normal_impulse: normal_force * dt,
                    });
                    self.in_contact[index] = true;
                    self.in_contact[other_index] = true;
                }
            });

            if self.asleep[index] {
                continue;
            }
            for collider in colliders {
                if let Some(contact) = contact_with(&particle, collider) {
                    let normal_force = static_normal_force(&particle, &contact, material);
                    self.forces[index] =
                        add(self.forces[index], scale(contact.normal, normal_force));
                    self.contacts.push(ContactConstraint {
                        first: index,
                        second: None,
                        normal: contact.normal,
                        normal_impulse: normal_force * dt,
                    });
                    self.in_contact[index] = true;
                }
            }
        }
        self.last_contact_count = self.contacts.len();

        let air_retention = (-material.linear_drag * dt).exp();
        for (index, (particle, force)) in particles.iter_mut().zip(&self.forces).enumerate() {
            if self.asleep[index] {
                continue;
            }
            let acceleration = scale(*force, particle.mass.recip());
            particle.velocity = scale(
                add(particle.velocity, scale(acceleration, dt)),
                air_retention,
            );
        }

        // Velocity-level Coulomb friction. Projecting one contact at a time is dissipative
        // for any number of simultaneous contacts: every impulse only removes tangential
        // relative velocity and is bounded by the normal impulse from the same step.
        for constraint in &self.contacts {
            let impulse_limit = material.friction * constraint.normal_impulse;
            if impulse_limit <= 0.0 {
                continue;
            }
            let first = particles[constraint.first];
            if let Some(second_index) = constraint.second {
                let second = particles[second_index];
                let relative_velocity = sub(second.velocity, first.velocity);
                let normal_speed = dot(relative_velocity, constraint.normal);
                let tangential = sub(relative_velocity, scale(constraint.normal, normal_speed));
                let tangential_speed = length(tangential);
                if tangential_speed <= 1.0e-6 {
                    continue;
                }
                let inverse_effective_mass = first.mass.recip() + second.mass.recip();
                let magnitude = (tangential_speed / inverse_effective_mass).min(impulse_limit);
                let impulse = scale(tangential, magnitude / tangential_speed);
                particles[constraint.first].velocity =
                    add(first.velocity, scale(impulse, first.mass.recip()));
                particles[second_index].velocity =
                    sub(second.velocity, scale(impulse, second.mass.recip()));
            } else {
                let normal_speed = dot(first.velocity, constraint.normal);
                let tangential = sub(first.velocity, scale(constraint.normal, normal_speed));
                let tangential_speed = length(tangential);
                if tangential_speed <= 1.0e-6 {
                    continue;
                }
                let magnitude = (first.mass * tangential_speed).min(impulse_limit);
                let impulse = scale(tangential, magnitude / tangential_speed);
                particles[constraint.first].velocity =
                    sub(first.velocity, scale(impulse, first.mass.recip()));
            }
        }

        for index in 0..particles.len() {
            if self.asleep[index] {
                continue;
            }
            particles[index].position = add(
                particles[index].position,
                scale(particles[index].velocity, dt),
            );
            if self.asleep[index] {
                continue;
            }
            if self.in_contact[index] && particles[index].speed() < DEFAULT_SLEEP_SPEED {
                self.quiet_time[index] += dt;
                if self.quiet_time[index] >= DEFAULT_SLEEP_TIME {
                    self.asleep[index] = true;
                    self.quiet_time[index] = 0.0;
                    particles[index].velocity = ZERO;
                }
            } else {
                self.quiet_time[index] = 0.0;
            }
        }
    }
}

fn required_cell_size(particles: &[Particle]) -> f32 {
    let max_radius = particles
        .iter()
        .map(|particle| particle.radius)
        .fold(0.0_f32, f32::max);
    (2.0 * max_radius * 1.001).max(0.01)
}

/// Normal force and unit normal (from `i` to `j`) for a touching pair.
fn particle_pair_normal_force(
    i: &Particle,
    j: &Particle,
    material: &ParticleMaterial,
    reduced_mass: f32,
) -> Option<(V3, f32)> {
    let offset = sub(j.position, i.position);
    let combined_radius = i.radius + j.radius;
    let distance_squared = length_squared(offset);
    if distance_squared <= 1.0e-20 || distance_squared >= combined_radius * combined_radius {
        return None;
    }

    let distance = distance_squared.sqrt();
    let normal = scale(offset, distance.recip());
    let penetration = combined_radius - distance;
    let relative_velocity = sub(j.velocity, i.velocity);
    let normal_speed = dot(relative_velocity, normal);
    let normal_force = (material.normal_stiffness * penetration
        - material.normal_damping(reduced_mass) * normal_speed)
        .max(0.0);
    Some((normal, normal_force))
}

fn static_normal_force(
    particle: &Particle,
    contact: &crate::collision::SurfaceContact,
    material: &ParticleMaterial,
) -> f32 {
    let normal_speed = dot(particle.velocity, contact.normal);
    (material.normal_stiffness * contact.penetration
        - material.normal_damping(particle.mass) * normal_speed)
        .max(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::collision::ground;
    use crate::world::ParticleWorld;

    fn sphere(position: V3, radius: f32) -> Particle {
        Particle::from_material(position, radius, &ParticleMaterial::default())
    }

    #[test]
    fn separated_particles_feel_only_gravity() {
        let mut particles = vec![sphere([0.0; 3], 0.05), sphere([1.0, 0.0, 0.0], 0.05)];
        let mut solver = DemSolver::new(&particles);
        let material = ParticleMaterial {
            linear_drag: 0.0,
            ..ParticleMaterial::default()
        };
        let dt = 0.001;
        solver.step(&mut particles, &material, &[], dt);

        for particle in &particles {
            assert!((particle.velocity[1] + 9.81 * dt).abs() < 1.0e-5);
            assert_eq!(particle.velocity[0], 0.0);
        }
        assert_eq!(solver.last_contact_count(), 0);
    }

    #[test]
    fn approaching_particles_exchange_opposite_momentum_and_separate() {
        let material = ParticleMaterial::default();
        let mut particles = vec![
            Particle::new([-0.055, 0.0, 0.0], [0.6, 0.0, 0.0], 0.05, 1.0),
            Particle::new([0.055, 0.0, 0.0], [-0.6, 0.0, 0.0], 0.05, 1.0),
        ];
        let initial_momentum: V3 = add(
            scale(particles[0].velocity, particles[0].mass),
            scale(particles[1].velocity, particles[1].mass),
        );
        let mut solver = DemSolver::new(&particles);
        solver.set_gravity([0.0; 3]);
        for _ in 0..80 {
            solver.step(&mut particles, &material, &[], 1.0 / 480.0);
        }

        let final_momentum: V3 = add(
            scale(particles[0].velocity, particles[0].mass),
            scale(particles[1].velocity, particles[1].mass),
        );
        assert!(length(sub(final_momentum, initial_momentum)) < 1.0e-3);
        assert!(particles[0].velocity[0] < 0.0);
        assert!(particles[1].velocity[0] > 0.0);
        assert!(particles[0].position[0] < particles[1].position[0]);
    }

    #[test]
    fn friction_stops_a_sliding_particle() {
        let material = ParticleMaterial::default();
        let mut world = ParticleWorld::new(
            vec![Particle::new([0.0, 0.05, 0.0], [3.0, 0.0, 0.0], 0.05, 1.0)],
            material,
            vec![ground(0.0)],
        );
        for _ in 0..1_200 {
            world.step(1.0 / 480.0);
        }
        let particle = world.particles()[0];
        assert!(
            particle.velocity[0].abs() < 0.05,
            "vx = {}",
            particle.velocity[0]
        );
        // Coulomb friction predicts a stopping distance of about v^2 / (2 * mu * g) = 1.8 m.
        assert!(
            particle.position[0] > 1.0 && particle.position[0] < 2.0,
            "particle stopped at an unexpected position: {:?}",
            particle.position
        );
        assert!((particle.position[1] - 0.05).abs() < 0.01);
    }
}
