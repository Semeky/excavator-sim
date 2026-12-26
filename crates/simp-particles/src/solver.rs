//! CPU soft-sphere discrete-element solver.
//!
//! Contacts use a linear normal spring with a restitution-derived dashpot. Tangential motion
//! is opposed by Coulomb friction impulses, applied sequentially after the normal forces have
//! been accumulated. The cap is `mu * J_n`; updating velocities between contacts avoids the
//! over-correction (and energy injection) that independent simultaneous friction can cause
//! inside a dense pile. No per-contact history or dynamic contact map is needed.

use crate::collision::{contact_with, ParticleCollider, ParticleContactBody};
use crate::grid::SpatialGrid;
use crate::material::ParticleMaterial;
use crate::math::{add, cross, dot, length, length_squared, matrix_vec, scale, sub, V3, ZERO};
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
    target: ContactTarget,
    /// For pairs this points from `first` to `second`; for solids it points out of the wall.
    normal: V3,
    /// Compressive normal impulse accumulated for this contact during the step.
    normal_impulse: f32,
}

#[derive(Clone, Copy, Debug)]
enum ContactTarget {
    /// A static collider or a sleeping particle treated as an immovable support.
    Static,
    /// Another moving particle.
    Particle(usize),
    /// A rigid body contacted at `point`, with `lever` from its centre of mass.
    Body { index: usize, point: V3, lever: V3 },
}

#[derive(Clone, Copy, Debug)]
struct BodyWork {
    linear_velocity: V3,
    angular_velocity: V3,
    linear_impulse: V3,
    angular_impulse: V3,
    contact_count: u32,
}

/// Impulse applied to a [`ParticleContactBody`] over one DEM step.
///
/// The particle solver returns the opposite impulse on the particle, so applying this value
/// to the rigid body conserves momentum. Angular impulse is expressed around the body's
/// centre of mass in world space.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ParticleBodyImpulse {
    pub linear: V3,
    pub angular: V3,
    pub contact_count: u32,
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
    body_impulses: Vec<ParticleBodyImpulse>,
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
            body_impulses: Vec::new(),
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

    /// Total impulses delivered to each contact body during the last step.
    ///
    /// The slice is aligned with the `bodies` argument of the last step.
    pub fn body_impulses(&self) -> &[ParticleBodyImpulse] {
        &self.body_impulses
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
        self.step_with_bodies(particles, material, colliders, &[], dt);
    }

    /// Advances one explicit DEM step and reports equal-and-opposite impulses for contact
    /// bodies. Static colliders use `colliders`; moving, kinematic and dynamic rigid bodies
    /// use `bodies`.
    pub fn step_with_bodies(
        &mut self,
        particles: &mut [Particle],
        material: &ParticleMaterial,
        colliders: &[ParticleCollider],
        bodies: &[ParticleContactBody],
        dt: f32,
    ) {
        material.validate();
        assert!(
            dt.is_finite() && dt > 0.0,
            "the DEM time step must be finite and positive"
        );
        self.body_impulses.clear();
        self.body_impulses
            .resize(bodies.len(), ParticleBodyImpulse::default());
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

        let mut body_work: Vec<BodyWork> = bodies
            .iter()
            .map(|body| BodyWork {
                linear_velocity: body.linear_velocity,
                angular_velocity: body.angular_velocity,
                linear_impulse: ZERO,
                angular_impulse: ZERO,
                contact_count: 0,
            })
            .collect();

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
            if !wakes {
                for body in bodies {
                    if length_squared(body.linear_velocity) <= 1.0e-12
                        && length_squared(body.angular_velocity) <= 1.0e-12
                    {
                        continue;
                    }
                    let Some(contact) = contact_with(&particles[index], &body.collider) else {
                        continue;
                    };
                    if length_squared(body.point_velocity(contact.point)) > 1.0e-8 {
                        wakes = true;
                        break;
                    }
                }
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
                            target: ContactTarget::Static,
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
                        target: ContactTarget::Particle(other_index),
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
                        target: ContactTarget::Static,
                        normal: contact.normal,
                        normal_impulse: normal_force * dt,
                    });
                    self.in_contact[index] = true;
                }
            }

            for (body_index, body) in bodies.iter().enumerate() {
                let Some(contact) = contact_with(&particle, &body.collider) else {
                    continue;
                };
                let lever = sub(contact.point, body.center_of_mass);
                let body_velocity = body_work_point_velocity(
                    &body_work[body_index],
                    body.center_of_mass,
                    contact.point,
                );
                let normal_speed = dot(sub(particle.velocity, body_velocity), contact.normal);
                let inverse_effective_mass =
                    body.inverse_effective_mass_at(lever, contact.normal) + particle.mass.recip();
                let reduced_mass = inverse_effective_mass.recip();
                let normal_force = (material.normal_stiffness * contact.penetration
                    - material.normal_damping(reduced_mass) * normal_speed)
                    .max(0.0);
                self.forces[index] = add(self.forces[index], scale(contact.normal, normal_force));

                let normal_impulse = normal_force * dt;
                if normal_impulse > 0.0 {
                    let linear_impulse = scale(contact.normal, -normal_impulse);
                    let angular_impulse = cross(lever, linear_impulse);
                    apply_body_impulse(
                        &mut body_work[body_index],
                        body,
                        linear_impulse,
                        angular_impulse,
                    );
                }
                body_work[body_index].contact_count =
                    body_work[body_index].contact_count.saturating_add(1);
                self.contacts.push(ContactConstraint {
                    first: index,
                    target: ContactTarget::Body {
                        index: body_index,
                        point: contact.point,
                        lever,
                    },
                    normal: contact.normal,
                    normal_impulse,
                });
                self.in_contact[index] = true;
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
            match constraint.target {
                ContactTarget::Particle(second_index) => {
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
                }
                ContactTarget::Body {
                    index: body_index,
                    point,
                    lever,
                } => {
                    let body = &bodies[body_index];
                    let body_velocity = body_work_point_velocity(
                        &body_work[body_index],
                        body.center_of_mass,
                        point,
                    );
                    let relative_velocity = sub(first.velocity, body_velocity);
                    let normal_speed = dot(relative_velocity, constraint.normal);
                    let tangential = sub(relative_velocity, scale(constraint.normal, normal_speed));
                    let tangential_speed = length(tangential);
                    if tangential_speed <= 1.0e-6 {
                        continue;
                    }
                    let tangent = scale(tangential, tangential_speed.recip());
                    let inverse_effective_mass =
                        first.mass.recip() + body.inverse_effective_mass_at(lever, tangent);
                    let magnitude = (tangential_speed / inverse_effective_mass).min(impulse_limit);
                    let impulse = scale(tangent, magnitude);
                    particles[constraint.first].velocity =
                        sub(first.velocity, scale(impulse, first.mass.recip()));
                    apply_body_impulse(
                        &mut body_work[body_index],
                        body,
                        impulse,
                        cross(lever, impulse),
                    );
                }
                ContactTarget::Static => {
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

        for (impulse, body) in self.body_impulses.iter_mut().zip(body_work) {
            *impulse = ParticleBodyImpulse {
                linear: body.linear_impulse,
                angular: body.angular_impulse,
                contact_count: body.contact_count,
            };
        }
    }
}

fn body_work_point_velocity(work: &BodyWork, center_of_mass: V3, point: V3) -> V3 {
    add(
        work.linear_velocity,
        cross(work.angular_velocity, sub(point, center_of_mass)),
    )
}

fn apply_body_impulse(
    work: &mut BodyWork,
    body: &ParticleContactBody,
    linear_impulse: V3,
    angular_impulse: V3,
) {
    work.linear_impulse = add(work.linear_impulse, linear_impulse);
    work.angular_impulse = add(work.angular_impulse, angular_impulse);
    work.linear_velocity = add(
        work.linear_velocity,
        scale(linear_impulse, body.inverse_mass),
    );
    work.angular_velocity = add(
        work.angular_velocity,
        matrix_vec(body.inverse_inertia, angular_impulse),
    );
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

    #[test]
    fn kinematic_box_drags_a_particle_and_receives_no_impulse() {
        let material = ParticleMaterial {
            linear_drag: 0.0,
            ..ParticleMaterial::default()
        };
        let halfturn_identity = [0.0, 0.0, 0.0, 1.0];
        let collider = ParticleCollider::obb([0.0; 3], [0.3; 3], halfturn_identity);
        let mut body = ParticleContactBody::kinematic(collider, [2.0, 0.0, 0.0], ZERO);
        let mut world = ParticleWorld::new(
            vec![Particle::new([0.36, 0.0, 0.0], ZERO, 0.05, 1.0)],
            material,
            Vec::new(),
        );
        world.solver_mut().set_gravity(ZERO);

        let dt = 1.0 / 480.0;
        for step in 1..=24 {
            // The game script advances the pose; the solver only uses the supplied velocity
            // for contact response and never integrates a kinematic body itself.
            body.collider = ParticleCollider::obb(
                [2.0 * step as f32 * dt, 0.0, 0.0],
                [0.3; 3],
                [0.0, 0.0, 0.0, 1.0],
            );
            world.step_with_bodies(&[body], 1.0 / 480.0);
        }

        let particle = world.particles()[0];
        assert!(particle.velocity[0] > 0.1, "vx = {}", particle.velocity[0]);
        assert!(particle.position[0] > 0.36);
        let impulse = world.solver().body_impulses()[0];
        assert_eq!(impulse, ParticleBodyImpulse::default());
    }

    #[test]
    fn finite_mass_box_and_particle_exchange_momentum() {
        let material = ParticleMaterial {
            linear_drag: 0.0,
            ..ParticleMaterial::default()
        };
        let collider = ParticleCollider::obb([0.0; 3], [0.2; 3], [0.0, 0.0, 0.0, 1.0]);
        let inverse_inertia = [[18.75, 0.0, 0.0], [0.0, 18.75, 0.0], [0.0, 0.0, 18.75]];
        let mut body =
            ParticleContactBody::dynamic(collider, ZERO, ZERO, ZERO, 0.5, inverse_inertia);
        let mut world = ParticleWorld::new(
            vec![Particle::new([-0.27, 0.0, 0.0], [1.5, 0.0, 0.0], 0.05, 1.0)],
            material,
            Vec::new(),
        );
        world.solver_mut().set_gravity(ZERO);
        let dt = 1.0 / 480.0;

        for _ in 0..30 {
            world.step_with_bodies(&[body], dt);
            let impulse = world.solver().body_impulses()[0];
            body.linear_velocity = add(
                body.linear_velocity,
                scale(impulse.linear, body.inverse_mass),
            );
            body.angular_velocity = add(
                body.angular_velocity,
                matrix_vec(body.inverse_inertia, impulse.angular),
            );
        }

        let particle = world.particles()[0];
        assert!(body.linear_velocity[0] > 0.05, "{:?}", body.linear_velocity);
        assert!(particle.velocity[0] < 1.49, "{:?}", particle.velocity);
        let momentum_after = particle.mass * particle.velocity[0] + 2.0 * body.linear_velocity[0];
        assert!(
            (momentum_after - 1.5).abs() < 1.0e-3,
            "x momentum changed from 1.5 to {momentum_after}"
        );
    }

    #[test]
    fn sliding_contact_applies_friction_and_torque_to_a_dynamic_body() {
        let material = ParticleMaterial {
            linear_drag: 0.0,
            ..ParticleMaterial::default()
        };
        let collider = ParticleCollider::obb([0.0; 3], [0.5, 0.1, 0.5], [0.0, 0.0, 0.0, 1.0]);
        let mut body = ParticleContactBody::dynamic(
            collider,
            ZERO,
            ZERO,
            ZERO,
            0.1,
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        );
        let mut world = ParticleWorld::new(
            vec![Particle::new([0.0, 0.14, 0.0], [1.0, 0.0, 0.0], 0.05, 1.0)],
            material,
            Vec::new(),
        );
        world.solver_mut().set_gravity(ZERO);
        let dt = 1.0 / 480.0;

        for _ in 0..6 {
            world.step_with_bodies(&[body], dt);
            let impulse = world.solver().body_impulses()[0];
            body.linear_velocity = add(
                body.linear_velocity,
                scale(impulse.linear, body.inverse_mass),
            );
            body.angular_velocity = add(
                body.angular_velocity,
                matrix_vec(body.inverse_inertia, impulse.angular),
            );
        }

        let particle = world.particles()[0];
        assert!(particle.velocity[0] < 1.0);
        assert!(body.linear_velocity[0] > 0.0);
        assert!(
            body.angular_velocity[2] < 0.0,
            "friction on the top face should spin the body about -Z: {:?}",
            body.angular_velocity
        );
    }

    #[test]
    fn particle_slides_down_a_tilted_kinematic_box_when_gravity_beats_friction() {
        let material = ParticleMaterial::default();
        let angle: f32 = 30.0_f32.to_radians();
        let rotation = [0.0, 0.0, (angle * 0.5).sin(), (angle * 0.5).cos()];
        let floor = ParticleContactBody::kinematic(
            ParticleCollider::obb([0.0; 3], [2.0, 0.1, 2.0], rotation),
            ZERO,
            ZERO,
        );
        let local_center = crate::math::rotate_vector(rotation, [0.0, 0.14, 0.0]);
        let mut world = ParticleWorld::new(
            vec![Particle::from_material(local_center, 0.05, &material)],
            material,
            Vec::new(),
        );

        for _ in 0..480 {
            world.step_with_bodies(&[floor], 1.0 / 480.0);
        }

        let particle = world.particles()[0];
        let local = crate::math::rotate_vector_inverse(
            rotation,
            [
                particle.position[0],
                particle.position[1],
                particle.position[2],
            ],
        );
        eprintln!(
            "tilted slide: local={local:?}, velocity={:?}, asleep={}",
            particle.velocity,
            world.solver().sleeping_count()
        );
        assert!(
            local[0] < -0.05,
            "particle did not slide downhill: local={local:?}"
        );
    }
}
