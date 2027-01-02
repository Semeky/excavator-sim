//! CPU clump-grain discrete-element solver using a spherical contact proxy.
//!
//! Contacts use a linear normal spring with a restitution-derived dashpot. Tangential motion
//! is opposed by Coulomb friction impulses, applied sequentially after the normal forces have
//! been accumulated. The cap is `mu * J_n`; updating velocities between contacts avoids the
//! over-correction (and energy injection) that independent simultaneous friction can cause
//! inside a dense pile. No per-contact history or dynamic contact map is needed.

use crate::bond::{bond_links, Bond, BondStiffness, INVALID_BOND, MAX_BONDS_PER_PARTICLE};
use crate::collision::{contact_with, ParticleCollider, ParticleContactBody};
use crate::grid::SpatialGrid;
use crate::material::ParticleMaterial;
use crate::math::{
    add, cross, dot, length, length_squared, matrix_vec, quat_conj, quat_log, quat_mul,
    rotate_vector, rotate_vector_inverse, scale, sub, V3, ZERO,
};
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
    /// Lever arm from the first particle's centre to the shared contact point.
    first_lever: V3,
    /// Compressive normal impulse accumulated for this contact during the step.
    normal_impulse: f32,
}

#[derive(Clone, Copy, Debug)]
enum ContactTarget {
    /// A static collider or a sleeping particle treated as an immovable support.
    Static,
    /// Another moving particle.
    Particle { index: usize, lever: V3 },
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
    bond_torques: Vec<V3>,
    contacts: Vec<ContactConstraint>,
    in_contact: Vec<bool>,
    asleep: Vec<bool>,
    quiet_time: Vec<f32>,
    body_impulses: Vec<ParticleBodyImpulse>,
    bonds: Vec<Bond>,
    bond_alive: Vec<bool>,
    bond_links: Vec<u32>,
    bond_broken_pending: Vec<u32>,
    gravity: V3,
    last_contact_count: usize,
}

impl DemSolver {
    /// Creates the solver and sizes the spatial grid for the given particles.
    pub fn new(particles: &[Particle]) -> Self {
        Self::new_with_bonds(particles, Vec::new())
    }

    /// Creates the solver with a set of initially intact cohesive bonds.
    ///
    /// Bond rest geometry is interpreted in the particles' current poses. Passing an empty
    /// list (or using [`Self::new`]) yields the original cohesion-only granular solver.
    pub fn new_with_bonds(particles: &[Particle], bonds: Vec<Bond>) -> Self {
        let cell_size = required_cell_size(particles);
        let links = bond_links(particles.len(), &bonds);
        let alive = vec![true; bonds.len()];
        Self {
            grid: SpatialGrid::new(cell_size, particles.len()),
            forces: vec![ZERO; particles.len()],
            bond_torques: vec![ZERO; particles.len()],
            contacts: Vec::new(),
            in_contact: vec![false; particles.len()],
            asleep: vec![false; particles.len()],
            quiet_time: vec![0.0; particles.len()],
            body_impulses: Vec::new(),
            bonds,
            bond_alive: alive,
            bond_links: links,
            bond_broken_pending: Vec::new(),
            gravity: STANDARD_GRAVITY,
            last_contact_count: 0,
        }
    }

    /// Static rest geometry of every bond, including bonds that have already broken.
    pub fn bonds(&self) -> &[Bond] {
        &self.bonds
    }

    /// Whether bond `index` is still intact.
    pub fn bond_is_active(&self, index: usize) -> bool {
        self.bond_alive.get(index).copied().unwrap_or(false)
    }

    /// Number of intact cohesive bonds.
    pub fn active_bond_count(&self) -> usize {
        self.bond_alive.iter().filter(|alive| **alive).count()
    }

    /// Number of bonds that have failed since the solver was created.
    pub fn broken_bond_count(&self) -> usize {
        self.bond_alive.len() - self.active_bond_count()
    }

    fn has_active_bond(&self, particle_index: usize) -> bool {
        let base = particle_index * MAX_BONDS_PER_PARTICLE;
        for slot in 0..MAX_BONDS_PER_PARTICLE {
            let Some(&link) = self.bond_links.get(base + slot) else {
                return false;
            };
            if link != INVALID_BOND && self.bond_alive[link as usize] {
                return true;
            }
        }
        false
    }

    fn bond_neighbours_quiet(&self, particle_index: usize) -> bool {
        for slot in 0..MAX_BONDS_PER_PARTICLE {
            let Some(&link) = self
                .bond_links
                .get(particle_index * MAX_BONDS_PER_PARTICLE + slot)
            else {
                return false;
            };
            if link == INVALID_BOND || !self.bond_alive[link as usize] {
                continue;
            }
            let bond = self.bonds[link as usize];
            let other = if bond.owner as usize == particle_index {
                bond.other as usize
            } else {
                bond.owner as usize
            };
            if !self.asleep[other] && self.quiet_time[other] < DEFAULT_SLEEP_TIME {
                return false;
            }
        }
        true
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
        let mut woken = Vec::new();
        for index in 0..particles.len() {
            if !self.asleep[index] {
                continue;
            }
            let mut wakes =
                particles[index].speed() > 1.0e-6 || particles[index].angular_speed() > 1.0e-6;
            if !wakes {
                self.grid.for_each_neighbor(index, |other_index| {
                    if !self.asleep[other_index]
                        && (particles[other_index].speed() > wake_speed
                            || particles[other_index].angular_speed()
                                * particles[other_index].radius
                                > wake_speed)
                    {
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
                woken.push(index);
            }
        }
        // A bonded clump is one mechanical body: waking one of its grains wakes every
        // grain connected to it through intact bonds, so no bond ever pulls on a
        // sleeping endpoint treated as an immovable support.
        while let Some(index) = woken.pop() {
            for slot in 0..MAX_BONDS_PER_PARTICLE {
                let Some(&link) = self.bond_links.get(index * MAX_BONDS_PER_PARTICLE + slot) else {
                    break;
                };
                if link == INVALID_BOND || !self.bond_alive[link as usize] {
                    continue;
                }
                let bond = self.bonds[link as usize];
                let other = if bond.owner as usize == index {
                    bond.other as usize
                } else {
                    bond.owner as usize
                };
                if self.asleep[other] {
                    self.asleep[other] = false;
                    self.quiet_time[other] = 0.0;
                    woken.push(other);
                }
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
        self.bond_torques.clear();
        self.bond_torques.resize(particles.len(), ZERO);
        self.bond_broken_pending.clear();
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
                if let Some((normal, normal_force, penetration)) = particle_pair_normal_force(
                    &particle,
                    &particles[other_index],
                    material,
                    reduced_mass,
                    dt,
                ) {
                    // Adhesion supplies tensile traction without removing the compressive friction load.
                    let normal_impulse = (normal_force
                        + material
                            .cohesion_force(particle.radius.min(particles[other_index].radius)))
                    .max(0.0)
                        * dt;
                    if first_sleeping || second_sleeping {
                        // A sleeping neighbour is an immovable support for the awake one.
                        let (awake, support_normal) = if first_sleeping {
                            (other_index, normal)
                        } else {
                            (index, scale(normal, -1.0))
                        };
                        self.forces[awake] =
                            add(self.forces[awake], scale(support_normal, normal_force));
                        let awake_radius = particles[awake].radius;
                        self.contacts.push(ContactConstraint {
                            first: awake,
                            target: ContactTarget::Static,
                            normal: support_normal,
                            first_lever: scale(support_normal, -(awake_radius - 0.5 * penetration)),
                            normal_impulse,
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
                        target: ContactTarget::Particle {
                            index: other_index,
                            lever: scale(
                                normal,
                                -(particles[other_index].radius - 0.5 * penetration),
                            ),
                        },
                        normal,
                        first_lever: scale(normal, particle.radius - 0.5 * penetration),
                        normal_impulse,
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
                    let normal_force = static_normal_force(&particle, &contact, material, dt);
                    self.forces[index] =
                        add(self.forces[index], scale(contact.normal, normal_force));
                    self.contacts.push(ContactConstraint {
                        first: index,
                        target: ContactTarget::Static,
                        normal: contact.normal,
                        first_lever: sub(contact.point, particle.position),
                        normal_impulse: normal_force.max(0.0) * dt,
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
                let normal_force =
                    material.contact_force(contact.penetration, normal_speed, reduced_mass, dt);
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
                    first_lever: sub(contact.point, particle.position),
                    normal_impulse,
                });
                self.in_contact[index] = true;
            }
        }
        self.last_contact_count = self.contacts.len();
        self.accumulate_bond_forces(particles, material);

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
            let angular_acceleration = scale(self.bond_torques[index], particle.inverse_inertia());
            particle.angular_velocity = scale(
                add(particle.angular_velocity, scale(angular_acceleration, dt)),
                air_retention,
            );
        }

        // Velocity-level Coulomb friction. The static limit holds a sticking contact; once
        // stopping it would need more than `mu_s * J_n`, the dynamic limit `mu_d * J_n` is
        // used instead. Contact velocities include particle spin, so sliding spins grains up.
        for constraint in &self.contacts {
            let static_limit = material.static_friction * constraint.normal_impulse;
            let dynamic_limit = material.dynamic_friction * constraint.normal_impulse;
            if static_limit <= 0.0 || dynamic_limit <= 0.0 {
                continue;
            }
            let first = particles[constraint.first];
            match constraint.target {
                ContactTarget::Particle {
                    index: second_index,
                    lever: second_lever,
                } => {
                    let second = particles[second_index];
                    let first_contact_velocity = first.contact_velocity(constraint.first_lever);
                    let second_contact_velocity = second.contact_velocity(second_lever);
                    let relative_velocity = sub(second_contact_velocity, first_contact_velocity);
                    let normal_speed = dot(relative_velocity, constraint.normal);
                    let tangential = sub(relative_velocity, scale(constraint.normal, normal_speed));
                    let tangential_speed = length(tangential);
                    if tangential_speed <= 1.0e-6 {
                        continue;
                    }
                    let tangent = scale(tangential, tangential_speed.recip());
                    let inverse_effective_mass = first.mass.recip()
                        + second.mass.recip()
                        + rotational_inverse_mass(&first, constraint.first_lever, tangent)
                        + rotational_inverse_mass(&second, second_lever, tangent);
                    let stopping_impulse = tangential_speed / inverse_effective_mass;
                    let magnitude = if stopping_impulse <= static_limit {
                        stopping_impulse
                    } else {
                        dynamic_limit
                    };
                    let impulse = scale(tangent, magnitude);
                    apply_particle_impulse(
                        &mut particles[constraint.first],
                        constraint.first_lever,
                        impulse,
                    );
                    apply_particle_impulse(
                        &mut particles[second_index],
                        second_lever,
                        scale(impulse, -1.0),
                    );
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
                    let particle_contact_velocity = first.contact_velocity(constraint.first_lever);
                    let relative_velocity = sub(particle_contact_velocity, body_velocity);
                    let normal_speed = dot(relative_velocity, constraint.normal);
                    let tangential = sub(relative_velocity, scale(constraint.normal, normal_speed));
                    let tangential_speed = length(tangential);
                    if tangential_speed <= 1.0e-6 {
                        continue;
                    }
                    let tangent = scale(tangential, tangential_speed.recip());
                    let inverse_effective_mass = first.mass.recip()
                        + rotational_inverse_mass(&first, constraint.first_lever, tangent)
                        + body.inverse_effective_mass_at(lever, tangent);
                    let stopping_impulse = tangential_speed / inverse_effective_mass;
                    let magnitude = if stopping_impulse <= static_limit {
                        stopping_impulse
                    } else {
                        dynamic_limit
                    };
                    let impulse = scale(tangent, magnitude);
                    apply_particle_impulse(
                        &mut particles[constraint.first],
                        constraint.first_lever,
                        scale(impulse, -1.0),
                    );
                    apply_body_impulse(
                        &mut body_work[body_index],
                        body,
                        impulse,
                        cross(lever, impulse),
                    );
                }
                ContactTarget::Static => {
                    let contact_velocity = first.contact_velocity(constraint.first_lever);
                    let normal_speed = dot(contact_velocity, constraint.normal);
                    let tangential = sub(contact_velocity, scale(constraint.normal, normal_speed));
                    let tangential_speed = length(tangential);
                    if tangential_speed <= 1.0e-6 {
                        continue;
                    }
                    let tangent = scale(tangential, tangential_speed.recip());
                    let inverse_effective_mass = first.mass.recip()
                        + rotational_inverse_mass(&first, constraint.first_lever, tangent);
                    let stopping_impulse = tangential_speed / inverse_effective_mass;
                    let magnitude = if stopping_impulse <= static_limit {
                        stopping_impulse
                    } else {
                        dynamic_limit
                    };
                    let impulse = scale(tangent, -magnitude);
                    apply_particle_impulse(
                        &mut particles[constraint.first],
                        constraint.first_lever,
                        impulse,
                    );
                }
            }
        }

        // Rolling resistance is a bounded couple opposing relative spin in the tangent plane
        // of each contact. It is weak enough to preserve rolling, but lets angular velocity
        // decay so clumps stop tumbling and the pile can fall asleep.
        let rolling_coefficient = material.rolling_resistance;
        if rolling_coefficient > 0.0 {
            for constraint in &self.contacts {
                let normal_impulse = constraint.normal_impulse;
                if normal_impulse <= 0.0 {
                    continue;
                }
                let first = particles[constraint.first];
                match constraint.target {
                    ContactTarget::Particle {
                        index: second_index,
                        ..
                    } => {
                        let second = particles[second_index];
                        let rolling = sub(second.angular_velocity, first.angular_velocity);
                        let rolling_speed = length(rolling);
                        if rolling_speed <= 1.0e-7 {
                            continue;
                        }
                        let inverse_inertia = first.inverse_inertia() + second.inverse_inertia();
                        let effective_radius =
                            (first.radius * second.radius) / (first.radius + second.radius);
                        let limit = rolling_coefficient * effective_radius * normal_impulse;
                        let magnitude = (rolling_speed / inverse_inertia).min(limit);
                        let angular_impulse = scale(rolling, magnitude / rolling_speed);
                        particles[constraint.first].angular_velocity = add(
                            first.angular_velocity,
                            scale(angular_impulse, first.inverse_inertia()),
                        );
                        particles[second_index].angular_velocity = sub(
                            second.angular_velocity,
                            scale(angular_impulse, second.inverse_inertia()),
                        );
                    }
                    ContactTarget::Static => {
                        let rolling = scale(first.angular_velocity, -1.0);
                        let rolling_speed = length(rolling);
                        if rolling_speed <= 1.0e-7 {
                            continue;
                        }
                        let limit = rolling_coefficient * first.radius * normal_impulse;
                        let magnitude = (rolling_speed / first.inverse_inertia()).min(limit);
                        let angular_impulse = scale(rolling, magnitude / rolling_speed);
                        particles[constraint.first].angular_velocity = add(
                            first.angular_velocity,
                            scale(angular_impulse, first.inverse_inertia()),
                        );
                    }
                    ContactTarget::Body { .. } => {
                        // A rigid-body contact also has finite angular inertia. Its coupled
                        // rolling impulse is intentionally left to the body solver for now.
                    }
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
            particles[index].integrate_orientation(dt);
            if self.asleep[index] {
                continue;
            }
            let quiet_linear = particles[index].speed() < DEFAULT_SLEEP_SPEED;
            let quiet_angular = particles[index].angular_speed() * particles[index].radius
                < DEFAULT_SLEEP_SPEED * 2.0;
            if self.has_active_bond(index) {
                // A bonded clump may be supported through its bond network rather than by
                // direct contact. All of its members must be quiet for the full sleep time
                // before the whole cluster freezes together; the saturated timer is kept so
                // a later grain in this loop sees the same sleep threshold.
                if quiet_linear && quiet_angular {
                    self.quiet_time[index] = (self.quiet_time[index] + dt).min(DEFAULT_SLEEP_TIME);
                    if self.quiet_time[index] >= DEFAULT_SLEEP_TIME
                        && self.bond_neighbours_quiet(index)
                    {
                        self.asleep[index] = true;
                        particles[index].velocity = ZERO;
                        particles[index].angular_velocity = ZERO;
                    }
                } else {
                    self.quiet_time[index] = 0.0;
                }
                continue;
            }
            if self.in_contact[index] && quiet_linear && quiet_angular {
                self.quiet_time[index] += dt;
                if self.quiet_time[index] >= DEFAULT_SLEEP_TIME {
                    self.asleep[index] = true;
                    self.quiet_time[index] = 0.0;
                    particles[index].velocity = ZERO;
                    particles[index].angular_velocity = ZERO;
                }
            } else {
                self.quiet_time[index] = 0.0;
            }
        }
        for bond_index in self.bond_broken_pending.drain(..) {
            self.bond_alive[bond_index as usize] = false;
        }

        for (impulse, body) in self.body_impulses.iter_mut().zip(body_work) {
            *impulse = ParticleBodyImpulse {
                linear: body.linear_impulse,
                angular: body.angular_impulse,
                contact_count: body.contact_count,
            };
        }
    }

    /// Adds the elastic-beam forces and moments of all intact bonds to this step's force
    /// accumulators and flags bonds whose combined stress exceeds the material strength.
    ///
    /// The axial spring acts along the current centre-to-centre line. The rotational
    /// springs describe the change of relative orientation away from the rest configuration
    /// expressed in the owner's frame: one twist component along the original bond axis and
    /// two bending components perpendicular to it. Both forces and torques are equal and
    /// opposite on the two grains.
    fn accumulate_bond_forces(&mut self, particles: &[Particle], material: &ParticleMaterial) {
        if self.bonds.is_empty() {
            return;
        }
        if !material.forms_bonds() {
            for (index, alive) in self.bond_alive.iter().enumerate() {
                if *alive {
                    self.bond_broken_pending.push(index as u32);
                }
            }
            return;
        }
        for bond_index in 0..self.bonds.len() {
            if !self.bond_alive[bond_index] {
                continue;
            }
            let bond = self.bonds[bond_index];
            let owner_index = bond.owner as usize;
            let other_index = bond.other as usize;
            let owner_awake = !self.asleep[owner_index];
            let other_awake = !self.asleep[other_index];
            if !owner_awake && !other_awake {
                continue;
            }
            let owner = &particles[owner_index];
            let other = &particles[other_index];
            let offset = sub(other.position, owner.position);
            let distance_squared = length_squared(offset);
            if distance_squared <= 1.0e-20 {
                continue;
            }
            let distance = distance_squared.sqrt();
            let direction = scale(offset, distance.recip());
            let stiffness = BondStiffness::new(
                material,
                owner.radius,
                other.radius,
                owner.mass,
                other.mass,
                bond.rest_length,
            );

            let stretch = distance - bond.rest_length;
            let relative_velocity = sub(other.velocity, owner.velocity);
            let axial_velocity = dot(relative_velocity, direction);
            let tension = stiffness.axial * stretch + stiffness.axial_damping * axial_velocity;
            let force_on_other = scale(direction, -tension);

            let q_owner = owner.orientation;
            let relative_orientation = quat_mul(quat_conj(q_owner), other.orientation);
            let orientation_error = quat_mul(relative_orientation, quat_conj(bond.rest_relative));
            let rotation_vector_local = quat_log(orientation_error);
            let axis_local = bond.rest_axis_local();
            let twist_angle = dot(rotation_vector_local, axis_local);
            let twist_local = scale(axis_local, twist_angle);
            let bend_local = sub(rotation_vector_local, twist_local);

            let relative_angular_velocity = sub(other.angular_velocity, owner.angular_velocity);
            let relative_spin_local = rotate_vector_inverse(q_owner, relative_angular_velocity);
            let twist_rate = dot(relative_spin_local, axis_local);
            let twist_velocity_local = scale(axis_local, twist_rate);
            let bend_velocity_local = sub(relative_spin_local, twist_velocity_local);

            let bend_moment_local = add(
                scale(bend_local, stiffness.bend),
                scale(bend_velocity_local, stiffness.bend_damping),
            );
            let twist_moment_local = add(
                scale(twist_local, stiffness.twist),
                scale(twist_velocity_local, stiffness.twist_damping),
            );
            let torque_local = add(bend_moment_local, twist_moment_local);
            let torque_on_other = scale(rotate_vector(q_owner, torque_local), -1.0);

            let axial_stress = tension / stiffness.area;
            let bending_stress =
                length(bend_moment_local) * stiffness.radius / stiffness.second_moment;
            let shear_stress =
                length(twist_moment_local) * stiffness.radius / stiffness.polar_moment;
            if axial_stress + bending_stress > material.bond_tensile_strength
                || -axial_stress + bending_stress > material.bond_compressive_strength
                || shear_stress > material.bond_shear_strength
            {
                self.bond_broken_pending.push(bond_index as u32);
            }

            // Like a contact with a sleeping grain, an intact bond to a sleeping endpoint
            // treats that endpoint as an immovable support for the awake grain. This keeps
            // partial sleep of a bonded region coherent until the wake cascade reaches it.
            if other_awake {
                self.forces[other_index] = add(self.forces[other_index], force_on_other);
                self.bond_torques[other_index] =
                    add(self.bond_torques[other_index], torque_on_other);
            }
            if owner_awake {
                self.forces[owner_index] = sub(self.forces[owner_index], force_on_other);
                self.bond_torques[owner_index] =
                    sub(self.bond_torques[owner_index], torque_on_other);
            }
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

fn rotational_inverse_mass(particle: &Particle, lever: V3, direction: V3) -> f32 {
    let angular_axis = cross(lever, direction);
    dot(angular_axis, angular_axis) * particle.inverse_inertia()
}

fn apply_particle_impulse(particle: &mut Particle, lever: V3, impulse: V3) {
    particle.velocity = add(particle.velocity, scale(impulse, particle.mass.recip()));
    particle.angular_velocity = add(
        particle.angular_velocity,
        scale(cross(lever, impulse), particle.inverse_inertia()),
    );
}

fn required_cell_size(particles: &[Particle]) -> f32 {
    let max_radius = particles
        .iter()
        .map(|particle| particle.radius)
        .fold(0.0_f32, f32::max);
    (2.0 * max_radius * 1.001).max(0.01)
}

/// Normal force, unit normal (from `i` to `j`) and overlap for a touching pair.
fn particle_pair_normal_force(
    i: &Particle,
    j: &Particle,
    material: &ParticleMaterial,
    reduced_mass: f32,
    dt: f32,
) -> Option<(V3, f32, f32)> {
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
    let cohesion_force = material.cohesion_force(i.radius.min(j.radius));
    let normal_force =
        material.contact_force(penetration, normal_speed, reduced_mass, dt) - cohesion_force;
    Some((normal, normal_force, penetration))
}

fn static_normal_force(
    particle: &Particle,
    contact: &crate::collision::SurfaceContact,
    material: &ParticleMaterial,
    dt: f32,
) -> f32 {
    let normal_speed = dot(particle.velocity, contact.normal);
    material.boundary_contact_force(contact.penetration, normal_speed, particle.mass, dt)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bond::create_bonds;
    use crate::clod::cohesive_clod;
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
        // Sliding and rolling loss should stop a 3 m/s grain within about one metre.
        assert!(
            particle.position[0] > 0.5 && particle.position[0] < 1.2,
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

    #[test]
    fn cohesion_attracts_instead_of_increasing_repulsion() {
        let first = Particle::from_material([-0.045, 0.0, 0.0], 0.05, &ParticleMaterial::default());
        let second = Particle::from_material([0.045, 0.0, 0.0], 0.05, &ParticleMaterial::default());
        let reduced_mass = first.mass * second.mass / (first.mass + second.mass);
        let coherent = ParticleMaterial {
            cohesion: 500.0,
            ..ParticleMaterial::default()
        };
        let cohesionless = ParticleMaterial {
            cohesion: 0.0,
            ..coherent
        };

        let (_, force_with, _) =
            particle_pair_normal_force(&first, &second, &coherent, reduced_mass, 1.0 / 480.0)
                .unwrap();
        let (_, force_without, _) =
            particle_pair_normal_force(&first, &second, &cohesionless, reduced_mass, 1.0 / 480.0)
                .unwrap();
        let expected = coherent.cohesion_force(first.radius.min(second.radius));
        assert!((force_without - force_with - expected).abs() < 1.0e-4);
        let mut touching = second;
        touching.position[0] = 0.054999;
        let (_, adhesive_force, _) =
            particle_pair_normal_force(&first, &touching, &coherent, reduced_mass, 1.0 / 480.0)
                .unwrap();
        assert!(adhesive_force < 0.0, "near-touching grains must attract");
        assert!(
            expected > 1.0,
            "cohesion should be measurable at this scale"
        );
    }

    #[test]
    fn sliding_friction_spins_a_grain_and_rolling_resistance_damps_the_spin() {
        let dt = 1.0 / 480.0;
        let mut gripping = ParticleMaterial {
            linear_drag: 0.0,
            cohesion: 0.0,
            restitution: 0.0,
            damping: 0.0,
            ..ParticleMaterial::default()
        };
        let sliding = Particle::new([0.0, 0.0495, 0.0], [1.0, 0.0, 0.0], 0.05, 1.0);
        let mut friction_world = ParticleWorld::new(vec![sliding], gripping, vec![ground(0.0)]);
        friction_world.solver_mut().set_gravity(ZERO);
        friction_world.step(dt);
        assert!(
            friction_world.particles()[0].angular_velocity[2] < 0.0,
            "floor friction should spin the sliding grain into a forward roll"
        );

        gripping.rolling_resistance = 0.8;
        let spinning = Particle::new([0.0, 0.0495, 0.0], ZERO, 0.05, 1.0);
        let mut spinning_particle = spinning;
        spinning_particle.angular_velocity = [0.0, 0.0, 12.0];
        let baseline_particle = spinning_particle;
        let mut damped = ParticleWorld::new(vec![spinning_particle], gripping, vec![ground(0.0)]);
        let mut baseline = ParticleWorld::new(
            vec![baseline_particle],
            ParticleMaterial {
                rolling_resistance: 0.0,
                ..gripping
            },
            vec![ground(0.0)],
        );
        damped.solver_mut().set_gravity(ZERO);
        baseline.solver_mut().set_gravity(ZERO);
        for _ in 0..180 {
            damped.step(dt);
            baseline.step(dt);
        }
        let damped_spin = damped.particles()[0].angular_speed();
        let baseline_spin = baseline.particles()[0].angular_speed();
        assert!(
            damped_spin < baseline_spin,
            "rolling resistance did not damp spin: {damped_spin} vs {baseline_spin}"
        );
    }

    fn test_bond_material() -> ParticleMaterial {
        ParticleMaterial {
            linear_drag: 0.0,
            bond_damping: 0.0,
            cohesion: 0.0,
            bond_tensile_strength: 1.0e12,
            bond_compressive_strength: 1.0e12,
            bond_shear_strength: 1.0e12,
            ..ParticleMaterial::DRY_SOIL
        }
    }

    fn bonded_pair(material: ParticleMaterial, rest: f32) -> ParticleWorld {
        let half = 0.5 * rest;
        let particles = vec![
            Particle::from_material([-half, 0.0, 0.0], 0.065, &material),
            Particle::from_material([half, 0.0, 0.0], 0.065, &material),
        ];
        let bonds = create_bonds(&particles, &material, rest + 0.05);
        assert_eq!(bonds.len(), 1);
        let mut world = ParticleWorld::new_with_bonds(particles, bonds, material, Vec::new());
        world.solver_mut().set_gravity(ZERO);
        world
    }

    #[test]
    fn elastic_bond_pulls_separating_grains_back_and_conserves_momentum() {
        let material = test_bond_material();
        let rest = 0.13;
        let mut world = bonded_pair(material, rest);
        {
            let particles = world.particles_mut();
            particles[0].velocity = [-0.5, 0.0, 0.0];
            particles[1].velocity = [0.5, 0.0, 0.0];
        }
        let dt = 1.0 / 480.0;
        world.step(dt);
        world.step(dt);
        let pulled_back = world.particles()[0].velocity[0];
        assert!(
            pulled_back > -0.5 && pulled_back < 0.0,
            "axial tension did not decelerate the separating grain: {pulled_back}"
        );
        for _ in 2..240 {
            world.step(dt);
        }
        let particles = world.particles();
        let momentum = particles[0].mass * particles[0].velocity[0]
            + particles[1].mass * particles[1].velocity[0];
        assert!(
            momentum.abs() < 1.0e-3,
            "bond changed pair momentum: {momentum}"
        );
        let separation = particles[1].position[0] - particles[0].position[0];
        assert!(separation >= rest - 1.0e-4);
        assert!(
            separation < rest + 0.01,
            "a stiff bond let the grains separate by {} m instead of staying elastic",
            separation - rest
        );
        assert!(particles[0].angular_speed() < 1.0e-3);
        assert!(particles[1].angular_speed() < 1.0e-3);
        assert_eq!(world.active_bond_count(), 1);
        assert_eq!(world.broken_bond_count(), 0);
    }

    #[test]
    fn bond_torque_opposes_relative_spin_without_changing_total_angular_momentum() {
        let material = ParticleMaterial {
            bond_damping: 0.2,
            ..test_bond_material()
        };
        let rest = 0.13;
        let mut world = bonded_pair(material, rest);
        let inertia = world.particles()[0].inertia();
        {
            let particles = world.particles_mut();
            particles[0].angular_velocity = [0.0, 0.0, -1.0];
            particles[1].angular_velocity = [0.0, 0.0, 1.0];
        }
        world.step(1.0 / 480.0);
        let particles = world.particles();
        let relative_spin = particles[1].angular_velocity[2] - particles[0].angular_velocity[2];
        let total_spin =
            inertia * (particles[0].angular_velocity[2] + particles[1].angular_velocity[2]);
        assert!(
            relative_spin < 2.0 && relative_spin > 0.0,
            "bending spring did not reduce the relative spin: {relative_spin}"
        );
        assert!(
            total_spin.abs() < 1.0e-3,
            "equal and opposite bond torques changed total angular momentum: {total_spin}"
        );
    }

    #[test]
    fn bond_breaks_above_material_tension_limit_and_stronger_bond_survives() {
        let rest = 0.13;
        let dt = 1.0 / 480.0;
        let run = |tensile_strength: f32| {
            let material = ParticleMaterial {
                bond_tensile_strength: tensile_strength,
                ..test_bond_material()
            };
            let mut world = bonded_pair(material, rest);
            {
                let particles = world.particles_mut();
                particles[0].velocity = [-0.5, 0.0, 0.0];
                particles[1].velocity = [0.5, 0.0, 0.0];
            }
            for _ in 0..240 {
                world.step(dt);
            }
            (
                world.active_bond_count(),
                world.broken_bond_count(),
                world.particles()[1].position[0] - world.particles()[0].position[0],
            )
        };

        let (weak_active, weak_broken, weak_separation) = run(20_000.0);
        assert_eq!(weak_active, 0);
        assert_eq!(weak_broken, 1);
        let (strong_active, strong_broken, strong_separation) = run(1.0e12);
        assert_eq!(strong_active, 1);
        assert_eq!(strong_broken, 0);
        assert!(
            weak_separation > strong_separation + 0.2,
            "a broken bond should release the grains: weak {weak_separation}, strong {strong_separation}"
        );
    }

    #[test]
    fn bonded_clod_stays_intact_in_flight_breaks_on_high_drop_and_settles_into_wide_heap() {
        let material = ParticleMaterial::DRY_SOIL;
        let clod = cohesive_clod(384, 0.065, &material, 0.0);
        let total_bonds = clod.bonds.len();
        assert!(total_bonds > 1_000);
        let dt = 1.0 / 480.0;
        let mut airborne = ParticleWorld::new_with_bonds(
            clod.particles.clone(),
            clod.bonds.clone(),
            material,
            Vec::new(),
        );
        for _ in 0..120 {
            airborne.step(dt);
        }
        assert_eq!(
            airborne.active_bond_count(),
            total_bonds,
            "the clod lost bonds during free flight"
        );
        assert!(
            airborne.diagnostics().max_position[1] > 1.0,
            "the flight phase did not stay airborne for the test"
        );
        let mut world =
            ParticleWorld::new_with_bonds(clod.particles, clod.bonds, material, vec![ground(0.0)]);
        for _ in 0..3_840 {
            world.step(dt);
        }
        let active = world.active_bond_count();
        assert!(
            active > 0 && active * 2 < total_bonds,
            "impact should turn most bonds into small fragments: {active} of {total_bonds} remain"
        );
        assert_eq!(
            world.solver().sleeping_count(),
            384,
            "the broken heap after the high drop did not come to rest"
        );
        let diagnostics = world.diagnostics();
        let width = diagnostics.max_position[0] - diagnostics.min_position[0];
        let depth = diagnostics.max_position[2] - diagnostics.min_position[2];
        // Stronger friction and surviving bonds must keep the soil footprint compact.
        assert!(width > 0.5 && width < 7.0, "unexpected heap width {width}");
        assert!(depth > 0.5 && depth < 7.0, "unexpected heap depth {depth}");
        assert!(
            diagnostics.max_position[1] < 0.7,
            "heap is too tall: {}",
            diagnostics.max_position[1]
        );
        assert!(world.max_penetration() < 0.02);
    }
}
