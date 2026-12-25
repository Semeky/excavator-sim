//! Sequential-impulse velocity solver with Coulomb friction.
//!
//! Each contact point gets an accumulated normal impulse and a vector friction impulse.
//! The accumulated values are clamped (normal impulse is non-negative, friction lies inside
//! the Coulomb cone) rather than clamping each iteration's delta, which keeps the solve stable.
//! Impulses are cached by contact point and reused as a warm start on the next step.

use super::collision::ContactManifold;
use super::RigidBody;
use crate::math::Vec3;

pub const VELOCITY_ITERATIONS: u32 = 16;

const RESTITUTION_SPEED_THRESHOLD: f32 = 0.8;
const TANGENT_SPEED_EPSILON: f32 = 1.0e-6;
const WARM_START_DISTANCE: f32 = 0.05;
const WARM_START_NORMAL_DOT: f32 = 0.9;

/// Solved impulses for one contact point, kept for warm starting the next fixed step.
#[derive(Clone, Copy, Debug)]
pub(super) struct ContactImpulse {
    pub body_a: usize,
    pub body_b: usize,
    pub position: Vec3,
    pub normal: Vec3,
    pub normal_impulse: f32,
    pub tangent_impulse: Vec3,
}

#[derive(Clone, Copy, Debug)]
struct ConstraintRow {
    body_a: usize,
    body_b: usize,
    lever_a: Vec3,
    lever_b: Vec3,
    position: Vec3,
    normal: Vec3,
    normal_mass: f32,
    target_normal_velocity: f32,
    friction: f32,
    normal_impulse: f32,
    tangent_impulse: Vec3,
}

/// Resolves the normal and friction velocities of all contacts for one step.
///
/// Penetration is handled separately by positional correction, so this pass does not add
/// Baumgarte velocity. That keeps resting stacks still and makes sleeping reliable.
pub(super) fn solve_velocities(
    bodies: &mut [RigidBody],
    manifolds: &[ContactManifold],
    iterations: u32,
    previous_impulses: &[ContactImpulse],
) -> Vec<ContactImpulse> {
    let mut rows = Vec::new();
    let mut previous_used = vec![false; previous_impulses.len()];
    let warm_start_distance_squared = WARM_START_DISTANCE * WARM_START_DISTANCE;

    for manifold in manifolds {
        let body_a = &bodies[manifold.body_a];
        let body_b = &bodies[manifold.body_b];
        let restitution = body_a.restitution.max(body_b.restitution);
        let friction = (body_a.friction * body_b.friction).max(0.0).sqrt();

        for point in manifold.points() {
            let lever_a = point.position - body_a.position;
            let lever_b = point.position - body_b.position;
            let normal_mass = effective_mass(body_a, body_b, lever_a, lever_b, manifold.normal);
            if normal_mass <= 0.0 {
                continue;
            }
            let relative_velocity = relative_velocity_at(body_a, body_b, lever_a, lever_b);
            let normal_velocity = relative_velocity.dot(manifold.normal);
            let bounce = if normal_velocity < -RESTITUTION_SPEED_THRESHOLD {
                -restitution * normal_velocity
            } else {
                0.0
            };
            let mut warm_start = None;
            let mut warm_start_distance = warm_start_distance_squared;
            for (previous_index, previous) in previous_impulses.iter().enumerate() {
                if previous_used[previous_index]
                    || previous.body_a != manifold.body_a
                    || previous.body_b != manifold.body_b
                    || previous.normal.dot(manifold.normal) < WARM_START_NORMAL_DOT
                {
                    continue;
                }
                let distance_squared = (previous.position - point.position).length_squared();
                if distance_squared < warm_start_distance {
                    warm_start = Some(previous_index);
                    warm_start_distance = distance_squared;
                }
            }
            let (normal_impulse, tangent_impulse) = if let Some(previous_index) = warm_start {
                previous_used[previous_index] = true;
                let previous = previous_impulses[previous_index];
                (previous.normal_impulse, previous.tangent_impulse)
            } else {
                (0.0, Vec3::ZERO)
            };

            rows.push(ConstraintRow {
                body_a: manifold.body_a,
                body_b: manifold.body_b,
                lever_a,
                lever_b,
                position: point.position,
                normal: manifold.normal,
                normal_mass,
                target_normal_velocity: bounce,
                friction,
                normal_impulse,
                tangent_impulse,
            });
        }
    }

    // Apply last step's converged impulses before iterating; this is the warm start.
    for row in &rows {
        if row.normal_impulse > 0.0 || row.tangent_impulse.length_squared() > 0.0 {
            let impulse = row.normal * row.normal_impulse + row.tangent_impulse;
            apply_pair_impulse(
                bodies,
                row.body_a,
                row.body_b,
                row.lever_a,
                row.lever_b,
                impulse,
            );
        }
    }

    for _ in 0..iterations {
        for row in &mut rows {
            apply_normal_impulse(bodies, row);
            apply_friction_impulse(bodies, row);
        }
    }

    rows.iter()
        .map(|row| ContactImpulse {
            body_a: row.body_a,
            body_b: row.body_b,
            position: row.position,
            normal: row.normal,
            normal_impulse: row.normal_impulse,
            tangent_impulse: row.tangent_impulse,
        })
        .collect()
}

fn apply_normal_impulse(bodies: &mut [RigidBody], row: &mut ConstraintRow) {
    let (body_a, body_b) = two_bodies(bodies, row.body_a, row.body_b);
    let relative_velocity =
        relative_velocity_at(body_a, body_b, row.lever_a, row.lever_b).dot(row.normal);
    let delta = (row.target_normal_velocity - relative_velocity) * row.normal_mass;
    let new_impulse = (row.normal_impulse + delta).max(0.0);
    let applied = new_impulse - row.normal_impulse;
    row.normal_impulse = new_impulse;

    if applied != 0.0 {
        let impulse = row.normal * applied;
        apply_pair_impulse(
            bodies,
            row.body_a,
            row.body_b,
            row.lever_a,
            row.lever_b,
            impulse,
        );
    }
}

fn apply_friction_impulse(bodies: &mut [RigidBody], row: &mut ConstraintRow) {
    let (body_a, body_b) = two_bodies(bodies, row.body_a, row.body_b);
    let relative = relative_velocity_at(body_a, body_b, row.lever_a, row.lever_b);
    let normal_speed = relative.dot(row.normal);
    let tangent_velocity = relative - row.normal * normal_speed;
    let tangent_speed = tangent_velocity.length();
    if tangent_speed <= TANGENT_SPEED_EPSILON || row.normal_impulse <= 0.0 {
        return;
    }

    let tangent = tangent_velocity / tangent_speed;
    let tangent_mass = effective_mass(body_a, body_b, row.lever_a, row.lever_b, tangent);
    if tangent_mass <= 0.0 {
        return;
    }
    let candidate = row.tangent_impulse - tangent * (tangent_speed * tangent_mass);
    let max_friction = row.friction * row.normal_impulse;
    let candidate_length_squared = candidate.length_squared();
    let new_impulse = if candidate_length_squared > max_friction * max_friction {
        candidate * (max_friction / candidate_length_squared.sqrt())
    } else {
        candidate
    };
    let applied = new_impulse - row.tangent_impulse;
    row.tangent_impulse = new_impulse;

    if applied.length_squared() > 0.0 {
        apply_pair_impulse(
            bodies,
            row.body_a,
            row.body_b,
            row.lever_a,
            row.lever_b,
            applied,
        );
    }
}

fn relative_velocity_at(
    body_a: &RigidBody,
    body_b: &RigidBody,
    lever_a: Vec3,
    lever_b: Vec3,
) -> Vec3 {
    (body_b.linear_velocity + body_b.angular_velocity.cross(lever_b))
        - (body_a.linear_velocity + body_a.angular_velocity.cross(lever_a))
}

/// Effective inverse mass along `direction` for two bodies constrained at the contact point.
fn effective_mass(
    body_a: &RigidBody,
    body_b: &RigidBody,
    lever_a: Vec3,
    lever_b: Vec3,
    direction: Vec3,
) -> f32 {
    let angular_a = body_a
        .inverse_inertia_world(lever_a.cross(direction))
        .cross(lever_a);
    let angular_b = body_b
        .inverse_inertia_world(lever_b.cross(direction))
        .cross(lever_b);
    let inverse_mass =
        body_a.inverse_mass() + body_b.inverse_mass() + direction.dot(angular_a + angular_b);
    if inverse_mass > 1.0e-9 {
        inverse_mass.recip()
    } else {
        0.0
    }
}

fn apply_pair_impulse(
    bodies: &mut [RigidBody],
    body_a_index: usize,
    body_b_index: usize,
    lever_a: Vec3,
    lever_b: Vec3,
    impulse_on_b: Vec3,
) {
    let (body_a, body_b) = two_bodies(bodies, body_a_index, body_b_index);
    body_a.apply_impulse(-impulse_on_b, lever_a);
    body_b.apply_impulse(impulse_on_b, lever_b);
}

fn two_bodies(
    bodies: &mut [RigidBody],
    body_a_index: usize,
    body_b_index: usize,
) -> (&mut RigidBody, &mut RigidBody) {
    debug_assert_ne!(body_a_index, body_b_index);
    if body_a_index < body_b_index {
        let (before_b, from_b) = bodies.split_at_mut(body_b_index);
        (&mut before_b[body_a_index], &mut from_b[0])
    } else {
        let (before_a, from_a) = bodies.split_at_mut(body_a_index);
        (&mut from_a[0], &mut before_a[body_b_index])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::Quat;

    #[test]
    fn rows_can_be_created_without_contacts() {
        let mut bodies = [RigidBody::dynamic_box(
            Vec3::ZERO,
            Quat::IDENTITY,
            Vec3::new(0.5, 0.5, 0.5),
            1.0,
        )];
        let solved = solve_velocities(&mut bodies, &[], VELOCITY_ITERATIONS, &[]);
        assert_eq!(bodies[0].linear_velocity, Vec3::ZERO);
        assert!(solved.is_empty());
    }
}
