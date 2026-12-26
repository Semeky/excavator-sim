//! Small 3D rigid-body physics core.
//!
//! Pipeline per fixed step:
//! 1. gravity and damping update velocities;
//! 2. broad phase (brute force for tiny scenes) and narrow phase produce contact manifolds;
//! 3. sequential impulses solve normal and friction constraints;
//! 4. velocities integrate positions and orientations;
//! 5. nonlinear position correction removes residual penetration without adding energy;
//! 6. still, supported bodies fall asleep.

mod body;
mod collider;
mod collision;
mod solver;
mod timestep;

pub use body::RigidBody;
pub use collider::Collider;
pub use collision::ContactManifold;
pub use timestep::{FixedTimestep, DEFAULT_FIXED_DT, DEFAULT_MAX_FRAME_DELTA_SECONDS};

use crate::math::Vec3;
use collision::collide;
use solver::{solve_velocities, ContactImpulse};

pub const DEFAULT_GRAVITY: Vec3 = Vec3::new(0.0, -9.81, 0.0);
pub const DEFAULT_SOLVER_ITERATIONS: u32 = solver::VELOCITY_ITERATIONS;
pub const DEFAULT_POSITION_ITERATIONS: u32 = 4;

const POSITION_CORRECTION_SLOP: f32 = 0.001;
const POSITION_CORRECTION_FRACTION: f32 = 0.5;
const SLEEP_LINEAR_SPEED: f32 = 0.08;
const SLEEP_ANGULAR_SPEED: f32 = 0.08;
const TIME_TO_SLEEP_SECONDS: f32 = 0.6;

/// Owns all bodies and advances their simulation by fixed steps.
pub struct World {
    bodies: Vec<RigidBody>,
    gravity: Vec3,
    solver_iterations: u32,
    position_iterations: u32,
    contact_scratch: Vec<ContactManifold>,
    contact_impulses: Vec<ContactImpulse>,
    touching: Vec<bool>,
}

impl World {
    pub fn new(gravity: Vec3) -> Self {
        Self {
            bodies: Vec::new(),
            gravity,
            solver_iterations: DEFAULT_SOLVER_ITERATIONS,
            position_iterations: DEFAULT_POSITION_ITERATIONS,
            contact_scratch: Vec::new(),
            contact_impulses: Vec::new(),
            touching: Vec::new(),
        }
    }

    pub fn add_body(&mut self, body: RigidBody) -> usize {
        let index = self.bodies.len();
        self.bodies.push(body);
        self.touching.push(false);
        index
    }

    pub fn bodies(&self) -> &[RigidBody] {
        &self.bodies
    }

    pub fn body(&self, index: usize) -> &RigidBody {
        &self.bodies[index]
    }

    pub fn body_mut(&mut self, index: usize) -> &mut RigidBody {
        &mut self.bodies[index]
    }

    /// Advances the world by exactly one fixed physics step.
    pub fn step(&mut self, dt: f32) {
        assert!(
            dt.is_finite() && dt > 0.0,
            "physics step must be finite and positive"
        );

        // 1. Forces (gravity/damping) update velocities before contacts are solved.
        for body in &mut self.bodies {
            body.integrate_velocity(self.gravity, dt);
        }

        let mut manifolds = std::mem::take(&mut self.contact_scratch);
        collect_contacts(&self.bodies, &mut manifolds);

        // Any contact touching an awake body wakes the other body. Contacts between two
        // sleeping bodies were skipped above; a newly woken neighbor is picked up on the next
        // positional-correction pass or, at the latest, on the next 120 Hz step.
        for manifold in &manifolds {
            if self.bodies[manifold.body_a].awake || self.bodies[manifold.body_b].awake {
                self.bodies[manifold.body_a].wake();
                self.bodies[manifold.body_b].wake();
            }
        }

        // 2-3. Sequential impulses resolve normal and friction velocities.
        let previous_impulses = std::mem::take(&mut self.contact_impulses);
        self.contact_impulses = solve_velocities(
            &mut self.bodies,
            &manifolds,
            self.solver_iterations,
            &previous_impulses,
        );

        // 4. Integrate velocities into transforms.
        for body in &mut self.bodies {
            body.integrate_position(dt);
        }

        // 5. Project residual overlaps out of positions. Velocities stay untouched, so this
        // stabilization step cannot add bounce or spinning energy.
        for _ in 0..self.position_iterations {
            collect_contacts(&self.bodies, &mut manifolds);
            // A contact discovered after the velocity pass may wake a body that the initial
            // broad-phase ordering still considered asleep. Wake it before projecting.
            for manifold in &manifolds {
                if self.bodies[manifold.body_a].awake || self.bodies[manifold.body_b].awake {
                    self.bodies[manifold.body_a].wake();
                    self.bodies[manifold.body_b].wake();
                }
            }
            self.correct_positions(&manifolds);
        }

        // 6. Only supported, nearly stationary bodies accumulate sleep time; touching
        // bodies then sleep as one island so a resting neighbor cannot wake them again.
        collect_touching(&manifolds, &mut self.touching);
        self.update_sleep(dt, &manifolds);

        self.contact_scratch = manifolds;
    }

    fn correct_positions(&mut self, manifolds: &[ContactManifold]) {
        for manifold in manifolds {
            let Some(deepest) = manifold
                .points()
                .iter()
                .map(|point| point.penetration)
                .fold(None, |current: Option<f32>, value| {
                    Some(current.map_or(value, |current| current.max(value)))
                })
            else {
                continue;
            };
            let depth = deepest - POSITION_CORRECTION_SLOP;
            if depth <= 0.0 {
                continue;
            }

            let body_a = &self.bodies[manifold.body_a];
            let body_b = &self.bodies[manifold.body_b];
            let inverse_mass_a = body_a.inverse_mass();
            let inverse_mass_b = body_b.inverse_mass();
            let total_inverse_mass = inverse_mass_a + inverse_mass_b;
            if total_inverse_mass <= 0.0 {
                continue;
            }

            let correction =
                manifold.normal * (POSITION_CORRECTION_FRACTION * depth / total_inverse_mass);
            if inverse_mass_a > 0.0 {
                self.bodies[manifold.body_a].position -= correction * inverse_mass_a;
            }
            if inverse_mass_b > 0.0 {
                self.bodies[manifold.body_b].position += correction * inverse_mass_b;
            }
        }
    }

    fn update_sleep(&mut self, dt: f32, manifolds: &[ContactManifold]) {
        let linear_speed_squared = SLEEP_LINEAR_SPEED * SLEEP_LINEAR_SPEED;
        let angular_speed_squared = SLEEP_ANGULAR_SPEED * SLEEP_ANGULAR_SPEED;

        for (index, body) in self.bodies.iter_mut().enumerate() {
            if !body.is_dynamic() || !body.awake {
                continue;
            }
            let slow = body.linear_velocity.length_squared() < linear_speed_squared
                && body.angular_velocity.length_squared() < angular_speed_squared;
            if slow && self.touching[index] {
                let accumulated = body.sleep_time() + dt;
                body.set_sleep_time(accumulated);
            } else {
                body.set_sleep_time(0.0);
            }
        }

        let body_count = self.bodies.len();
        let mut neighbors = vec![Vec::new(); body_count];
        for manifold in manifolds {
            let body_a = &self.bodies[manifold.body_a];
            let body_b = &self.bodies[manifold.body_b];
            if body_a.awake && body_b.awake && body_a.is_dynamic() && body_b.is_dynamic() {
                neighbors[manifold.body_a].push(manifold.body_b);
                neighbors[manifold.body_b].push(manifold.body_a);
            }
        }

        let mut visited = vec![false; body_count];
        let mut island = Vec::new();
        let mut stack = Vec::new();
        for start in 0..body_count {
            let can_start =
                self.bodies[start].awake && self.bodies[start].is_dynamic() && !visited[start];
            if !can_start {
                continue;
            }

            island.clear();
            stack.clear();
            stack.push(start);
            visited[start] = true;
            let mut whole_island_is_ready = true;
            while let Some(index) = stack.pop() {
                island.push(index);
                if self.bodies[index].sleep_time() < TIME_TO_SLEEP_SECONDS {
                    whole_island_is_ready = false;
                }
                for &neighbor in &neighbors[index] {
                    if !visited[neighbor] {
                        visited[neighbor] = true;
                        stack.push(neighbor);
                    }
                }
            }

            if whole_island_is_ready {
                for &index in &island {
                    let body = &mut self.bodies[index];
                    body.linear_velocity = Vec3::ZERO;
                    body.angular_velocity = Vec3::ZERO;
                    body.awake = false;
                    body.set_sleep_time(0.0);
                }
            }
        }
    }
}

impl Default for World {
    fn default() -> Self {
        Self::new(DEFAULT_GRAVITY)
    }
}

fn collect_contacts(bodies: &[RigidBody], out: &mut Vec<ContactManifold>) {
    out.clear();
    for body_a_index in 0..bodies.len() {
        for body_b_index in (body_a_index + 1)..bodies.len() {
            let body_a = &bodies[body_a_index];
            let body_b = &bodies[body_b_index];
            if !body_a.awake && !body_b.awake {
                continue;
            }
            if let Some(manifold) = collide(body_a_index, body_a, body_b_index, body_b) {
                out.push(manifold);
            }
        }
    }
}

fn collect_touching(manifolds: &[ContactManifold], touching: &mut [bool]) {
    touching.fill(false);
    for manifold in manifolds {
        touching[manifold.body_a] = true;
        touching[manifold.body_b] = true;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::Quat;

    const HALF_EXTENT: f32 = 0.5;
    const CUBE_MASS: f32 = 1.0;

    fn cube(position: Vec3, orientation: Quat) -> RigidBody {
        RigidBody::dynamic_box(
            position,
            orientation,
            Vec3::new(HALF_EXTENT, HALF_EXTENT, HALF_EXTENT),
            CUBE_MASS,
        )
    }

    fn floor_world() -> World {
        let mut world = World::default();
        world.add_body(RigidBody::fixed_plane(Vec3::ZERO, Vec3::new(0.0, 1.0, 0.0)));
        world
    }

    fn simulate(world: &mut World, seconds: f32) {
        let steps = (seconds / DEFAULT_FIXED_DT).round() as u32;
        for _ in 0..steps {
            world.step(DEFAULT_FIXED_DT);
        }
    }

    fn assert_finite(body: &RigidBody) {
        assert!(
            body.position.x.is_finite()
                && body.position.y.is_finite()
                && body.position.z.is_finite()
        );
        assert!(body.linear_velocity.length().is_finite());
        assert!(body.angular_velocity.length().is_finite());
        assert!(
            body.orientation.x.is_finite()
                && body.orientation.y.is_finite()
                && body.orientation.z.is_finite()
                && body.orientation.w.is_finite()
        );
    }

    #[test]
    fn a_cube_falls_onto_a_plane_and_comes_to_rest() {
        let mut world = floor_world();
        let cube_index = world.add_body(cube(Vec3::new(0.0, 3.0, 0.0), Quat::IDENTITY));

        simulate(&mut world, 4.0);

        let body = world.body(cube_index);
        assert_finite(body);
        assert!(
            (body.position.y - HALF_EXTENT).abs() < 0.01,
            "y = {}",
            body.position.y
        );
        assert!(body.position.x.abs() < 0.01 && body.position.z.abs() < 0.01);
        assert!(body.linear_velocity.length() < 0.01);
        assert!(body.angular_velocity.length() < 0.01);
        assert!(!body.awake, "resting body should be asleep");
    }

    #[test]
    fn three_cubes_settle_into_a_stable_stack() {
        let mut world = floor_world();
        let bottom = world.add_body(cube(Vec3::new(0.0, 0.6, 0.0), Quat::IDENTITY));
        let middle = world.add_body(cube(Vec3::new(0.0, 1.8, 0.0), Quat::IDENTITY));
        let top = world.add_body(cube(Vec3::new(0.0, 3.0, 0.0), Quat::IDENTITY));

        simulate(&mut world, 8.0);

        for (index, expected_y) in [(bottom, 0.5), (middle, 1.5), (top, 2.5)] {
            let body = world.body(index);
            assert_finite(body);
            assert!(
                (body.position.y - expected_y).abs() < 0.015,
                "box {index}: expected y {expected_y}, got {}",
                body.position.y
            );
            assert!(body.position.x.abs() < 0.02 && body.position.z.abs() < 0.02);
            assert!(body.linear_velocity.length() < 0.01);
            assert!(body.angular_velocity.length() < 0.01);
            assert!(!body.awake, "box {index} should be asleep");
        }
        let first_gap = world.body(middle).position.y - world.body(bottom).position.y;
        let second_gap = world.body(top).position.y - world.body(middle).position.y;
        assert!((first_gap - 1.0).abs() < 0.015);
        assert!((second_gap - 1.0).abs() < 0.015);

        // Hold the result for a few more seconds: the sleeping stack must not drift.
        let snapshot: Vec<Vec3> = world.bodies().iter().map(|body| body.position).collect();
        simulate(&mut world, 3.0);
        for (body, before) in world.bodies().iter().zip(snapshot) {
            assert!((body.position - before).length() < 1.0e-7);
        }
    }

    #[test]
    fn an_impact_wakes_a_sleeping_stack_and_the_new_cube_joins_it() {
        let mut world = floor_world();
        for y in [0.6, 1.8, 3.0] {
            world.add_body(cube(Vec3::new(0.0, y, 0.0), Quat::IDENTITY));
        }
        simulate(&mut world, 8.0);
        assert!(world.bodies().iter().skip(1).all(|body| !body.awake));

        let top_index = world.add_body(cube(Vec3::new(0.0, 4.45, 0.0), Quat::IDENTITY));
        simulate(&mut world, 6.0);

        for (index, expected_y) in [(1, 0.5), (2, 1.5), (3, 2.5), (top_index, 3.5)] {
            let body = world.body(index);
            assert_finite(body);
            assert!(
                (body.position.y - expected_y).abs() < 0.025,
                "box {index}: expected y {expected_y}, got {}",
                body.position.y
            );
            assert!(!body.awake, "box {index} should have gone back to sleep");
        }
    }

    #[test]
    fn friction_stops_a_sliding_cube() {
        let mut world = floor_world();
        let cube_index = world.add_body(cube(Vec3::new(0.0, 0.5, 0.0), Quat::IDENTITY));
        world.body_mut(cube_index).linear_velocity = Vec3::new(3.0, 0.0, 0.0);

        simulate(&mut world, 2.5);

        let body = world.body(cube_index);
        assert_finite(body);
        assert!(body.position.x > 0.2);
        assert!(
            body.linear_velocity.length() < 0.02,
            "velocity = {:?}",
            body.linear_velocity
        );
        assert!(!body.awake);
    }

    #[test]
    fn a_spinning_tilted_cube_lands_without_exploding_and_comes_to_rest() {
        let mut world = floor_world();
        let orientation = Quat::from_axis_angle(Vec3::new(0.35, 1.0, 0.15).normalized(), 0.45);
        let cube_index = world.add_body(cube(Vec3::new(0.0, 2.2, 0.0), orientation));
        world.body_mut(cube_index).angular_velocity = Vec3::new(1.2, 0.6, -0.8);

        simulate(&mut world, 8.0);

        let body = world.body(cube_index);
        assert_finite(body);
        assert!(
            (body.position.y - HALF_EXTENT).abs() < 0.025,
            "y = {}",
            body.position.y
        );
        assert!(body.linear_velocity.length() < 0.01);
        assert!(body.angular_velocity.length() < 0.01);
        assert!(!body.awake);
    }

    #[test]
    fn stepping_the_same_inputs_is_deterministic() {
        fn run() -> Vec<(Vec3, Quat, Vec3)> {
            let mut world = floor_world();
            let orientation = Quat::from_axis_angle(Vec3::new(0.2, 1.0, 0.0), 0.3);
            let index = world.add_body(cube(Vec3::new(0.15, 2.4, -0.1), orientation));
            world.body_mut(index).angular_velocity = Vec3::new(0.4, -0.2, 0.7);
            simulate(&mut world, 2.0);
            world
                .bodies()
                .iter()
                .map(|body| (body.position, body.orientation, body.linear_velocity))
                .collect()
        }

        assert_eq!(run(), run());
    }

    #[test]
    fn game_scripted_kinematic_box_pushes_a_dynamic_cube() {
        let mut world = World::new(Vec3::ZERO);
        let dynamic_index = world.add_body(cube(Vec3::ZERO, Quat::IDENTITY));
        let kinematic_index = world.add_body(RigidBody::kinematic_box(
            Vec3::new(-0.9, 0.0, 0.0),
            Quat::IDENTITY,
            Vec3::new(0.2, 0.2, 0.2),
        ));
        let speed = 0.8_f32;
        let steps = (1.0 / DEFAULT_FIXED_DT).round() as u32;
        for step in 1..=steps {
            world.body_mut(kinematic_index).position.x =
                -0.9 + speed * step as f32 * DEFAULT_FIXED_DT;
            world.body_mut(kinematic_index).linear_velocity = Vec3::new(speed, 0.0, 0.0);
            world.step(DEFAULT_FIXED_DT);
        }

        let dynamic = world.body(dynamic_index);
        let kinematic = world.body(kinematic_index);
        assert!(dynamic.position.x > 0.1, "x = {}", dynamic.position.x);
        assert!(dynamic.linear_velocity.x > 0.1);
        assert!((kinematic.position.x - (-0.9 + speed)).abs() < 1.0e-5);
        assert!(!kinematic.is_dynamic());
        assert!(kinematic.awake);
    }
}
