//! Rigid bodies: mass properties, state integration and impulses.

use super::Collider;
use crate::math::{Quat, Vec3};

/// A rigid body with an axis-aligned box inertia tensor in its local frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RigidBody {
    pub position: Vec3,
    pub orientation: Quat,
    pub linear_velocity: Vec3,
    pub angular_velocity: Vec3,
    pub collider: Collider,
    pub friction: f32,
    pub restitution: f32,
    pub linear_damping: f32,
    pub angular_damping: f32,
    pub awake: bool,
    kinematic: bool,
    inv_mass: f32,
    inv_inertia_local: Vec3,
    sleep_time: f32,
}

impl RigidBody {
    /// Creates a dynamic cuboid with a uniform mass distribution.
    pub fn dynamic_box(position: Vec3, orientation: Quat, half_extents: Vec3, mass: f32) -> Self {
        assert!(mass > 0.0, "a dynamic body needs positive mass");
        assert!(
            half_extents.x > 0.0 && half_extents.y > 0.0 && half_extents.z > 0.0,
            "box half extents must be positive"
        );

        let inverse_mass = mass.recip();
        let h = half_extents;
        // Solid cuboid: I_x = m/3 (h_y^2 + h_z^2), cyclically for the other axes.
        let inertia = Vec3::new(
            mass * (h.y * h.y + h.z * h.z) / 3.0,
            mass * (h.x * h.x + h.z * h.z) / 3.0,
            mass * (h.x * h.x + h.y * h.y) / 3.0,
        );

        Self {
            position,
            orientation: orientation.normalized(),
            linear_velocity: Vec3::ZERO,
            angular_velocity: Vec3::ZERO,
            collider: Collider::cuboid(half_extents),
            friction: 0.7,
            restitution: 0.05,
            linear_damping: 0.04,
            angular_damping: 0.12,
            awake: true,
            kinematic: false,
            inv_mass: inverse_mass,
            inv_inertia_local: Vec3::new(inertia.x.recip(), inertia.y.recip(), inertia.z.recip()),
            sleep_time: 0.0,
        }
    }

    /// Creates an immovable ground plane with a world-space normal after rotation.
    pub fn fixed_plane(position: Vec3, normal: Vec3) -> Self {
        Self::fixed(position, Quat::IDENTITY, Collider::plane(normal))
    }

    /// Creates a box whose pose and velocity are driven by game logic.
    ///
    /// A kinematic body pushes dynamic rigid bodies and particles, but no impulse changes its
    /// own motion. The caller must update its pose and velocities before each simulation step.
    #[allow(dead_code)]
    pub fn kinematic_box(position: Vec3, orientation: Quat, half_extents: Vec3) -> Self {
        assert!(
            half_extents.x > 0.0 && half_extents.y > 0.0 && half_extents.z > 0.0,
            "box half extents must be positive"
        );
        Self {
            position,
            orientation: orientation.normalized(),
            linear_velocity: Vec3::ZERO,
            angular_velocity: Vec3::ZERO,
            collider: Collider::cuboid(half_extents),
            friction: 0.7,
            restitution: 0.05,
            linear_damping: 0.0,
            angular_damping: 0.0,
            awake: true,
            kinematic: true,
            inv_mass: 0.0,
            inv_inertia_local: Vec3::ZERO,
            sleep_time: 0.0,
        }
    }

    fn fixed(position: Vec3, orientation: Quat, collider: Collider) -> Self {
        Self {
            position,
            orientation: orientation.normalized(),
            linear_velocity: Vec3::ZERO,
            angular_velocity: Vec3::ZERO,
            collider,
            friction: 0.85,
            restitution: 0.0,
            linear_damping: 0.0,
            angular_damping: 0.0,
            awake: false,
            kinematic: false,
            inv_mass: 0.0,
            inv_inertia_local: Vec3::ZERO,
            sleep_time: 0.0,
        }
    }

    pub fn is_dynamic(&self) -> bool {
        !self.kinematic && self.inv_mass > 0.0
    }

    pub(crate) fn inverse_mass(&self) -> f32 {
        self.inv_mass
    }

    pub(crate) fn inverse_inertia_world(&self, vector: Vec3) -> Vec3 {
        if self.inv_mass == 0.0 {
            return Vec3::ZERO;
        }
        let local = self.orientation.conjugate().rotate_vec(vector);
        self.orientation
            .rotate_vec(local.component_mul(self.inv_inertia_local))
    }

    /// Applies an impulse at a world-space point relative to the center of mass.
    pub(crate) fn apply_impulse(&mut self, impulse: Vec3, lever_arm: Vec3) {
        if self.inv_mass == 0.0 {
            return;
        }
        self.linear_velocity += impulse * self.inv_mass;
        self.angular_velocity += self.inverse_inertia_world(lever_arm.cross(impulse));
    }

    /// Applies a linear impulse and a matching world-space angular impulse around the centre
    /// of mass. Used by the particle coupling layer; impulses on kinematic bodies are ignored.
    pub(crate) fn apply_contact_impulse(&mut self, linear_impulse: Vec3, angular_impulse: Vec3) {
        if self.inv_mass == 0.0 {
            return;
        }
        self.wake();
        self.linear_velocity += linear_impulse * self.inv_mass;
        self.angular_velocity += self.inverse_inertia_world(angular_impulse);
    }

    pub(crate) fn wake(&mut self) {
        if self.is_dynamic() && !self.awake {
            self.awake = true;
            self.sleep_time = 0.0;
        }
    }

    pub(crate) fn integrate_velocity(&mut self, gravity: Vec3, dt: f32) {
        if !self.awake || self.inv_mass == 0.0 {
            return;
        }
        self.linear_velocity += gravity * dt;
        // Implicit damping remains stable for any positive step.
        self.linear_velocity = self.linear_velocity / (1.0 + self.linear_damping * dt);
        self.angular_velocity = self.angular_velocity / (1.0 + self.angular_damping * dt);
    }

    pub(crate) fn integrate_position(&mut self, dt: f32) {
        if !self.awake || self.inv_mass == 0.0 {
            return;
        }
        self.position += self.linear_velocity * dt;

        let angular_speed = self.angular_velocity.length();
        if angular_speed > 1.0e-7 {
            let delta =
                Quat::from_axis_angle(self.angular_velocity / angular_speed, angular_speed * dt);
            // Angular velocity is expressed in world space, so its increment multiplies on the left.
            self.orientation = (delta * self.orientation).normalized();
        }
    }

    pub(crate) fn sleep_time(&self) -> f32 {
        self.sleep_time
    }

    pub(crate) fn set_sleep_time(&mut self, seconds: f32) {
        self.sleep_time = seconds;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solid_cube_has_the_expected_inverse_inertia() {
        let half_extent = 0.5;
        let mass = 2.0;
        let body = RigidBody::dynamic_box(
            Vec3::ZERO,
            Quat::IDENTITY,
            Vec3::new(half_extent, half_extent, half_extent),
            mass,
        );
        let expected_inertia = mass * (2.0 * half_extent * half_extent) / 3.0;

        assert!((body.inverse_mass() - 0.5).abs() < 1.0e-6);
        assert!((body.inv_inertia_local.x - expected_inertia.recip()).abs() < 1.0e-6);
        assert!((body.inv_inertia_local.y - expected_inertia.recip()).abs() < 1.0e-6);
        assert!((body.inv_inertia_local.z - expected_inertia.recip()).abs() < 1.0e-6);
    }

    #[test]
    fn impulse_at_an_offset_changes_both_linear_and_angular_velocity() {
        let mut body =
            RigidBody::dynamic_box(Vec3::ZERO, Quat::IDENTITY, Vec3::new(0.5, 0.5, 0.5), 1.0);
        body.apply_impulse(Vec3::new(0.0, 1.0, 0.0), Vec3::new(0.5, 0.0, 0.0));

        assert!((body.linear_velocity.y - 1.0).abs() < 1.0e-6);
        assert!(body.angular_velocity.z > 0.5);
    }

    #[test]
    fn angular_velocity_is_expressed_in_world_space() {
        let mut body =
            RigidBody::dynamic_box(Vec3::ZERO, Quat::IDENTITY, Vec3::new(0.5, 0.5, 0.5), 1.0);
        body.orientation =
            Quat::from_axis_angle(Vec3::new(0.0, 0.0, 1.0), std::f32::consts::FRAC_PI_2);
        body.angular_velocity = Vec3::new(0.0, 0.0, 2.0);
        body.integrate_position(std::f32::consts::FRAC_PI_4);

        // The initial quarter turn puts local X on +Y; the world-space Z increment then
        // rotates it a further quarter turn to -X.
        let local_x = body.orientation.rotate_vec(Vec3::new(1.0, 0.0, 0.0));
        assert!((local_x.x + 1.0).abs() < 1.0e-5);
        assert!(local_x.y.abs() < 1.0e-4);
    }
}
