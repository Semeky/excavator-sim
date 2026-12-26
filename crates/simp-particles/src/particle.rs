//! A clump-shaped soil grain with a sphere contact proxy, laid out for direct GPU upload.

use crate::clump::mix32;
use crate::material::SoilMaterial;
use bytemuck::{Pod, Zeroable};

/// Ratio of a solid sphere's moment of inertia to `mass * radius²`.
pub const SPHERE_INERTIA_FACTOR: f32 = 0.4;

/// A soil grain in the DEM simulation.
///
/// `radius` is the conservative spherical contact proxy. The visible grain is a clump of
/// overlapping spheres described by `clump_seed`; it fits inside that proxy. `orientation`
/// follows the angular state, so clumps roll and tumble instead of keeping a frozen pose.
/// The 64-byte `#[repr(C)]` layout is shared with the WGSL compute and render shaders.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct Particle {
    pub position: [f32; 3],
    /// Bounding contact radius of the clump in metres.
    pub radius: f32,
    pub velocity: [f32; 3],
    pub mass: f32,
    /// Unit quaternion `[x, y, z, w]` rotating clump-local axes into world space.
    pub orientation: [f32; 4],
    /// World-space angular velocity in radians per second.
    pub angular_velocity: [f32; 3],
    /// Stable entropy for the render-side clump lobes and their placement.
    pub clump_seed: u32,
}

const _: () = {
    assert!(std::mem::size_of::<Particle>() == 64);
    assert!(std::mem::offset_of!(Particle, position) == 0);
    assert!(std::mem::offset_of!(Particle, radius) == 12);
    assert!(std::mem::offset_of!(Particle, velocity) == 16);
    assert!(std::mem::offset_of!(Particle, mass) == 28);
    assert!(std::mem::offset_of!(Particle, orientation) == 32);
    assert!(std::mem::offset_of!(Particle, angular_velocity) == 48);
    assert!(std::mem::offset_of!(Particle, clump_seed) == 60);
};

impl Default for Particle {
    fn default() -> Self {
        Self {
            position: [0.0; 3],
            radius: 1.0,
            velocity: [0.0; 3],
            mass: 1.0,
            orientation: [0.0, 0.0, 0.0, 1.0],
            angular_velocity: [0.0; 3],
            clump_seed: 0,
        }
    }
}

impl Particle {
    /// Creates a spherical contact proxy with an identity orientation and no spin.
    pub fn new(position: [f32; 3], velocity: [f32; 3], radius: f32, mass: f32) -> Self {
        assert!(
            position.iter().all(|component| component.is_finite())
                && velocity.iter().all(|component| component.is_finite()),
            "particle position and velocity must be finite"
        );
        assert!(
            radius.is_finite() && radius > 0.0,
            "particle radius must be positive"
        );
        assert!(
            mass.is_finite() && mass > 0.0,
            "particle mass must be positive"
        );
        Self {
            position,
            radius,
            velocity,
            mass,
            ..Self::default()
        }
    }

    /// Creates a resting sphere whose mass follows from the material density.
    pub fn from_material(position: [f32; 3], radius: f32, material: &SoilMaterial) -> Self {
        Self::new(position, [0.0; 3], radius, material.mass_for_radius(radius))
    }

    /// Assigns a deterministic clump seed and its matching initial orientation.
    pub fn with_clump_seed(mut self, seed: u32) -> Self {
        self.clump_seed = seed;
        self.orientation = orientation_from_seed(seed);
        self
    }

    pub fn speed(&self) -> f32 {
        vector_length(self.velocity)
    }

    pub fn angular_speed(&self) -> f32 {
        vector_length(self.angular_velocity)
    }

    /// Moment of inertia of the conservative spherical contact proxy in kg·m².
    pub fn inertia(&self) -> f32 {
        SPHERE_INERTIA_FACTOR * self.mass * self.radius * self.radius
    }

    pub fn inverse_inertia(&self) -> f32 {
        self.inertia().recip()
    }

    /// Velocity of the grain at a world-space lever from its centre.
    pub fn contact_velocity(&self, lever: [f32; 3]) -> [f32; 3] {
        vector_add(self.velocity, vector_cross(self.angular_velocity, lever))
    }

    pub fn kinetic_energy(&self) -> f32 {
        0.5 * self.mass * dot(self.velocity, self.velocity)
            + 0.5 * self.inertia() * dot(self.angular_velocity, self.angular_velocity)
    }

    /// Advances the orientation by a world-space angular velocity and renormalizes it.
    pub fn integrate_orientation(&mut self, dt: f32) {
        let angular_speed = self.angular_speed();
        if angular_speed <= 1.0e-8 {
            self.orientation = normalized_quaternion(self.orientation);
            return;
        }
        let [qx, qy, qz, qw] = self.orientation;
        let [wx, wy, wz] = self.angular_velocity;
        let half_dt = 0.5 * dt;
        // q_dot = 0.5 * (omega, 0) * q, with omega expressed in world axes.
        let spin_x = wx * qw + wy * qz - wz * qy;
        let spin_y = wy * qw + wz * qx - wx * qz;
        let spin_z = wz * qw + wx * qy - wy * qx;
        let spin_w = -(wx * qx + wy * qy + wz * qz);
        self.orientation = normalized_quaternion([
            qx + spin_x * half_dt,
            qy + spin_y * half_dt,
            qz + spin_z * half_dt,
            qw + spin_w * half_dt,
        ]);
    }
}

/// Builds a unit quaternion from three uniform hash angles. The result is deterministic
/// and never has zero length.
pub fn orientation_from_seed(seed: u32) -> [f32; 4] {
    let yaw = f32_from_bits(seed, 0) * std::f32::consts::TAU;
    let pitch = (f32_from_bits(seed, 11) - 0.5) * std::f32::consts::PI;
    let roll = f32_from_bits(seed, 22) * std::f32::consts::TAU;
    let (sy, cy) = (yaw * 0.5).sin_cos();
    let (sp, cp) = (pitch * 0.5).sin_cos();
    let (sr, cr) = (roll * 0.5).sin_cos();
    // Rz(roll) * Ry(pitch) * Rx(yaw), expanded into a unit quaternion.
    normalized_quaternion([
        cy * sp * cr + sy * cp * sr,
        sy * cp * cr - cy * sp * sr,
        cy * cp * sr - sy * sp * cr,
        cy * cp * cr + sy * sp * sr,
    ])
}

fn f32_from_bits(seed: u32, shift: u32) -> f32 {
    let value = mix32(seed.rotate_left(shift) ^ shift.wrapping_mul(0x9E37_79B9)) & 0x00FF_FFFF;
    value as f32 / 16_777_215.0
}

fn normalized_quaternion(quaternion: [f32; 4]) -> [f32; 4] {
    let length_squared = quaternion.iter().map(|value| value * value).sum::<f32>();
    if length_squared <= 1.0e-20 {
        return [0.0, 0.0, 0.0, 1.0];
    }
    let inverse_length = length_squared.sqrt().recip();
    quaternion.map(|value| value * inverse_length)
}

fn vector_length(vector: [f32; 3]) -> f32 {
    dot(vector, vector).sqrt()
}

fn dot(first: [f32; 3], second: [f32; 3]) -> f32 {
    first[0] * second[0] + first[1] * second[1] + first[2] * second[2]
}

fn vector_add(first: [f32; 3], second: [f32; 3]) -> [f32; 3] {
    [
        first[0] + second[0],
        first[1] + second[1],
        first[2] + second[2],
    ]
}

fn vector_cross(first: [f32; 3], second: [f32; 3]) -> [f32; 3] {
    [
        first[1] * second[2] - first[2] * second[1],
        first[2] * second[0] - first[0] * second[2],
        first[0] * second[1] - first[1] * second[0],
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn particle_layout_is_gpu_friendly_and_mass_is_derived_from_material() {
        let particle = Particle::from_material([1.0, 2.0, 3.0], 0.05, &SoilMaterial::default());

        assert_eq!(std::mem::size_of::<Particle>(), 64);
        assert_eq!(particle.radius, 0.05);
        assert_eq!(particle.velocity, [0.0; 3]);
        assert_eq!(particle.orientation, [0.0, 0.0, 0.0, 1.0]);
        assert_eq!(particle.angular_velocity, [0.0; 3]);
        assert!((particle.mass - 0.837_758).abs() < 1.0e-4);
    }

    #[test]
    fn speed_and_kinetic_energy_include_spin() {
        let mut particle = Particle::new([0.0; 3], [3.0, 0.0, 4.0], 0.05, 2.0);
        particle.angular_velocity = [0.0, 6.0, 8.0];
        assert_eq!(particle.speed(), 5.0);
        assert_eq!(particle.angular_speed(), 10.0);
        let inertia = 0.4 * 2.0 * 0.05 * 0.05;
        assert!((particle.inertia() - inertia).abs() < 1.0e-8);
        assert!((particle.kinetic_energy() - (25.0 + 0.5 * inertia * 100.0)).abs() < 1.0e-4);
    }

    #[test]
    fn seeded_orientations_and_clumps_are_reproducible_and_unit_length() {
        let first = orientation_from_seed(17);
        assert_eq!(first, orientation_from_seed(17));
        let length = first.iter().map(|value| value * value).sum::<f32>().sqrt();
        assert!((length - 1.0).abs() < 1.0e-5);
        assert_ne!(
            crate::clump_seed_for_index(1),
            crate::clump_seed_for_index(2)
        );

        let mut particle = Particle::default().with_clump_seed(17);
        let initial = particle.orientation;
        particle.angular_velocity = [0.0, 2.0, 0.0];
        particle.integrate_orientation(0.1);
        assert_ne!(particle.orientation, initial);
        let length = particle
            .orientation
            .iter()
            .map(|value| value * value)
            .sum::<f32>()
            .sqrt();
        assert!((length - 1.0).abs() < 1.0e-5);
    }

    #[test]
    fn radius_must_be_positive() {
        let result = std::panic::catch_unwind(|| {
            let _ = Particle::new([0.0; 3], [0.0; 3], 0.0, 1.0);
        });
        assert!(result.is_err());
    }
}
