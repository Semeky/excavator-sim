//! A translational soft-sphere particle, laid out for direct GPU upload.

use crate::material::ParticleMaterial;
use bytemuck::{Pod, Zeroable};

/// A spherical soil grain in the DEM simulation.
///
/// The 32-byte `#[repr(C)]` layout is shared with the WGSL compute and render shaders:
/// `position` is at byte 0, `radius` at 12, `velocity` at 16 and `mass` at 28.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct Particle {
    pub position: [f32; 3],
    pub radius: f32,
    pub velocity: [f32; 3],
    pub mass: f32,
}

const _: () = {
    assert!(std::mem::size_of::<Particle>() == 32);
    assert!(std::mem::offset_of!(Particle, position) == 0);
    assert!(std::mem::offset_of!(Particle, radius) == 12);
    assert!(std::mem::offset_of!(Particle, velocity) == 16);
    assert!(std::mem::offset_of!(Particle, mass) == 28);
};

impl Particle {
    /// Creates a spherical particle with positive radius and mass.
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
        }
    }

    /// Creates a resting sphere whose mass follows from the material density.
    pub fn from_material(position: [f32; 3], radius: f32, material: &ParticleMaterial) -> Self {
        Self::new(position, [0.0; 3], radius, material.mass_for_radius(radius))
    }

    pub fn speed(&self) -> f32 {
        (self.velocity[0] * self.velocity[0]
            + self.velocity[1] * self.velocity[1]
            + self.velocity[2] * self.velocity[2])
            .sqrt()
    }

    pub fn kinetic_energy(&self) -> f32 {
        0.5 * self.mass * self.velocity.iter().map(|v| v * v).sum::<f32>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn particle_layout_is_gpu_friendly_and_mass_is_derived_from_material() {
        let particle = Particle::from_material([1.0, 2.0, 3.0], 0.05, &ParticleMaterial::default());

        assert_eq!(std::mem::size_of::<Particle>(), 32);
        assert_eq!(particle.radius, 0.05);
        assert_eq!(particle.velocity, [0.0; 3]);
        assert!((particle.mass - 0.837_758).abs() < 1.0e-4);
    }

    #[test]
    fn speed_and_kinetic_energy_match_the_translational_definition() {
        let particle = Particle::new([0.0; 3], [3.0, 0.0, 4.0], 0.05, 2.0);
        assert_eq!(particle.speed(), 5.0);
        assert_eq!(particle.kinetic_energy(), 25.0);
    }

    #[test]
    #[should_panic(expected = "radius")]
    fn radius_must_be_positive() {
        let _ = Particle::new([0.0; 3], [0.0; 3], 0.0, 1.0);
    }
}
