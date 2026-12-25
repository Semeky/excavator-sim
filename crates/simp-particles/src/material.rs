//! Material parameters for granular DEM contacts.

/// Properties shared by all particles in a [`crate::ParticleWorld`].
///
/// The defaults describe a dry, slightly damped sandy soil. Stiffness is deliberately in a
/// game-friendly range: real soil grains are orders of magnitude stiffer, which would demand
/// sub-millisecond time steps for a pile of thousands of grains.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ParticleMaterial {
    /// Solid grain density in kg/m³. Mass follows from `density * sphere volume`.
    pub density: f32,
    /// Linear normal contact stiffness in N/m.
    pub normal_stiffness: f32,
    /// Coulomb friction coefficient used for particle/particle and particle/solid contacts.
    pub friction: f32,
    /// Target restitution for a free two-particle collision, in `0..=1`.
    pub restitution: f32,
    /// Velocity-proportional air drag in 1/s.
    pub linear_drag: f32,
}

impl ParticleMaterial {
    /// Dry sandy soil used by the demo and by the default material.
    pub const DRY_SOIL: Self = Self {
        density: 1_600.0,
        normal_stiffness: 36_000.0,
        friction: 0.25,
        restitution: 0.12,
        linear_drag: 0.02,
    };

    /// Mass of a solid sphere with `radius` made from this material.
    pub fn mass_for_radius(&self, radius: f32) -> f32 {
        (4.0 / 3.0) * std::f32::consts::PI * radius * radius * radius * self.density
    }

    /// Damping ratio that gives the requested restitution for a linear spring-dashpot contact.
    pub(crate) fn damping_ratio(&self) -> f32 {
        if self.restitution <= 0.0 {
            return 1.0;
        }
        if self.restitution >= 1.0 {
            return 0.0;
        }
        let restitution = self.restitution.clamp(0.001, 0.999_999);
        let log_e = restitution.ln();
        -log_e / (std::f32::consts::PI * std::f32::consts::PI + log_e * log_e).sqrt()
    }

    /// Dashpot coefficient for a contact with the given reduced mass.
    pub(crate) fn normal_damping(&self, reduced_mass: f32) -> f32 {
        2.0 * self.damping_ratio() * (self.normal_stiffness * reduced_mass).sqrt()
    }

    /// Panics when a material would produce NaN or a non-dissipative simulation.
    pub fn validate(&self) {
        assert!(
            self.density.is_finite() && self.density > 0.0,
            "particle density must be positive"
        );
        assert!(
            self.normal_stiffness.is_finite() && self.normal_stiffness > 0.0,
            "normal stiffness must be positive"
        );
        assert!(
            self.friction.is_finite() && self.friction >= 0.0,
            "friction must be finite and non-negative"
        );
        assert!(
            self.restitution.is_finite() && (0.0..=1.0).contains(&self.restitution),
            "restitution must be in 0..=1"
        );
        assert!(
            self.linear_drag.is_finite() && self.linear_drag >= 0.0,
            "linear drag must be finite and non-negative"
        );
    }
}

impl Default for ParticleMaterial {
    fn default() -> Self {
        Self::DRY_SOIL
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(actual: f32, expected: f32, tolerance: f32) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "expected {expected}, got {actual}"
        );
    }

    #[test]
    fn dry_soil_defaults_are_valid_and_a_sphere_mass_uses_density() {
        let material = ParticleMaterial::default();
        material.validate();

        assert_close(material.mass_for_radius(0.06), 1.447_641, 1.0e-5);
        assert_close(material.density, 1_600.0, 0.0);
    }

    #[test]
    fn damping_ratio_matches_restitution_conventions() {
        let elastic = ParticleMaterial {
            restitution: 1.0,
            ..ParticleMaterial::DRY_SOIL
        };
        let no_bounce = ParticleMaterial {
            restitution: 0.0,
            ..ParticleMaterial::DRY_SOIL
        };

        assert!(elastic.damping_ratio().abs() < 1.0e-6);
        assert!(no_bounce.damping_ratio() > 0.99);
        assert!(ParticleMaterial::default().damping_ratio() > 0.4);
    }
}
