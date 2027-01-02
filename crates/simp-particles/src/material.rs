//! Physical soil-material definitions shared by the CPU and GPU DEM paths.

/// Parameters of one bulk granular material, including its cohesive bond law.
///
/// The model describes soil, sand, wet sand or gravel, not a visual texture. Render-side
/// presets live in the application crate and never change these values. `cohesion` is the
/// nominal tensile stress of a grain/grain contact in pascals; the solver multiplies it by
/// the projected contact area of the two grains. `damping` is an additional dimensionless
/// dashpot ratio on top of the restitution-derived normal damping.
///
/// The `bond_*` fields describe the material bridges that turn a set of grains into a
/// cohesive soil clod. They use bulk-material units (pascals and a damping ratio) and are
/// converted to per-bond spring constants from the bond geometry in
/// [`crate::bond::BondStiffness`]. Setting `bond_modulus` or the strengths to zero disables
/// bonds, which is the intended behaviour for clean gravel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SoilMaterial {
    /// Solid grain density in kg/m³.
    pub density: f32,
    /// Coefficient of friction while a contact sticks (Coulomb static limit).
    pub static_friction: f32,
    /// Coefficient of friction while a contact is already sliding.
    pub dynamic_friction: f32,
    /// Target normal restitution of an isolated collision in `0..=1`.
    pub restitution: f32,
    /// Nominal grain/grain cohesion in pascals (N/m²); zero for clean gravel.
    pub cohesion: f32,
    /// Linear normal contact stiffness in N/m.
    pub stiffness: f32,
    /// Additional contact damping ratio in `0..=1`, added to the restitution damping.
    pub damping: f32,
    /// Dimensionless rolling-resistance coefficient opposing relative spin at a contact.
    pub rolling_resistance: f32,
    /// Velocity-proportional air drag in 1/s.
    pub linear_drag: f32,
    /// Young's modulus of a cohesive bridge between two bonded grains, in pascals (N/m²).
    pub bond_modulus: f32,
    /// Tensile strength of a cohesive bridge, in pascals.
    pub bond_tensile_strength: f32,
    /// Compressive strength of a cohesive bridge, in pascals.
    pub bond_compressive_strength: f32,
    /// Shear strength of a cohesive bridge, in pascals.
    pub bond_shear_strength: f32,
    /// Additional damping ratio for the axial and rotational bond springs in `0..=1`.
    pub bond_damping: f32,
}

impl SoilMaterial {
    /// Granular loam used by the interactive demo: damp, cohesive and slightly rough.
    pub const DRY_SOIL: Self = Self {
        density: 1_600.0,
        static_friction: 0.85,
        dynamic_friction: 0.65,
        restitution: 0.0,
        cohesion: 600.0,
        stiffness: 36_000.0,
        damping: 0.18,
        rolling_resistance: 0.45,
        linear_drag: 0.02,
        bond_modulus: 1_000_000.0,
        bond_tensile_strength: 80_000.0,
        bond_compressive_strength: 320_000.0,
        bond_shear_strength: 55_000.0,
        bond_damping: 0.20,
    };

    /// Clean, cohesionless dry sand: lower stiffness, faster slip and little rolling loss.
    pub const DRY_SAND: Self = Self {
        density: 1_550.0,
        static_friction: 0.52,
        dynamic_friction: 0.37,
        restitution: 0.08,
        cohesion: 12.0,
        stiffness: 32_000.0,
        damping: 0.035,
        rolling_resistance: 0.08,
        linear_drag: 0.02,
        bond_modulus: 350_000.0,
        bond_tensile_strength: 8_000.0,
        bond_compressive_strength: 30_000.0,
        bond_shear_strength: 4_000.0,
        bond_damping: 0.25,
    };

    /// Moist sand: denser, stiffer, much more cohesive and more resistant to rolling.
    pub const WET_SAND: Self = Self {
        density: 1_900.0,
        static_friction: 0.70,
        dynamic_friction: 0.48,
        restitution: 0.03,
        cohesion: 1_200.0,
        stiffness: 42_000.0,
        damping: 0.10,
        rolling_resistance: 0.22,
        linear_drag: 0.02,
        bond_modulus: 2_000_000.0,
        bond_tensile_strength: 90_000.0,
        bond_compressive_strength: 360_000.0,
        bond_shear_strength: 45_000.0,
        bond_damping: 0.30,
    };

    /// Clean crushed gravel: angular, stronger elastic rebound and no cohesion.
    pub const GRAVEL: Self = Self {
        density: 1_700.0,
        static_friction: 0.62,
        dynamic_friction: 0.43,
        restitution: 0.16,
        cohesion: 0.0,
        stiffness: 40_000.0,
        damping: 0.03,
        rolling_resistance: 0.14,
        linear_drag: 0.02,
        bond_modulus: 0.0,
        bond_tensile_strength: 0.0,
        bond_compressive_strength: 0.0,
        bond_shear_strength: 0.0,
        bond_damping: 0.0,
    };

    /// Mass of a solid sphere with `radius` made from this material.
    pub fn mass_for_radius(&self, radius: f32) -> f32 {
        (4.0 / 3.0) * std::f32::consts::PI * radius * radius * radius * self.density
    }

    /// Damping ratio that gives the requested restitution for a linear spring-dashpot contact.
    fn restitution_damping_ratio(&self) -> f32 {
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

    /// Effective contact damping ratio used by the spring-dashpot normal law.
    ///
    /// Restitution gives the target rebound of an isolated collision. `damping` adds
    /// viscoelastic loss on top of it so a wet, quiet pile can dissipate small oscillations
    /// without pretending to be more elastic. The total is clamped to critical damping.
    pub fn damping_ratio(&self) -> f32 {
        (self.restitution_damping_ratio() + self.damping).clamp(0.0, 1.0)
    }

    /// Dashpot coefficient for a contact with the given reduced mass.
    pub fn normal_damping(&self, reduced_mass: f32) -> f32 {
        2.0 * self.damping_ratio() * (self.stiffness * reduced_mass).sqrt()
    }

    /// Backward-Euler spring/dashpot response, evaluated at the end of the contact step.
    /// This damps the numerical rebound of stiff, densely coordinated contacts.
    pub fn contact_force(&self, penetration: f32, speed: f32, mass: f32, dt: f32) -> f32 {
        let c = self.normal_damping(mass);
        let denominator = 1.0 + (c * dt + self.stiffness * dt * dt) / mass;
        ((self.stiffness * penetration - (c + self.stiffness * dt) * speed) / denominator).max(0.0)
    }

    /// A rigid boundary is stiffer than two compliant grains in contact.
    pub fn boundary_contact_force(&self, penetration: f32, speed: f32, mass: f32, dt: f32) -> f32 {
        Self {
            stiffness: self.stiffness * 2.0,
            ..*self
        }
        .contact_force(penetration, speed, mass, dt)
    }

    /// Nominal cohesive force of two touching grains with the smaller grain radius.
    pub fn cohesion_force(&self, radius: f32) -> f32 {
        self.cohesion * std::f32::consts::PI * radius * radius
    }

    /// Whether this material can hold particles in a bonded soil clod.
    pub fn forms_bonds(&self) -> bool {
        self.bond_modulus > 0.0 && self.bond_tensile_strength > 0.0
    }

    /// Panics when a material would produce NaN or a non-dissipative simulation.
    pub fn validate(&self) {
        assert!(
            self.density.is_finite() && self.density > 0.0,
            "particle density must be positive"
        );
        assert!(
            self.stiffness.is_finite() && self.stiffness > 0.0,
            "contact stiffness must be positive"
        );
        assert!(
            self.static_friction.is_finite() && self.static_friction >= 0.0,
            "static friction must be finite and non-negative"
        );
        assert!(
            self.dynamic_friction.is_finite() && self.dynamic_friction >= 0.0,
            "dynamic friction must be finite and non-negative"
        );
        assert!(
            self.dynamic_friction <= self.static_friction,
            "dynamic friction must not exceed static friction"
        );
        assert!(
            self.restitution.is_finite() && (0.0..=1.0).contains(&self.restitution),
            "restitution must be in 0..=1"
        );
        assert!(
            self.cohesion.is_finite() && self.cohesion >= 0.0,
            "cohesion must be finite and non-negative"
        );
        assert!(
            self.damping.is_finite() && (0.0..=1.0).contains(&self.damping),
            "contact damping must be in 0..=1"
        );
        assert!(
            self.rolling_resistance.is_finite() && (0.0..=1.0).contains(&self.rolling_resistance),
            "rolling resistance must be in 0..=1"
        );
        assert!(
            self.linear_drag.is_finite() && self.linear_drag >= 0.0,
            "linear drag must be finite and non-negative"
        );
        assert!(
            self.bond_modulus.is_finite() && self.bond_modulus >= 0.0,
            "bond modulus must be finite and non-negative"
        );
        assert!(
            self.bond_tensile_strength.is_finite() && self.bond_tensile_strength >= 0.0,
            "bond tensile strength must be finite and non-negative"
        );
        assert!(
            self.bond_compressive_strength.is_finite() && self.bond_compressive_strength >= 0.0,
            "bond compressive strength must be finite and non-negative"
        );
        assert!(
            self.bond_shear_strength.is_finite() && self.bond_shear_strength >= 0.0,
            "bond shear strength must be finite and non-negative"
        );
        assert!(
            self.bond_damping.is_finite() && (0.0..=1.0).contains(&self.bond_damping),
            "bond damping must be in 0..=1"
        );
        assert!(
            !self.forms_bonds()
                || (self.bond_compressive_strength > 0.0 && self.bond_shear_strength > 0.0),
            "a bond-forming material needs positive compressive and shear strength"
        );
    }
}

impl Default for SoilMaterial {
    fn default() -> Self {
        Self::DRY_SOIL
    }
}

/// Built-in granular media. Visual material presets are deliberately a separate concept.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SoilPreset {
    DrySoil,
    DrySand,
    WetSand,
    Gravel,
}

impl SoilPreset {
    pub const ALL: [Self; 4] = [Self::DrySoil, Self::DrySand, Self::WetSand, Self::Gravel];

    pub fn material(self) -> SoilMaterial {
        match self {
            Self::DrySoil => SoilMaterial::DRY_SOIL,
            Self::DrySand => SoilMaterial::DRY_SAND,
            Self::WetSand => SoilMaterial::WET_SAND,
            Self::Gravel => SoilMaterial::GRAVEL,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::DrySoil => "Dry soil",
            Self::DrySand => "Dry sand",
            Self::WetSand => "Wet sand",
            Self::Gravel => "Gravel",
        }
    }
}

/// Backwards-compatible name used by older particle integrations.
pub type ParticleMaterial = SoilMaterial;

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
    fn soil_material_defaults_expose_every_physical_parameter() {
        let material = SoilMaterial::default();
        material.validate();

        assert_close(material.mass_for_radius(0.06), 1.447_641, 1.0e-5);
        assert_close(material.density, 1_600.0, 0.0);
        assert!(material.static_friction > material.dynamic_friction);
        assert!(material.cohesion > 0.0);
        assert!(material.rolling_resistance > 0.0);
        assert!(material.damping_ratio() >= material.restitution_damping_ratio());
    }

    #[test]
    fn damping_ratio_matches_restitution_conventions() {
        let elastic = SoilMaterial {
            restitution: 1.0,
            damping: 0.0,
            ..SoilMaterial::DRY_SOIL
        };
        let no_bounce = SoilMaterial {
            restitution: 0.0,
            damping: 0.0,
            ..SoilMaterial::DRY_SOIL
        };

        assert!(elastic.damping_ratio().abs() < 1.0e-6);
        assert!(no_bounce.damping_ratio() > 0.99);
        assert!(SoilMaterial::default().damping_ratio() > 0.4);
        assert_eq!(
            SoilMaterial::default().damping_ratio(),
            SoilMaterial::DRY_SOIL.damping_ratio()
        );
    }

    #[test]
    fn soil_presets_are_valid_distinct_and_order_friction_correctly() {
        let mut densities = Vec::new();
        for preset in SoilPreset::ALL {
            let material = preset.material();
            material.validate();
            assert!(!preset.name().is_empty());
            assert!(material.static_friction >= material.dynamic_friction);
            densities.push(material.density);
        }
        let presets = std::hint::black_box(SoilPreset::ALL);
        let dry_soil = presets[0].material();
        let dry_sand = presets[1].material();
        let wet_sand = presets[2].material();
        assert!(wet_sand.density > dry_sand.density);
        assert!(wet_sand.cohesion > dry_soil.cohesion);
        assert!(dry_sand.cohesion < dry_soil.cohesion);
        assert_eq!(SoilMaterial::GRAVEL.cohesion, 0.0);
        assert!(densities.windows(2).any(|pair| pair[0] != pair[1]));
        assert!(dry_soil.forms_bonds());
        assert!(dry_sand.forms_bonds());
        assert!(wet_sand.forms_bonds());
        assert!(!SoilMaterial::GRAVEL.forms_bonds());
        assert!(wet_sand.bond_tensile_strength > dry_soil.bond_tensile_strength);
        assert!(dry_soil.bond_tensile_strength > dry_sand.bond_tensile_strength);
        assert!(wet_sand.bond_modulus >= dry_soil.bond_modulus);
    }

    #[test]
    #[should_panic(expected = "dynamic friction")]
    fn dynamic_friction_cannot_exceed_static_friction() {
        SoilMaterial {
            static_friction: 0.2,
            dynamic_friction: 0.3,
            ..SoilMaterial::DRY_SOIL
        }
        .validate();
    }
}
