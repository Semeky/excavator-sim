//! Shared display-mode contract between the simulation editor and the particle renderer.
//!
//! This module is intentionally data-only: the editor decides which representation the user
//! wants, while the renderer owns every pipeline and GPU buffer that draws it.

/// Which representation of the DEM particles is drawn in the main particle scene.
///
/// The three modes are mutually exclusive and numbered in the editor:
/// `1` shows only the rendered soil, `2` only the physical debug spheres, and `3` both.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ParticleDisplayMode {
    /// Mode 1: only the GPU-driven soil representation — solid 3D clods for dense groups and
    /// lightweight 2D billboards for isolated/sparse grains. Physical sphere meshes are hidden.
    #[default]
    Soil,
    /// Mode 2: only the original physical sphere/rock meshes (debug view).
    Spheres,
    /// Mode 3: both the soil representation and the original physical sphere/rock meshes.
    Both,
}

impl ParticleDisplayMode {
    pub const ALL: [Self; 3] = [Self::Soil, Self::Spheres, Self::Both];

    /// Number key that selects this display mode directly.
    pub const fn shortcut_key(self) -> char {
        match self {
            Self::Soil => '1',
            Self::Spheres => '2',
            Self::Both => '3',
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Soil => "Soil",
            Self::Spheres => "Spheres",
            Self::Both => "Both",
        }
    }

    /// Whether the rendered soil (clods and billboards) should be visible.
    pub const fn shows_soil(self) -> bool {
        matches!(self, Self::Soil | Self::Both)
    }

    /// Whether the original physical sphere/rock meshes should be rendered.
    pub const fn shows_spheres(self) -> bool {
        matches!(self, Self::Spheres | Self::Both)
    }
}

#[cfg(test)]
mod tests {
    use super::ParticleDisplayMode;

    #[test]
    fn display_modes_map_to_their_expected_representations() {
        assert!(ParticleDisplayMode::Soil.shows_soil());
        assert!(!ParticleDisplayMode::Soil.shows_spheres());
        assert!(!ParticleDisplayMode::Spheres.shows_soil());
        assert!(ParticleDisplayMode::Spheres.shows_spheres());
        assert!(ParticleDisplayMode::Both.shows_soil());
        assert!(ParticleDisplayMode::Both.shows_spheres());
        assert_eq!(ParticleDisplayMode::default(), ParticleDisplayMode::Soil);
    }

    #[test]
    fn number_keys_follow_the_soil_spheres_both_order() {
        assert_eq!(
            ParticleDisplayMode::ALL,
            [
                ParticleDisplayMode::Soil,
                ParticleDisplayMode::Spheres,
                ParticleDisplayMode::Both,
            ]
        );
        for (index, mode) in ParticleDisplayMode::ALL.into_iter().enumerate() {
            assert_eq!(mode.shortcut_key(), char::from(b'1' + index as u8));
        }
        assert_eq!(ParticleDisplayMode::Soil.label(), "Soil");
        assert_eq!(ParticleDisplayMode::Spheres.label(), "Spheres");
        assert_eq!(ParticleDisplayMode::Both.label(), "Both");
    }
}
