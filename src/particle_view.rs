//! Shared display-mode contract between the simulation editor and the particle renderer.
//!
//! This module is intentionally data-only: the editor decides which representation the user
//! wants, while the renderer owns every pipeline and GPU buffer that draws it.

/// Which representation of the DEM particles is drawn in the main particle scene.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ParticleDisplayMode {
    /// GPU-driven hybrid soil: solid 3D clods for dense groups and lightweight 2D billboards
    /// for isolated/sparse grains. Physical UV/faceted sphere meshes are hidden.
    #[default]
    Hybrid,
    /// Debug view: the original physical sphere/rock meshes only.
    Spheres,
    /// Both the hybrid representation and the original physical sphere/rock meshes.
    Both,
}

impl ParticleDisplayMode {
    pub const ALL: [Self; 3] = [Self::Hybrid, Self::Spheres, Self::Both];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Hybrid => "Hybrid",
            Self::Spheres => "Spheres",
            Self::Both => "Both",
        }
    }

    /// Whether the hybrid clod/billboard representation should be rendered.
    pub const fn shows_hybrid(self) -> bool {
        matches!(self, Self::Hybrid | Self::Both)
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
        assert!(ParticleDisplayMode::Hybrid.shows_hybrid());
        assert!(!ParticleDisplayMode::Hybrid.shows_spheres());
        assert!(!ParticleDisplayMode::Spheres.shows_hybrid());
        assert!(ParticleDisplayMode::Spheres.shows_spheres());
        assert!(ParticleDisplayMode::Both.shows_hybrid());
        assert!(ParticleDisplayMode::Both.shows_spheres());
        assert_eq!(ParticleDisplayMode::default(), ParticleDisplayMode::Hybrid);
    }
}
