//! Renderer-only appearance data for DEM particles.
//!
//! Physics owns positions, velocities, radii and contact forces. This module never reads or
//! changes those simulation rules: it deterministically maps a particle index to a visual
//! material and a compact per-instance appearance record. The GPU consumes the same records
//! through storage buffers, so the CPU and GPU DEM backends share one rendering path.

use bytemuck::{Pod, Zeroable};
use std::mem::size_of;

pub const PARTICLE_MATERIAL_COUNT: usize = 4;
pub const PARTICLE_MESH_FAMILY_COUNT: usize = 2;
pub const PARTICLE_LOD_COUNT: usize = 3;
pub const PARTICLE_BUCKET_COUNT: usize = PARTICLE_LOD_COUNT * PARTICLE_MESH_FAMILY_COUNT;

/// Number of dust billboards kept alive by the renderer-owned effect simulation.
pub const DUST_CAPACITY: usize = 2_048;
/// Upper bound on newly emitted dust particles per rendered frame.
pub const MAX_DUST_EMISSIONS_PER_FRAME: u32 = 48;

#[cfg(test)]
pub const PARTICLE_MATERIAL_NAMES: [&str; PARTICLE_MATERIAL_COUNT] =
    ["Sand", "Soil", "Gravel", "Stone"];

/// Material preset authored in sRGB. The GPU palette stores linear-light values.
#[derive(Clone, Copy, Debug)]
pub struct ParticleMaterialDefinition {
    pub primary_srgb: [u8; 3],
    pub secondary_srgb: [u8; 3],
    pub dust_srgb: [u8; 3],
    pub roughness: f32,
    pub metallic: f32,
    pub roughness_variation: f32,
    pub dust_opacity: f32,
    pub size_min: f32,
    pub size_max: f32,
    pub min_flatness: f32,
}

/// Four dry-ground looks. The entries are deliberately distinct in hue, roughness and grain
/// size; all sizes stay at or below one physical radius so appearance never inflates the DEM
/// collision volume.
pub const MATERIAL_DEFINITIONS: [ParticleMaterialDefinition; PARTICLE_MATERIAL_COUNT] = [
    ParticleMaterialDefinition {
        primary_srgb: [0xC9, 0xA8, 0x78],
        secondary_srgb: [0x9C, 0x7A, 0x52],
        dust_srgb: [0xDE, 0xCA, 0xAB],
        roughness: 0.84,
        metallic: 0.0,
        roughness_variation: 0.14,
        dust_opacity: 0.22,
        size_min: 0.44,
        size_max: 0.68,
        min_flatness: 0.78,
    },
    ParticleMaterialDefinition {
        primary_srgb: [0x7C, 0x54, 0x37],
        secondary_srgb: [0x4C, 0x35, 0x27],
        dust_srgb: [0xBB, 0xA3, 0x86],
        roughness: 0.93,
        metallic: 0.0,
        roughness_variation: 0.07,
        dust_opacity: 0.27,
        size_min: 0.70,
        size_max: 0.94,
        min_flatness: 0.70,
    },
    ParticleMaterialDefinition {
        primary_srgb: [0x92, 0x8F, 0x86],
        secondary_srgb: [0x63, 0x62, 0x5F],
        dust_srgb: [0xBD, 0xB5, 0xA6],
        roughness: 0.68,
        metallic: 0.03,
        roughness_variation: 0.18,
        dust_opacity: 0.21,
        size_min: 0.78,
        size_max: 0.99,
        min_flatness: 0.54,
    },
    ParticleMaterialDefinition {
        primary_srgb: [0x70, 0x78, 0x7E],
        secondary_srgb: [0x42, 0x47, 0x4D],
        dust_srgb: [0xAB, 0xAA, 0xA4],
        roughness: 0.56,
        metallic: 0.08,
        roughness_variation: 0.15,
        dust_opacity: 0.18,
        size_min: 0.86,
        size_max: 1.0,
        min_flatness: 0.48,
    },
];

/// GPU material block shared by the particle, dust and culling shaders.
///
/// Offsets (80 bytes total): color_a @ 0, color_b @ 16, pbr @ 32, grain @ 48, dust @ 64.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct ParticleMaterialGpu {
    /// Linear RGB of the dominant grain color; `a` is unused.
    pub color_a: [f32; 4],
    /// Linear RGB of the secondary grain color; `a` is unused.
    pub color_b: [f32; 4],
    /// `x` roughness, `y` metallic, `z` roughness variation, `w` unused.
    pub pbr: [f32; 4],
    /// `x` minimum rendered size, `y` maximum rendered size, `z` minimum flatness, `w` unused.
    pub grain: [f32; 4],
    /// Linear RGB dust tint and scalar opacity.
    pub dust: [f32; 4],
}

/// Per-particle appearance consumed through a renderer-owned storage buffer.
///
/// The indices and values are a pure function of the particle index, so no data needs to be
/// read back from the GPU DEM path and no physics struct has to grow.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct ParticleAppearance {
    /// Random seed for local rotation and ellipsoid axis selection.
    pub seed: u32,
    /// Index into [`MATERIAL_DEFINITIONS`].
    pub material: u32,
    /// Multiplier applied to the physical radius; never exceeds one.
    pub size_scale: f32,
    /// Ratio of the flattened ellipsoid axis to its longest axis.
    pub flatness: f32,
}

const _: () = {
    assert!(size_of::<ParticleMaterialGpu>() == 80);
    assert!(size_of::<ParticleAppearance>() == 16);
    assert!(size_of::<ParticleMaterialGpu>() * PARTICLE_MATERIAL_COUNT == 320);
};

/// Material thresholds over the upper 24 bits of the index hash. WGSL uses the same constants.
const SAND_ROLL_END: u32 = 4_026_532;
const SOIL_ROLL_END: u32 = 10_401_874;
const GRAVEL_ROLL_END: u32 = 14_763_950;

/// Small, fast, full-avalanche integer mixer. `material_for_particle` and `dust.wgsl`
/// duplicate this function bit-for-bit so dust can pick the same material tint without an
/// extra storage buffer in the emission shader.
pub const fn mix32(value: u32) -> u32 {
    let mut mixed = value;
    mixed ^= mixed >> 16;
    mixed = mixed.wrapping_mul(0x7feb_352d);
    mixed ^= mixed >> 15;
    mixed = mixed.wrapping_mul(0x846c_a68b);
    mixed ^= mixed >> 16;
    mixed
}

/// Deterministic look distribution: roughly 24% sand, 38% soil, 26% gravel and 12% stone.
pub fn material_for_particle(index: u32) -> u32 {
    let roll = mix32(index ^ 0xA5A5_5A5A) >> 8;
    if roll < SAND_ROLL_END {
        0
    } else if roll < SOIL_ROLL_END {
        1
    } else if roll < GRAVEL_ROLL_END {
        2
    } else {
        3
    }
}

/// Converts a material index to the mesh family used by the LOD buckets: 0 is a smooth
/// rounded grain, 1 is a faceted rock mesh.
#[cfg(test)]
pub fn mesh_family_for_material(material: u32) -> u32 {
    if material >= 2 {
        1
    } else {
        0
    }
}

/// Builds the compact appearance record for one particle. This depends only on the index.
pub fn appearance_for_particle(index: u32) -> ParticleAppearance {
    let material = material_for_particle(index);
    let definition = &MATERIAL_DEFINITIONS[material as usize];
    let seed = mix32(index ^ 0x9E37_79B9);
    let size_t = ((seed >> 8) & 0xFFFF) as f32 / 65_535.0;
    let flatness_t = ((seed >> 24) & 0xFF) as f32 / 255.0;
    ParticleAppearance {
        seed,
        material,
        size_scale: definition.size_min + (definition.size_max - definition.size_min) * size_t,
        flatness: definition.min_flatness + (1.0 - definition.min_flatness) * flatness_t,
    }
}

/// Screen-space LOD thresholds. Radii are measured in physical framebuffer pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ParticleLodSettings {
    pub near_radius_px: f32,
    pub mid_radius_px: f32,
    pub cull_radius_px: f32,
}

pub const DEFAULT_PARTICLE_LOD: ParticleLodSettings = ParticleLodSettings {
    near_radius_px: 7.2,
    mid_radius_px: 5.4,
    cull_radius_px: 0.35,
};

impl ParticleLodSettings {
    pub fn validate(self) {
        assert!(
            self.cull_radius_px >= 0.0
                && self.cull_radius_px < self.mid_radius_px
                && self.mid_radius_px < self.near_radius_px,
            "particle LOD thresholds must be ordered and non-negative"
        );
    }
}

/// Returns the LOD of a projected particle, or `None` when it is too small to draw.
///
/// LOD 0 is the full sphere/rock mesh, LOD 1 is a reduced mesh and LOD 2 is the coarsest
/// silhouette. The culling compute shader applies the exact same thresholds.
#[cfg(test)]
pub fn lod_for_screen_radius(radius_px: f32, settings: ParticleLodSettings) -> Option<u32> {
    settings.validate();
    if !radius_px.is_finite() || radius_px < settings.cull_radius_px {
        None
    } else if radius_px >= settings.near_radius_px {
        Some(0)
    } else if radius_px >= settings.mid_radius_px {
        Some(1)
    } else {
        Some(2)
    }
}

/// Bucket index used by the indirect draws: two mesh families per LOD level.
#[cfg(test)]
pub fn bucket_for(lod: u32, material: u32) -> u32 {
    debug_assert!(lod < PARTICLE_LOD_COUNT as u32);
    lod * PARTICLE_MESH_FAMILY_COUNT as u32 + mesh_family_for_material(material)
}

/// Converts the authored sRGB palette to linear light for the WGSL material block.
pub fn particle_materials_gpu() -> [ParticleMaterialGpu; PARTICLE_MATERIAL_COUNT] {
    MATERIAL_DEFINITIONS.map(|definition| {
        let primary = definition.primary_srgb.map(srgb_channel_to_linear);
        let secondary = definition.secondary_srgb.map(srgb_channel_to_linear);
        let dust = definition.dust_srgb.map(srgb_channel_to_linear);
        ParticleMaterialGpu {
            color_a: [primary[0], primary[1], primary[2], 1.0],
            color_b: [secondary[0], secondary[1], secondary[2], 1.0],
            pbr: [
                definition.roughness,
                definition.metallic,
                definition.roughness_variation,
                0.0,
            ],
            grain: [
                definition.size_min,
                definition.size_max,
                definition.min_flatness,
                0.0,
            ],
            dust: [dust[0], dust[1], dust[2], definition.dust_opacity],
        }
    })
}

fn srgb_channel_to_linear(channel: u8) -> f32 {
    let encoded = f32::from(channel) / 255.0;
    if encoded <= 0.040_45 {
        encoded / 12.92
    } else {
        ((encoded + 0.055) / 1.055).powf(2.4)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn material_presets_cover_four_distinct_dry_ground_looks() {
        let names: HashSet<_> = PARTICLE_MATERIAL_NAMES.into_iter().collect();
        assert_eq!(names.len(), PARTICLE_MATERIAL_COUNT);

        let palette = particle_materials_gpu();
        for (index, definition) in MATERIAL_DEFINITIONS.iter().enumerate() {
            assert!(definition.roughness > 0.0 && definition.roughness <= 1.0);
            assert!(definition.roughness_variation >= 0.0);
            assert!((0.0..=0.15).contains(&definition.metallic));
            assert!((0.0..=1.0).contains(&definition.dust_opacity));
            assert!(definition.size_min > 0.0);
            assert!(definition.size_min <= definition.size_max);
            assert!(definition.size_max <= 1.0);
            assert!(definition.min_flatness > 0.0 && definition.min_flatness <= 1.0);

            let material = palette[index];
            assert!(material.color_a[..3]
                .iter()
                .all(|c| (0.0..=1.0).contains(c)));
            assert!(material.color_b[..3]
                .iter()
                .all(|c| (0.0..=1.0).contains(c)));
            assert!(material.dust[..3].iter().all(|c| (0.0..=1.0).contains(c)));
            assert_eq!(material.pbr[0], definition.roughness);
            assert_eq!(material.pbr[1], definition.metallic);
            assert!(material.grain[0] == definition.size_min);
            assert!(material.grain[1] == definition.size_max);
        }

        for (first, first_definition) in MATERIAL_DEFINITIONS.iter().enumerate() {
            for second_definition in MATERIAL_DEFINITIONS.iter().skip(first + 1) {
                assert_ne!(
                    first_definition.primary_srgb,
                    second_definition.primary_srgb
                );
            }
        }
    }

    #[test]
    fn appearance_is_seeded_indexed_and_never_exceeds_the_physics_radius() {
        let mut material_counts = [0_usize; PARTICLE_MATERIAL_COUNT];
        for index in 0..12_288_u32 {
            let first = appearance_for_particle(index);
            let second = appearance_for_particle(index);
            assert_eq!(first, second);

            let material = first.material as usize;
            material_counts[material] += 1;
            let definition = &MATERIAL_DEFINITIONS[material];
            assert!((definition.size_min..=definition.size_max).contains(&first.size_scale));
            assert!(first.size_scale > 0.0 && first.size_scale <= 1.0);
            assert!((definition.min_flatness..=1.0).contains(&first.flatness));
            assert_eq!(mesh_family_for_material(first.material) == 1, material >= 2);
        }

        for count in material_counts {
            assert!(
                count > 1_000,
                "material distribution is too skewed: {count}"
            );
        }
    }

    #[test]
    fn lod_thresholds_pick_progressively_cheaper_meshes_and_cull_specks() {
        let settings = DEFAULT_PARTICLE_LOD;
        assert_eq!(lod_for_screen_radius(f32::NAN, settings), None);
        assert_eq!(lod_for_screen_radius(0.1, settings), None);
        assert_eq!(
            lod_for_screen_radius(settings.cull_radius_px, settings),
            Some(2)
        );
        assert_eq!(
            lod_for_screen_radius(settings.mid_radius_px, settings),
            Some(1)
        );
        assert_eq!(
            lod_for_screen_radius(settings.near_radius_px, settings),
            Some(0)
        );

        for material in 0..PARTICLE_MATERIAL_COUNT as u32 {
            assert!(bucket_for(0, material) < PARTICLE_BUCKET_COUNT as u32);
            assert_eq!(bucket_for(2, material) / 2, 2);
        }
        assert_ne!(bucket_for(1, 0), bucket_for(1, 2));
        assert_eq!(mesh_family_for_material(0), 0);
        assert_eq!(mesh_family_for_material(1), 0);
        assert_eq!(mesh_family_for_material(2), 1);
        assert_eq!(mesh_family_for_material(3), 1);
    }

    #[test]
    fn material_hash_matches_the_reference_values_shared_with_wgsl() {
        // These values are produced by the same mixer and thresholds copied into dust.wgsl.
        assert_eq!(material_for_particle(0), 0);
        assert_eq!(material_for_particle(1), 2);
        assert_eq!(material_for_particle(2), 1);
        assert_eq!(material_for_particle(3), 2);
        let mut seen = HashSet::new();
        for index in 0..128 {
            seen.insert(material_for_particle(index));
        }
        assert_eq!(seen.len(), PARTICLE_MATERIAL_COUNT);
    }
}
