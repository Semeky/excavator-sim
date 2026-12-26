//! Deterministic multi-sphere clump descriptions.
//!
//! A grain is represented by one conservative spherical contact proxy plus a compact clump
//! shape made of overlapping spheres. The renderer evaluates the same outer envelope from
//! the seed in WGSL, so clump descriptions do not need per-frame storage or a readback.

/// One sphere of a clump in the grain's local frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClumpSphere {
    pub offset: [f32; 3],
    pub radius: f32,
}

impl ClumpSphere {
    pub const ZERO: Self = Self {
        offset: [0.0; 3],
        radius: 0.0,
    };

    /// Distance from the grain centre to the farthest point of this sphere.
    pub fn outer_radius(&self) -> f32 {
        vector_length(self.offset) + self.radius
    }
}

/// Up to four overlapping spheres that visually form one angular soil grain.
///
/// Inactive entries have zero radius. Every active sphere stays inside the unit-radius
/// contact proxy stored in [`crate::Particle::radius`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClumpShape {
    pub spheres: [ClumpSphere; 4],
    pub count: usize,
    pub bounding_radius: f32,
}

/// Stable clump entropy for a grain index. It is independent of visual material choice.
pub fn clump_seed_for_index(index: u32) -> u32 {
    mix32(index ^ 0x6C8E_9CF3)
}

/// Small, fast, full-avalanche integer mixer shared with the renderer shaders.
pub const fn mix32(value: u32) -> u32 {
    let mut mixed = value;
    mixed ^= mixed >> 16;
    mixed = mixed.wrapping_mul(0x7feb_352d);
    mixed ^= mixed >> 15;
    mixed = mixed.wrapping_mul(0x846c_a68b);
    mixed ^= mixed >> 16;
    mixed
}

fn clump_random(seed: u32, salt: u32) -> f32 {
    (mix32(seed ^ salt) >> 8) as f32 / 16_777_216.0
}

fn mix(low: f32, high: f32, amount: f32) -> f32 {
    low + (high - low) * amount
}

fn vector_length(vector: [f32; 3]) -> f32 {
    (vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2]).sqrt()
}

fn normalized(vector: [f32; 3]) -> [f32; 3] {
    let length = vector_length(vector);
    if length <= 1.0e-20 {
        return [1.0, 0.0, 0.0];
    }
    [vector[0] / length, vector[1] / length, vector[2] / length]
}

fn scale(vector: [f32; 3], factor: f32) -> [f32; 3] {
    [vector[0] * factor, vector[1] * factor, vector[2] * factor]
}

/// Builds the renderer-equivalent clump shape for a particle seed.
///
/// The central sphere anchors a two-, three- or four-lobe cluster. Additional lobes grow
/// along seeded and jittered X/Y/Z axes, which gives angular, stretched or blocky clods
/// instead of identical balls. The result depends only on `seed`.
pub fn clump_shape(seed: u32) -> ClumpShape {
    let mut spheres = [ClumpSphere::ZERO; 4];
    spheres[0] = ClumpSphere {
        offset: [
            (clump_random(seed, 0x101) - 0.5) * 0.10,
            (clump_random(seed, 0x111) - 0.5) * 0.10,
            (clump_random(seed, 0x121) - 0.5) * 0.10,
        ],
        radius: mix(0.60, 0.70, clump_random(seed, 0x131)),
    };
    let lobe_count = 2 + (mix32(seed ^ 0x51) % 3) as usize;
    for (slot, sphere) in spheres.iter_mut().enumerate().take(lobe_count).skip(1) {
        let slot = slot as u32;
        let signed_axis = if clump_random(seed, 0x200 + slot * 13) > 0.5 {
            1.0
        } else {
            -1.0
        };
        let mut jitter = [
            (clump_random(seed, 0x301 + slot * 17) - 0.5) * 0.9,
            (clump_random(seed, 0x321 + slot * 17) - 0.5) * 0.9,
            (clump_random(seed, 0x341 + slot * 17) - 0.5) * 0.9,
        ];
        let mut axis = [0.0; 3];
        match slot {
            1 => {
                axis[0] = signed_axis;
                jitter[0] = 0.0;
            }
            2 => {
                axis[1] = signed_axis;
                jitter[1] = 0.0;
            }
            _ => {
                axis[2] = signed_axis;
                jitter[2] = 0.0;
            }
        }
        let direction = normalized([
            axis[0] + jitter[0],
            axis[1] + jitter[1],
            axis[2] + jitter[2],
        ]);
        let distance = mix(0.19, 0.37, clump_random(seed, 0x401 + slot * 19));
        let radius = mix(0.29, 0.44, clump_random(seed, 0x421 + slot * 19)).min(0.94 - distance);
        *sphere = ClumpSphere {
            offset: scale(direction, distance),
            radius,
        };
    }
    let active = spheres.iter().filter(|sphere| sphere.radius > 0.0);
    let count = active.clone().count();
    let bounding_radius = active.map(ClumpSphere::outer_radius).fold(0.0, f32::max);
    ClumpShape {
        spheres,
        count,
        bounding_radius,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn clump_shape_is_overlapping_varied_and_inside_the_contact_proxy() {
        let mut counts = HashSet::new();
        let mut outer_radii = HashSet::new();
        for seed in 0..4_096_u32 {
            let shape = clump_shape(seed);
            assert_eq!(shape, clump_shape(seed));
            assert!((2..=4).contains(&shape.count));
            assert!(shape.count <= shape.spheres.len());
            assert!(shape.bounding_radius <= 0.95 + 1.0e-5);
            assert!(shape.spheres[0].radius > 0.0);
            for sphere in shape.spheres.iter().skip(1).take(shape.count - 1) {
                assert!(sphere.radius > 0.0);
                assert!(sphere.outer_radius() <= 0.94 + 1.0e-5);
                assert!(
                    vector_length(sphere.offset) < sphere.radius + shape.spheres[0].radius,
                    "clump lobes must overlap"
                );
            }
            counts.insert(shape.count);
            outer_radii.insert((shape.bounding_radius * 1_000.0).round() as i32);
        }
        assert_eq!(counts.len(), 3);
        assert!(outer_radii.len() > 100);
    }

    #[test]
    fn clump_seeds_are_deterministic_and_distinct() {
        let mut seeds = HashSet::new();
        for index in 0..1_024 {
            let seed = clump_seed_for_index(index);
            assert_eq!(seed, clump_seed_for_index(index));
            seeds.insert(seed);
        }
        assert_eq!(seeds.len(), 1_024);
    }
}
