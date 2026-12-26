//! Breakable cohesive bonds between soil grains.
//!
//! A [`Bond`] is a small elastic beam between two particle centres. The beam resists
//! extension/compression with an axial spring and resists relative particle rotation with
//! bending and torsion springs. The spring constants follow from the Young's modulus and a
//! circular bond cross-section, so the same material parameters scale every bond in a clod.
//! Forces are applied along the line between the centres; the rotational springs apply
//! equal and opposite torques. Both contributions conserve linear and angular momentum.
//!
//! A bond carries no accumulated damage state. Its axial force, bending moment and torsional
//! moment are compared with the material strengths every step; exceeding the tensile,
//! compressive or shear strength breaks the bond. The static rest geometry and the breaking
//! law are identical for the CPU solver and the WGSL solver.

use crate::grid::SpatialGrid;
use crate::material::SoilMaterial;
use crate::math::{
    length_squared, normalized_quat, quat_conj, quat_mul, rotate_vector_inverse, sub,
};
use crate::particle::Particle;
use bytemuck::{Pod, Zeroable};

/// Maximum number of bonds incident to one particle in the fixed adjacency layout.
pub const MAX_BONDS_PER_PARTICLE: usize = 16;
/// Marker in the per-particle link table that means "no bond in this slot".
pub const INVALID_BOND: u32 = u32::MAX;
/// Radius of the circular bond cross-section relative to the smaller particle radius.
pub const BOND_RADIUS_FACTOR: f32 = 0.55;
/// Poisson ratio used to derive the shear modulus from the bond Young's modulus.
pub const BOND_POISSON_RATIO: f32 = 0.25;

/// Static rest geometry of one cohesive bond.
///
/// `owner` and `other` are particle indices; the stored rest geometry is expressed in the
/// owner's local frame. The 48-byte layout is shared with `bonds: array<Bond>` in WGSL.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct Bond {
    pub owner: u32,
    pub other: u32,
    /// Reserved for bond kinds; zero for the elastic soil bond.
    pub flags: u32,
    /// Padding keeping the WGSL field offsets unchanged.
    pub reserved: u32,
    /// Rest offset from the owner to the other particle in the owner's local frame, metres.
    pub rest_local: [f32; 3],
    /// Rest centre-to-centre distance, metres.
    pub rest_length: f32,
    /// Rest orientation of the other particle in the owner's local frame, `[x, y, z, w]`.
    pub rest_relative: [f32; 4],
}

const _: () = {
    assert!(std::mem::size_of::<Bond>() == 48);
    assert!(std::mem::offset_of!(Bond, rest_local) == 16);
    assert!(std::mem::offset_of!(Bond, rest_length) == 28);
    assert!(std::mem::offset_of!(Bond, rest_relative) == 32);
};

impl Bond {
    /// Unit bond direction in the owner's local rest frame.
    pub fn rest_axis_local(&self) -> [f32; 3] {
        let inverse_length = self.rest_length.recip();
        [
            self.rest_local[0] * inverse_length,
            self.rest_local[1] * inverse_length,
            self.rest_local[2] * inverse_length,
        ]
    }
}

/// Per-bond spring and dashpot constants derived from the bulk material properties.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BondStiffness {
    /// Bond cross-section radius in metres.
    pub radius: f32,
    /// Cross-section area in m².
    pub area: f32,
    /// Second moment of area in m⁴.
    pub second_moment: f32,
    /// Polar second moment of area in m⁴.
    pub polar_moment: f32,
    /// Axial spring constant in N/m.
    pub axial: f32,
    /// Bending spring constant in N·m/rad.
    pub bend: f32,
    /// Torsion spring constant in N·m/rad.
    pub twist: f32,
    /// Axial dashpot constant in N·s/m.
    pub axial_damping: f32,
    /// Bending dashpot constant in N·m·s/rad.
    pub bend_damping: f32,
    /// Torsional dashpot constant in N·m·s/rad.
    pub twist_damping: f32,
}

impl BondStiffness {
    /// Derives the beam constants for a bond between two spherical contact proxies.
    pub fn new(
        material: &SoilMaterial,
        radius_a: f32,
        radius_b: f32,
        mass_a: f32,
        mass_b: f32,
        rest_length: f32,
    ) -> Self {
        let radius = BOND_RADIUS_FACTOR * radius_a.min(radius_b);
        let area = std::f32::consts::PI * radius * radius;
        let second_moment = 0.25 * std::f32::consts::PI * radius.powi(4);
        let polar_moment = 2.0 * second_moment;
        let elastic = material.bond_modulus;
        let shear_modulus = elastic / (2.0 * (1.0 + BOND_POISSON_RATIO));
        let axial = elastic * area / rest_length;
        let bend = elastic * second_moment / rest_length;
        let twist = shear_modulus * polar_moment / rest_length;
        let reduced_mass = mass_a * mass_b / (mass_a + mass_b);
        let inertia_a = 0.4 * mass_a * radius_a * radius_a;
        let inertia_b = 0.4 * mass_b * radius_b * radius_b;
        let reduced_inertia = inertia_a * inertia_b / (inertia_a + inertia_b);
        let damping = material.bond_damping;
        Self {
            radius,
            area,
            second_moment,
            polar_moment,
            axial,
            bend,
            twist,
            axial_damping: 2.0 * damping * (axial * reduced_mass).sqrt(),
            bend_damping: 2.0 * damping * (bend * reduced_inertia).sqrt(),
            twist_damping: 2.0 * damping * (twist * reduced_inertia).sqrt(),
        }
    }
}

/// Builds cohesive bonds between all particle pairs closer than `cutoff`.
///
/// Bonds are deterministic and each unordered pair is stored once with the lower particle
/// index as `owner`. Materials that do not form bonds (`Gravel`) return an empty list.
/// The initial orientation of every particle is part of its rest configuration, so a fresh
/// bond set is stress-free regardless of the clump orientations.
pub fn create_bonds(particles: &[Particle], material: &SoilMaterial, cutoff: f32) -> Vec<Bond> {
    assert!(
        cutoff.is_finite() && cutoff > 0.0,
        "bond cutoff must be finite and positive"
    );
    if !material.forms_bonds() || particles.len() < 2 {
        return Vec::new();
    }
    let mut grid = SpatialGrid::new(cutoff, particles.len());
    grid.rebuild(particles);
    let cutoff_squared = cutoff * cutoff;
    let mut bonds = Vec::new();
    let mut degree = vec![0_usize; particles.len()];
    let mut candidates = Vec::new();
    for first in 0..particles.len() {
        candidates.clear();
        grid.for_each_neighbor(first, |second| {
            if second > first {
                candidates.push(second);
            }
        });
        // The grid traversal order is an implementation detail; sort it so the bond list is
        // reproducible across platforms and independent of hash-table insertion order.
        candidates.sort_unstable();
        for &second in &candidates {
            let offset = sub(particles[second].position, particles[first].position);
            let distance_squared = length_squared(offset);
            if distance_squared <= 1.0e-20 || distance_squared > cutoff_squared {
                continue;
            }
            degree[first] += 1;
            degree[second] += 1;
            assert!(
                degree[first] <= MAX_BONDS_PER_PARTICLE && degree[second] <= MAX_BONDS_PER_PARTICLE,
                "particle {} or {} exceeds the maximum of {} bonds; reduce the bond cutoff",
                first,
                second,
                MAX_BONDS_PER_PARTICLE
            );
            bonds.push(bond_between(particles, first, second));
        }
    }
    bonds
}

/// Builds the rest geometry of one bond from the current particle poses.
///
/// This is the shared core of [`create_bonds`] and of the lattice-neighbour network built
/// by [`crate::cohesive_clod`]. `owner` and `other` must be distinct valid particle indices.
pub(crate) fn bond_between(particles: &[Particle], owner: usize, other: usize) -> Bond {
    let first_particle = particles[owner];
    let offset = sub(particles[other].position, first_particle.position);
    let distance_squared = length_squared(offset);
    assert!(
        distance_squared.is_finite() && distance_squared > 1.0e-20,
        "bonded particles must have distinct finite positions"
    );
    let orientation = normalized_quat(first_particle.orientation).unwrap_or([0.0, 0.0, 0.0, 1.0]);
    let other_orientation =
        normalized_quat(particles[other].orientation).unwrap_or([0.0, 0.0, 0.0, 1.0]);
    Bond {
        owner: owner as u32,
        other: other as u32,
        flags: 0,
        reserved: 0,
        rest_local: rotate_vector_inverse(orientation, offset),
        rest_length: distance_squared.sqrt(),
        rest_relative: quat_mul(quat_conj(orientation), other_orientation),
    }
}

/// Builds the fixed-capacity per-particle bond link table used by both solvers.
///
/// Entry `particle * MAX_BONDS_PER_PARTICLE + slot` is a bond index or [`INVALID_BOND`].
pub fn bond_links(particle_count: usize, bonds: &[Bond]) -> Vec<u32> {
    let mut links = vec![INVALID_BOND; particle_count * MAX_BONDS_PER_PARTICLE];
    let mut degree = vec![0_usize; particle_count];
    for (index, bond) in bonds.iter().enumerate() {
        for endpoint in [bond.owner, bond.other] {
            let endpoint = endpoint as usize;
            assert!(
                endpoint < particle_count,
                "bond {index} refers to particle {endpoint}, but the world has {particle_count}"
            );
            assert_ne!(
                bond.owner, bond.other,
                "a bond cannot connect a particle to itself"
            );
            let slot = degree[endpoint];
            assert!(
                slot < MAX_BONDS_PER_PARTICLE,
                "particle {endpoint} exceeds the maximum of {MAX_BONDS_PER_PARTICLE} bonds"
            );
            links[endpoint * MAX_BONDS_PER_PARTICLE + slot] = index as u32;
            degree[endpoint] += 1;
        }
        assert!(
            bond.rest_length.is_finite() && bond.rest_length > 0.0,
            "bond {index} must have a positive finite rest length"
        );
        assert!(
            bond.rest_local.iter().all(|value| value.is_finite())
                && bond.rest_relative.iter().all(|value| value.is_finite()),
            "bond {index} has a non-finite rest configuration"
        );
    }
    links
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::{rotate_vector, rotate_vector_inverse};

    fn particle(position: [f32; 3], orientation: [f32; 4]) -> Particle {
        let mut particle = Particle::from_material(position, 0.065, &SoilMaterial::DRY_SOIL);
        particle.orientation = orientation;
        particle
    }

    #[test]
    fn bond_geometry_is_stress_free_in_its_rest_pose() {
        let angle = 0.37_f32;
        let a = particle(
            [0.1, 0.2, 0.3],
            [0.0, 0.0, (angle * 0.5).sin(), (angle * 0.5).cos()],
        );
        let b = particle([0.23, 0.21, 0.35], [0.1, 0.2, 0.3, 0.9]);
        let b_orientation = normalized_quat(b.orientation).unwrap();
        let b = Particle {
            orientation: b_orientation,
            ..b
        };
        let bonds = create_bonds(&[a, b], &SoilMaterial::DRY_SOIL, 0.25);
        assert_eq!(bonds.len(), 1);
        let bond = bonds[0];
        assert_eq!((bond.owner, bond.other), (0, 1));
        let expected = rotate_vector(a.orientation, bond.rest_local);
        let actual = sub(b.position, a.position);
        for axis in 0..3 {
            assert!((expected[axis] - actual[axis]).abs() < 1.0e-5);
        }
        assert!((bond.rest_length - length_squared(actual).sqrt()).abs() < 1.0e-6);
        let relative = quat_mul(quat_conj(a.orientation), b.orientation);
        let decoded = quat_mul(a.orientation, bond.rest_relative);
        let alignment: f32 = decoded
            .iter()
            .zip(b.orientation.iter())
            .map(|(left, right)| left * right)
            .sum();
        assert!((alignment.abs() - 1.0).abs() < 1.0e-5);
        assert!((quat_mul(quat_conj(relative), bond.rest_relative)[3].abs() - 1.0).abs() < 1.0e-5);
        let restored = rotate_vector(a.orientation, rotate_vector_inverse(a.orientation, actual));
        assert!((restored[0] - actual[0]).abs() < 1.0e-5);
    }

    #[test]
    fn gravel_forms_no_bonds_and_link_table_is_symmetric() {
        let material = SoilMaterial::GRAVEL;
        let particles = vec![
            particle([0.0; 3], [0.0, 0.0, 0.0, 1.0]),
            particle([0.13, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]),
            particle([0.065, 0.11, 0.0], [0.0, 0.0, 0.0, 1.0]),
        ];
        assert!(create_bonds(&particles, &material, 0.2).is_empty());

        let bonds = create_bonds(&particles, &SoilMaterial::DRY_SOIL, 0.2);
        assert_eq!(bonds.len(), 3);
        let links = bond_links(particles.len(), &bonds);
        for (index, bond) in bonds.iter().enumerate() {
            assert!(links[bond.owner as usize * MAX_BONDS_PER_PARTICLE..]
                .iter()
                .take(MAX_BONDS_PER_PARTICLE)
                .any(|link| *link == index as u32));
            assert!(links[bond.other as usize * MAX_BONDS_PER_PARTICLE..]
                .iter()
                .take(MAX_BONDS_PER_PARTICLE)
                .any(|link| *link == index as u32));
        }
        assert_eq!(
            links.iter().filter(|link| **link == INVALID_BOND).count(),
            particles.len() * MAX_BONDS_PER_PARTICLE - 6
        );
    }

    #[test]
    fn bond_section_scales_with_material_and_radius() {
        let dry = BondStiffness::new(&SoilMaterial::DRY_SOIL, 0.065, 0.065, 1.84, 1.84, 0.132);
        let stiffer_material = SoilMaterial {
            bond_modulus: SoilMaterial::DRY_SOIL.bond_modulus * 2.0,
            ..SoilMaterial::DRY_SOIL
        };
        let stiffer = BondStiffness::new(&stiffer_material, 0.065, 0.065, 1.84, 1.84, 0.132);
        let small = BondStiffness::new(&SoilMaterial::DRY_SOIL, 0.03, 0.065, 1.84, 1.84, 0.132);
        assert!((dry.radius - 0.55 * 0.065).abs() < 1.0e-6);
        assert!(dry.area > 0.0 && dry.second_moment > 0.0 && dry.polar_moment > 0.0);
        assert!(stiffer.axial > dry.axial);
        assert!(stiffer.bend > dry.bend);
        assert!(stiffer.twist > dry.twist);
        assert!(small.radius < dry.radius);
        assert!(dry.axial_damping > 0.0 && dry.bend_damping > 0.0 && dry.twist_damping > 0.0);
    }
}
