//! Generation of an irregular, bonded soil clod for the interactive demo.
//!
//! Grains start from a dense FCC lattice that is deliberately jittered, clipped by a lumpy
//! anisotropic envelope and relaxed against interpenetration. The jitter and relaxation
//! destroy the visible crystalline rows of the original grid while keeping the packing
//! nearly solid. The envelope is longer and wider than it is tall, with lobes, a dent and
//! low-frequency surface waviness, so the initial cloud never reads as a cube or a smooth
//! ellipsoid. Every grain is tied to its FCC nearest neighbours by a physical [`Bond`].
//! The bonds are ordinary elastic beams in the solvers; this module only chooses the
//! initial geometry.

use crate::bond::{bond_between, Bond};
use crate::clump::clump_seed_for_index;
use crate::grid::SpatialGrid;
use crate::material::SoilMaterial;
use crate::math::{add, cross, dot, normalized, quat_mul, rotate_vector, scale, sub, V3, ZERO};
use crate::particle::Particle;
use crate::DemoRng;
use std::collections::HashMap;

/// Semi-axis ratios of the anisotropic base ellipsoid: long, shallow and moderately wide.
const SHAPE_PROPORTIONS: [f32; 3] = [1.80, 0.60, 1.30];
/// Face-centred-cubic hard-sphere packing fraction. The FCC lattice stores four grains per
/// conventional cubic cell, which lets the grains nearly touch without overlapping.
const FCC_PACKING: f32 = 0.740_48;
/// Extra candidate volume that is trimmed by depth to hit the requested grain count.
const CANDIDATE_HEADROOM: f32 = 1.20;
/// Ratio of ideal lattice nearest-neighbour distance to particle radius.
const LATTICE_SPACING_FACTOR: f32 = 2.045;
/// Random per-coordinate lattice jitter as a fraction of the nearest-neighbour distance.
/// This breaks the visible lattice rows; the relaxation pass below removes the resulting
/// overlaps.
const LATTICE_JITTER: f32 = 0.20;
/// Number of "melt" cycles applied after trimming. Each cycle shakes all grain centres
/// with a random displacement and relaxes interpenetration again. Several cycles are what
/// turns the formerly crystalline packing into a disordered, glass-like arrangement while
/// keeping it densely packed; a single small jitter still leaves visible lattice planes.
const MELT_CYCLES: usize = 5;
/// Random displacement amplitude per coordinate during one melt cycle, in nearest-neighbour
/// distance units.
const MELT_AMPLITUDE: f32 = 0.28;
/// Position-based relaxation target as a multiple of the particle radius. The small extra
/// margin over two radii leaves the packed grains visually touching but not in contact.
const RELAXED_SEPARATION_FACTOR: f32 = 2.02;
/// Maximum number of position-based overlap relaxation sweeps.
const RELAXATION_SWEEPS: usize = 64;
/// Default gap between the lowest grain surface and the floor at the first simulated frame.
/// The clod falls from rest from this height; it is not thrown upward before the drop.
const START_GAP: f32 = 2.0;

/// The twelve nearest-neighbour offsets of an FCC lattice in half-cell units.
const FCC_NEIGHBOURS: [[i32; 3]; 12] = [
    [1, 1, 0],
    [1, -1, 0],
    [-1, 1, 0],
    [-1, -1, 0],
    [1, 0, 1],
    [1, 0, -1],
    [-1, 0, 1],
    [-1, 0, -1],
    [0, 1, 1],
    [0, 1, -1],
    [0, -1, 1],
    [0, -1, -1],
];

/// A generated initial soil volume with its cohesive bond network.
#[derive(Clone, Debug)]
pub struct SoilClod {
    pub particles: Vec<Particle>,
    pub bonds: Vec<Bond>,
}

struct LatticeCandidate {
    score: f32,
    order: usize,
    lattice: [i32; 3],
    position: V3,
}

/// Builds a reproducible, irregular bonded soil clod that is about to hit the floor.
///
/// The shaped volume has the requested number of grains of `radius`, packed at the density
/// of an FCC lattice. The entire volume receives a gentle common rigid-body tumble and a
/// small horizontal drift; every grain therefore has the velocity
/// `v_cm + omega x offset` and the same angular velocity. That is an exact stress-free
/// rigid motion for the bond network until the first contact with the floor.
///
/// The lowest grain surface starts 2.0 m above `floor_height`. Use
/// [`cohesive_clod_with_drop_height`] to choose another drop height.
pub fn cohesive_clod(
    count: usize,
    radius: f32,
    material: &SoilMaterial,
    floor_height: f32,
) -> SoilClod {
    cohesive_clod_with_drop_height(count, radius, material, floor_height, START_GAP)
}

/// Builds the same reproducible bonded clod with an explicit drop (spawn) height.
///
/// `drop_height` is the gap in metres between the lowest grain surface and the floor at the
/// first simulated frame. It must be finite and non-negative; zero places the clod directly
/// on the floor at rest, and larger values only translate the whole volume upward. The
/// generated packing, bonds, velocity field and horizontal pose are identical for every
/// drop height. `floor_height` must be finite. `count == 0` returns an empty clod.
pub fn cohesive_clod_with_drop_height(
    count: usize,
    radius: f32,
    material: &SoilMaterial,
    floor_height: f32,
    drop_height: f32,
) -> SoilClod {
    material.validate();
    assert!(
        radius.is_finite() && radius > 0.0,
        "particle radius must be positive"
    );
    assert!(floor_height.is_finite(), "floor height must be finite");
    assert!(
        drop_height.is_finite() && drop_height >= 0.0,
        "clod drop height must be finite and non-negative"
    );
    if count == 0 {
        return SoilClod {
            particles: Vec::new(),
            bonds: Vec::new(),
        };
    }

    let nearest = LATTICE_SPACING_FACTOR * radius;
    let lattice_step = nearest * std::f32::consts::FRAC_1_SQRT_2;
    let effective_packing = FCC_PACKING * (2.0 / LATTICE_SPACING_FACTOR).powi(3);
    let solid_volume = count as f32 * (4.0 / 3.0) * std::f32::consts::PI * radius.powi(3);
    let ellipsoid_volume = (solid_volume / effective_packing) * CANDIDATE_HEADROOM;
    let shape_factor = (4.0 / 3.0)
        * std::f32::consts::PI
        * SHAPE_PROPORTIONS[0]
        * SHAPE_PROPORTIONS[1]
        * SHAPE_PROPORTIONS[2];
    let major_scale = (ellipsoid_volume / shape_factor).cbrt();
    let semi_axes = [
        SHAPE_PROPORTIONS[0] * major_scale,
        SHAPE_PROPORTIONS[1] * major_scale,
        SHAPE_PROPORTIONS[2] * major_scale,
    ];
    let max_extent = semi_axes[0].max(semi_axes[1]).max(semi_axes[2]);
    let range = ((max_extent * 1.45).ceil() / lattice_step).ceil() as i32;
    let jitter_amplitude = LATTICE_JITTER * nearest;

    let mut rng = DemoRng::new(0x5EED_51A7);
    let mut candidates: Vec<LatticeCandidate> = Vec::new();
    let mut order = 0_usize;
    for uz in -range..=range {
        for uy in -range..=range {
            for ux in -range..=range {
                // FCC lattice points of a cubic cell of edge `2 * lattice_step` are exactly
                // the integer triples with an even coordinate sum.
                if (ux + uy + uz) & 1 != 0 {
                    continue;
                }
                let jitter = |rng: &mut DemoRng| (rng.next_f32() - 0.5) * 2.0 * jitter_amplitude;
                let point = [
                    ux as f32 * lattice_step + jitter(&mut rng),
                    uy as f32 * lattice_step + jitter(&mut rng),
                    uz as f32 * lattice_step + jitter(&mut rng),
                ];
                let local = [
                    point[0] / semi_axes[0],
                    point[1] / semi_axes[1],
                    point[2] / semi_axes[2],
                ];
                let radial_squared = dot(local, local);
                if radial_squared <= 1.0e-12 || radial_squared >= 1.45 * 1.45 {
                    continue;
                }
                let radial = radial_squared.sqrt();
                let direction = scale(local, radial.recip());
                let boundary = clod_boundary(direction);
                if radial > boundary {
                    continue;
                }
                candidates.push(LatticeCandidate {
                    score: boundary - radial,
                    order,
                    lattice: [ux, uy, uz],
                    position: point,
                });
                order += 1;
            }
        }
    }

    assert!(
        candidates.len() >= count,
        "the clod envelope produced only {} lattice sites for {count} particles",
        candidates.len()
    );
    // Keep the most deeply buried sites: this fits the exact grain count while leaving an
    // irregular surface instead of a cut plane.
    candidates.sort_by(|first, second| {
        second
            .score
            .total_cmp(&first.score)
            .then_with(|| first.order.cmp(&second.order))
    });
    candidates.truncate(count);
    candidates.sort_unstable_by_key(|candidate| candidate.order);

    let lattice: Vec<[i32; 3]> = candidates
        .iter()
        .map(|candidate| candidate.lattice)
        .collect();
    let mut points: Vec<V3> = candidates
        .iter()
        .map(|candidate| candidate.position)
        .collect();
    let separation = RELAXED_SEPARATION_FACTOR * radius;
    relax_overlaps(&mut points, separation);
    let melt_amplitude = MELT_AMPLITUDE * nearest;
    for _ in 0..MELT_CYCLES {
        for point in &mut points {
            let jitter = |rng: &mut DemoRng| (rng.next_f32() - 0.5) * 2.0 * melt_amplitude;
            point[0] += jitter(&mut rng);
            point[1] += jitter(&mut rng);
            point[2] += jitter(&mut rng);
        }
        relax_overlaps(&mut points, separation);
    }

    let rotation = clod_orientation();
    let mut rotated: Vec<V3> = points
        .iter()
        .map(|position| rotate_vector(rotation, *position))
        .collect();
    let mean = mean_position(&rotated);
    for position in &mut rotated {
        position[0] -= mean[0];
        position[2] -= mean[2];
    }
    let lowest = rotated
        .iter()
        .map(|position| position[1])
        .fold(f32::INFINITY, f32::min);
    let lift = floor_height + radius + drop_height - lowest;
    for position in &mut rotated {
        position[1] += lift;
    }

    let center = mean_position(&rotated);
    // Keep the peripheral speed produced by the tumble comparable for the 1k CPU and the
    // 12k GPU clod. A fixed angular speed would give the much larger GPU clod several times
    // more rotational energy and throw broken fragments unrealistically far sideways.
    let spin_scale = (1_024.0_f32 / count as f32).cbrt().min(1.0);
    let angular = scale([0.46, 0.10, -0.30], spin_scale);
    let linear = [0.10, 0.0, 0.05];
    let mut particles = Vec::with_capacity(count);
    for (index, position) in rotated.iter().enumerate() {
        let mut particle = Particle::from_material(*position, radius, material)
            .with_clump_seed(clump_seed_for_index(index as u32));
        particle.velocity = add(linear, cross(angular, sub(*position, center)));
        particle.angular_velocity = angular;
        particles.push(particle);
    }

    let bonds = if material.forms_bonds() {
        lattice_bonds(&particles, &lattice)
    } else {
        Vec::new()
    };
    SoilClod { particles, bonds }
}

/// Removes overlaps created by the lattice jitter while preserving the lumpy silhouette.
///
/// A few Gauss–Seidel position-based sweeps push every pair closer than `separation` apart
/// along its centre line. The cell size equals the wanted separation, so all candidate
/// pairs are in the 27-cell neighbourhood of each grain. The resulting packing is visually
/// dense and genuinely non-overlapping, yet no longer shows the original lattice rows.
fn relax_overlaps(points: &mut [V3], separation: f32) {
    let count = points.len();
    if count < 2 {
        return;
    }
    let mut grid = SpatialGrid::new(separation, count);
    let mut proxies: Vec<Particle> = points
        .iter()
        .map(|position| Particle::new(*position, ZERO, 0.05, 1.0))
        .collect();
    let tolerance = separation * 1.0e-4;
    for _ in 0..RELAXATION_SWEEPS {
        for (proxy, position) in proxies.iter_mut().zip(points.iter()) {
            proxy.position = *position;
        }
        grid.rebuild(&proxies);
        let mut largest_overlap = 0.0_f32;
        for index in 0..count {
            let mut position = points[index];
            grid.for_each_neighbor(index, |other_index| {
                if other_index <= index {
                    return;
                }
                let mut offset = sub(points[other_index], position);
                let mut distance_squared = dot(offset, offset);
                if distance_squared >= separation * separation {
                    return;
                }
                if distance_squared <= 1.0e-20 {
                    // Coincident centres are practically impossible after the random
                    // jitter, but a deterministic fallback keeps the sweep well-defined.
                    let angle = index as f32 * 2.399_963_1;
                    offset = [angle.cos(), 0.0, angle.sin()];
                    distance_squared = 1.0;
                }
                let distance = distance_squared.sqrt();
                let overlap = separation - distance;
                largest_overlap = largest_overlap.max(overlap);
                let correction = scale(offset, 0.5 * overlap / distance);
                position = sub(position, correction);
                points[other_index] = add(points[other_index], correction);
            });
            points[index] = position;
        }
        if largest_overlap <= tolerance {
            break;
        }
    }
    // Any residual overlap is far below one micrometre after the sweeps above.
}

/// Connects each retained lattice site to its existing FCC nearest neighbours.
///
/// The topology is fixed by the original lattice coordinates, not by a distance cutoff:
/// even after substantial jitter the same twelve-neighbour graph remains connected and
/// every bond rest length is computed from the relaxed particle poses.
fn lattice_bonds(particles: &[Particle], lattice: &[[i32; 3]]) -> Vec<Bond> {
    let mut index_of: HashMap<[i32; 3], usize> = HashMap::with_capacity(lattice.len());
    for (index, coordinates) in lattice.iter().enumerate() {
        index_of.insert(*coordinates, index);
    }
    let mut pairs = Vec::with_capacity(lattice.len() * 6);
    for (index, coordinates) in lattice.iter().enumerate() {
        for offset in FCC_NEIGHBOURS {
            let neighbour = [
                coordinates[0] + offset[0],
                coordinates[1] + offset[1],
                coordinates[2] + offset[2],
            ];
            if let Some(&other) = index_of.get(&neighbour) {
                if other > index {
                    pairs.push((index, other));
                }
            }
        }
    }
    pairs.sort_unstable();
    pairs
        .into_iter()
        .map(|(owner, other)| bond_between(particles, owner, other))
        .collect()
}

/// Radial multiplier of the clod boundary in a unit direction of normalized coordinates.
///
/// The ellipsoid semi-axis scaling happened before this function. Two positive lobes, a
/// large dent and low-frequency waviness make the silhouette clearly irregular rather than
/// a smooth ellipsoid or an axis-aligned block.
fn clod_boundary(direction: V3) -> f32 {
    let smooth = |edge0: f32, edge1: f32, value: f32| {
        let t = ((value - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    let bulge = normalized([0.62, 0.38, 0.30]).unwrap_or([0.0, 1.0, 0.0]);
    let secondary = normalized([-0.44, 0.52, -0.74]).unwrap_or([0.0, 1.0, 0.0]);
    let dent = normalized([-0.62, -0.28, 0.58]).unwrap_or([0.0, 1.0, 0.0]);
    let ridge = normalized([0.10, 0.75, 0.65]).unwrap_or([0.0, 1.0, 0.0]);

    let mut boundary = 1.0;
    boundary += 0.30 * smooth(0.20, 1.0, dot(direction, bulge));
    boundary += 0.18 * smooth(0.32, 1.0, dot(direction, secondary));
    boundary += 0.10 * smooth(0.45, 1.0, dot(direction, ridge));
    boundary -= 0.30 * smooth(0.20, 1.0, dot(direction, dent));
    // Broad non-periodic surface waviness in three directions breaks the remaining
    // ellipsoidal symmetry without making the clod noisy at the grain scale.
    boundary += 0.085 * (3.4 * direction[0] + 0.7).sin() * (2.8 * direction[1] - 0.4).cos();
    boundary += 0.070 * (3.1 * direction[2] + 1.3 * direction[0] + 0.9).sin();
    boundary += 0.050 * (4.7 * direction[2] - 2.2 * direction[1] + 0.2).cos();
    boundary.clamp(0.50, 1.55)
}

fn clod_orientation() -> [f32; 4] {
    let rotate_axis = |axis: V3, angle: f32| {
        let half = angle * 0.5;
        let sine = half.sin();
        [axis[0] * sine, axis[1] * sine, axis[2] * sine, half.cos()]
    };
    // Tilt the ellipse and its FCC lattice together; the lattice is deliberately not
    // aligned with the world axes so the volume cannot read as an axis-aligned block.
    let yaw = rotate_axis([0.0, 1.0, 0.0], 0.42);
    let pitch = rotate_axis([1.0, 0.0, 0.0], 0.17);
    let roll = rotate_axis([0.0, 0.0, 1.0], -0.23);
    quat_mul(quat_mul(yaw, pitch), roll)
}

fn mean_position(positions: &[V3]) -> V3 {
    if positions.is_empty() {
        return [0.0; 3];
    }
    let mut sum = [0.0; 3];
    for position in positions {
        sum = add(sum, *position);
    }
    scale(sum, (positions.len() as f32).recip())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bond::{bond_links, INVALID_BOND, MAX_BONDS_PER_PARTICLE};
    use crate::math::length;

    #[test]
    fn clod_is_deterministic_irregular_and_packed() {
        let material = SoilMaterial::DRY_SOIL;
        let first = cohesive_clod(900, 0.065, &material, 0.0);
        let second = cohesive_clod(900, 0.065, &material, 0.0);
        assert_eq!(first.particles.len(), 900);
        assert_eq!(first.particles, second.particles);
        assert_eq!(first.bonds, second.bonds);
        assert!(!first.bonds.is_empty(), "dry soil must form cohesive bonds");

        let mut min = [f32::INFINITY; 3];
        let mut max = [f32::NEG_INFINITY; 3];
        for particle in &first.particles {
            for axis in 0..3 {
                min[axis] = min[axis].min(particle.position[axis]);
                max[axis] = max[axis].max(particle.position[axis]);
            }
        }
        let extents = [max[0] - min[0], max[1] - min[1], max[2] - min[2]];
        assert!(
            extents[0] > extents[1] * 1.45 && extents[2] > extents[1] * 1.10,
            "the clod should be a flattened, elongated volume: {extents:?}"
        );
        let box_volume = extents[0] * extents[1] * extents[2];
        let grain_volume = 900.0 * (4.0 / 3.0) * std::f32::consts::PI * 0.065_f32.powi(3);
        assert!(
            grain_volume / box_volume < 0.5,
            "the clod fills the bounding box like a cube: {grain_volume} / {box_volume}"
        );
        // The eight bounding-box corners are far outside a lumpy ellipsoid; a cubic group
        // would have grains close to all of them.
        let margin = extents[1] * 0.12;
        for corner in 0..8 {
            let target = [
                if corner & 1 == 0 { min[0] } else { max[0] },
                if corner & 2 == 0 { min[1] } else { max[1] },
                if corner & 4 == 0 { min[2] } else { max[2] },
            ];
            let distance = first
                .particles
                .iter()
                .map(|particle| length(sub(particle.position, target)))
                .fold(f32::INFINITY, f32::min);
            assert!(
                distance > margin,
                "corner {corner} is occupied like a cube corner ({distance} <= {margin})"
            );
        }
        for (index, particle) in first.particles.iter().enumerate() {
            assert!(particle.position[1] > particle.radius);
            for other in first.particles.iter().skip(index + 1) {
                let distance = length(sub(particle.position, other.position));
                assert!(
                    distance >= particle.radius + other.radius - 1.0e-5,
                    "grains {index} overlap: {distance}"
                );
            }
        }
    }

    #[test]
    fn clod_starts_two_metres_above_the_floor_and_falls_from_rest() {
        let clod = cohesive_clod(128, 0.065, &SoilMaterial::DRY_SOIL, 0.0);
        let lowest_surface = clod
            .particles
            .iter()
            .map(|particle| particle.position[1] - particle.radius)
            .fold(f32::INFINITY, f32::min);
        assert!(
            (lowest_surface - START_GAP).abs() < 1.0e-5,
            "unexpected start height: {lowest_surface}, wanted {START_GAP}"
        );
        let mean_velocity = clod.particles.iter().fold([0.0_f32; 3], |sum, particle| {
            [
                sum[0] + particle.velocity[0],
                sum[1] + particle.velocity[1],
                sum[2] + particle.velocity[2],
            ]
        });
        let mean_velocity = scale(mean_velocity, 1.0 / clod.particles.len() as f32);
        assert!(
            mean_velocity[1].abs() < 1.0e-5,
            "the clod should fall from rest, mean vertical velocity is {}",
            mean_velocity[1]
        );
        assert!(
            (lowest_surface - 2.0).abs() < 1.0e-5,
            "the interactive clod should start two metres above the floor"
        );
    }

    #[test]
    fn clod_bond_network_is_connected_and_within_adjacency_capacity() {
        let clod = cohesive_clod(512, 0.065, &SoilMaterial::DRY_SOIL, 0.0);
        let links = bond_links(clod.particles.len(), &clod.bonds);
        let mut visited = vec![false; clod.particles.len()];
        let mut stack = vec![0_usize];
        visited[0] = true;
        while let Some(index) = stack.pop() {
            for slot in 0..MAX_BONDS_PER_PARTICLE {
                let link = links[index * MAX_BONDS_PER_PARTICLE + slot];
                if link == INVALID_BOND {
                    continue;
                }
                let bond = clod.bonds[link as usize];
                let other = if bond.owner as usize == index {
                    bond.other as usize
                } else {
                    bond.owner as usize
                };
                if !visited[other] {
                    visited[other] = true;
                    stack.push(other);
                }
            }
        }
        assert!(
            visited.iter().all(|value| *value),
            "the clod split into islands"
        );
        let average_degree = 2.0 * clod.bonds.len() as f32 / clod.particles.len() as f32;
        assert!(
            average_degree > 8.0,
            "the bond network is too sparse: {average_degree}"
        );
        let mut count = vec![0_usize; clod.particles.len()];
        for bond in &clod.bonds {
            count[bond.owner as usize] += 1;
            count[bond.other as usize] += 1;
        }
        assert!(count.iter().all(|degree| *degree <= MAX_BONDS_PER_PARTICLE));
        // The jitter and relaxation must not leave the typical bond at an absurd stretch:
        // the actual rest geometry is taken from these poses, so this is mostly a sanity
        // check on the generated packing density.
        let mean_rest_length: f32 =
            clod.bonds.iter().map(|bond| bond.rest_length).sum::<f32>() / clod.bonds.len() as f32;
        assert!(
            mean_rest_length > 2.0 * 0.065 && mean_rest_length < 2.6 * 0.065,
            "unexpected mean bond length {mean_rest_length}"
        );
    }

    #[test]
    fn cohesionless_gravel_uses_the_same_shape_without_bonds() {
        let gravel = cohesive_clod(400, 0.065, &SoilMaterial::GRAVEL, 0.0);
        assert_eq!(gravel.particles.len(), 400);
        assert!(gravel.bonds.is_empty());
        let dry = cohesive_clod(400, 0.065, &SoilMaterial::DRY_SOIL, 0.0);
        assert_eq!(dry.particles.len(), 400);
        assert!(!dry.bonds.is_empty());
        // Both volumes have the same broad silhouette; only the bonding differs.
        let bounds = |clod: &SoilClod| {
            let mut min = [f32::INFINITY; 3];
            let mut max = [f32::NEG_INFINITY; 3];
            for particle in &clod.particles {
                for axis in 0..3 {
                    min[axis] = min[axis].min(particle.position[axis]);
                    max[axis] = max[axis].max(particle.position[axis]);
                }
            }
            [max[0] - min[0], max[1] - min[1], max[2] - min[2]]
        };
        let a = bounds(&gravel);
        let b = bounds(&dry);
        for axis in 0..3 {
            assert!((a[axis] - b[axis]).abs() < 1.5e-5, "{a:?} vs {b:?}");
        }
    }

    #[test]
    fn custom_drop_height_moves_the_lowest_surface_above_the_floor() {
        let material = SoilMaterial::DRY_SOIL;
        for drop_height in [0.0_f32, 0.5, 2.0, 3.75, 8.0] {
            for floor_height in [0.0_f32, 1.5] {
                let clod =
                    cohesive_clod_with_drop_height(96, 0.065, &material, floor_height, drop_height);
                assert_eq!(clod.particles.len(), 96);
                let lowest_surface = clod
                    .particles
                    .iter()
                    .map(|particle| particle.position[1] - particle.radius)
                    .fold(f32::INFINITY, f32::min);
                let expected = floor_height + drop_height;
                assert!(
                    (lowest_surface - expected).abs() < 1.0e-4,
                    "drop {drop_height} above floor {floor_height}: lowest surface {lowest_surface}, expected {expected}"
                );
                let mean_vertical_velocity =
                    clod.particles.iter().map(|p| p.velocity[1]).sum::<f32>()
                        / clod.particles.len() as f32;
                assert!(
                    mean_vertical_velocity.abs() < 1.0e-5,
                    "a clod with a custom drop height must still start from rest"
                );
            }
        }
    }

    #[test]
    fn drop_height_only_translates_the_generated_clod() {
        let material = SoilMaterial::DRY_SOIL;
        let base = cohesive_clod(192, 0.065, &material, 0.0);
        let raised = cohesive_clod_with_drop_height(192, 0.065, &material, 0.0, 5.25);
        let shift = 5.25 - START_GAP;
        assert_eq!(base.bonds.len(), raised.bonds.len());
        for (base_bond, raised_bond) in base.bonds.iter().zip(&raised.bonds) {
            assert_eq!(base_bond.owner, raised_bond.owner);
            assert_eq!(base_bond.other, raised_bond.other);
            // The bonds are rebuilt from the translated positions, so allow the rounding
            // noise of adding the lift before subtracting the two centres.
            assert!((base_bond.rest_length - raised_bond.rest_length).abs() < 1.0e-5);
            for axis in 0..3 {
                assert!((base_bond.rest_local[axis] - raised_bond.rest_local[axis]).abs() < 1.0e-5);
            }
        }
        for (base_particle, raised_particle) in base.particles.iter().zip(&raised.particles) {
            assert!((raised_particle.position[0] - base_particle.position[0]).abs() < 1.0e-5);
            assert!(
                (raised_particle.position[1] - base_particle.position[1] - shift).abs() < 1.0e-4
            );
            assert!((raised_particle.position[2] - base_particle.position[2]).abs() < 1.0e-5);
            for axis in 0..3 {
                assert!(
                    (raised_particle.velocity[axis] - base_particle.velocity[axis]).abs() < 1.0e-5
                );
            }
        }
    }

    #[test]
    fn the_editor_range_upper_bound_produces_enough_lattice_sites() {
        // The interactive editor allows up to 8192 grains. The envelope must generate at
        // least that many lattice candidates without changing the default clod behaviour.
        for count in [256_usize, 2048, 8192] {
            let clod =
                cohesive_clod_with_drop_height(count, 0.065, &SoilMaterial::DRY_SOIL, 0.0, 2.0);
            assert_eq!(clod.particles.len(), count);
            assert!(
                !clod.bonds.is_empty(),
                "count {count} lost its bond network"
            );
            assert!(clod
                .particles
                .iter()
                .all(|particle| particle.position[1] > particle.radius));
        }
    }

    #[test]
    fn a_zero_count_clod_is_empty_for_any_valid_drop_height() {
        let clod = cohesive_clod_with_drop_height(0, 0.065, &SoilMaterial::DRY_SOIL, 0.0, 4.0);
        assert!(clod.particles.is_empty());
        assert!(clod.bonds.is_empty());
    }

    #[test]
    #[should_panic(expected = "drop height")]
    fn negative_drop_height_is_rejected() {
        let _ = cohesive_clod_with_drop_height(16, 0.065, &SoilMaterial::DRY_SOIL, 0.0, -0.1);
    }

    #[test]
    #[should_panic(expected = "drop height")]
    fn non_finite_drop_height_is_rejected() {
        let _ = cohesive_clod_with_drop_height(16, 0.065, &SoilMaterial::DRY_SOIL, 0.0, f32::NAN);
    }
}
