//! A count-free spatial hash grid over linked cells.
//!
//! Rebuilding is O(n): every particle is pushed onto the head of its hashed cell. Querying
//! visits the 27 cells around a particle and traverses their short linked lists. Each
//! candidate is checked against its stored integer cell, so hash collisions cannot create a
//! false contact. The CPU and WGSL implementations use the same cell size and hash function.

use crate::particle::Particle;

const HASH_X: u32 = 0x9e37_79b1;
const HASH_Y: u32 = 0x85eb_ca77;
const HASH_Z: u32 = 0xc2b2_ae3d;

/// Reusable acceleration structure for neighbour queries between spherical particles.
///
/// `cell_size` must be at least twice the largest particle radius, so every touching pair is
/// in the same or an adjacent cell on each axis.
#[derive(Clone, Debug)]
pub struct SpatialGrid {
    cell_size: f32,
    inverse_cell_size: f32,
    table_mask: usize,
    heads: Vec<i32>,
    next: Vec<i32>,
    cells: Vec<[i32; 3]>,
}

impl SpatialGrid {
    /// Allocates a grid whose hash table holds about four slots per particle.
    pub fn new(cell_size: f32, particle_capacity: usize) -> Self {
        assert!(
            cell_size.is_finite() && cell_size > 0.0,
            "spatial grid cell size must be positive"
        );
        let table_size = (particle_capacity.saturating_mul(4))
            .max(64)
            .next_power_of_two();
        Self {
            cell_size,
            inverse_cell_size: cell_size.recip(),
            table_mask: table_size - 1,
            heads: vec![-1; table_size],
            next: vec![-1; particle_capacity],
            cells: vec![[0; 3]; particle_capacity],
        }
    }

    pub fn cell_size(&self) -> f32 {
        self.cell_size
    }

    pub fn table_len(&self) -> usize {
        self.heads.len()
    }

    /// Inserts all particles into cell lists. The previous contents are discarded.
    pub fn rebuild(&mut self, particles: &[Particle]) {
        let particle_count = particles.len();
        if self.next.len() < particle_count {
            self.next.resize(particle_count, -1);
            self.cells.resize(particle_count, [0; 3]);
        }

        let required = particle_count.saturating_mul(4).max(64).next_power_of_two();
        if required > self.heads.len() {
            self.heads.resize(required, -1);
            self.table_mask = required - 1;
        }
        self.heads.fill(-1);
        for (index, particle) in particles.iter().enumerate() {
            let cell = self.cell_coords(particle.position);
            let slot = self.cell_hash(cell);
            self.cells[index] = cell;
            self.next[index] = self.heads[slot];
            self.heads[slot] = index as i32;
        }
    }

    /// Visits each other particle in the 3×3×3 block of cells around `particle_index`.
    ///
    /// The callback can be called at most once per other particle. Order depends on cell
    /// insertion order and is not part of the API contract.
    #[inline]
    pub fn for_each_neighbor(&self, particle_index: usize, mut visit: impl FnMut(usize)) {
        let origin = self.cells[particle_index];

        for dz in -1..=1 {
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let cell = [
                        origin[0].wrapping_add(dx),
                        origin[1].wrapping_add(dy),
                        origin[2].wrapping_add(dz),
                    ];
                    let slot = self.cell_hash(cell);
                    let mut candidate = self.heads[slot];
                    while candidate >= 0 {
                        let candidate_index = candidate as usize;
                        let other = self.cells[candidate_index];
                        // A hashed slot can contain cells that are not neighbours of this
                        // particle and the same slot can be reached by several of the 27
                        // probes. Accept only the exact cell currently being probed: this
                        // rejects distant hash collisions and visits every neighbour once.
                        if candidate_index != particle_index && other == cell {
                            visit(candidate_index);
                        }
                        candidate = self.next[candidate_index];
                    }
                }
            }
        }
    }

    #[inline]
    pub(crate) fn cell_coords(&self, position: [f32; 3]) -> [i32; 3] {
        [
            (position[0] * self.inverse_cell_size).floor() as i32,
            (position[1] * self.inverse_cell_size).floor() as i32,
            (position[2] * self.inverse_cell_size).floor() as i32,
        ]
    }

    #[inline]
    fn cell_hash(&self, cell: [i32; 3]) -> usize {
        let mut hash = (cell[0] as u32).wrapping_mul(HASH_X)
            ^ (cell[1] as u32).wrapping_mul(HASH_Y)
            ^ (cell[2] as u32).wrapping_mul(HASH_Z);
        hash ^= hash >> 16;
        hash = hash.wrapping_mul(0x7feb_352d);
        hash ^= hash >> 15;
        hash = hash.wrapping_mul(0x846c_a68b);
        hash ^= hash >> 16;
        (hash as usize) & self.table_mask
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn particle(position: [f32; 3]) -> Particle {
        Particle::new(position, [0.0; 3], 0.05, 1.0)
    }

    fn neighbors(grid: &SpatialGrid, index: usize) -> Vec<usize> {
        let mut found = Vec::new();
        grid.for_each_neighbor(index, |neighbor| found.push(neighbor));
        found.sort_unstable();
        found
    }

    #[test]
    fn neighbours_are_found_across_cell_boundaries_and_include_diagonals() {
        let particles = vec![
            particle([0.099, 0.05, 0.05]),
            particle([0.101, 0.05, 0.05]),
            particle([0.101, 0.049, 0.101]),
            particle([4.0, 4.0, 4.0]),
        ];
        let mut grid = SpatialGrid::new(0.1, particles.len());
        grid.rebuild(&particles);

        assert_eq!(neighbors(&grid, 0), vec![1, 2]);
        assert_eq!(neighbors(&grid, 1), vec![0, 2]);
        assert!(neighbors(&grid, 3).is_empty());
    }

    #[test]
    fn hash_collisions_do_not_return_particles_from_distant_cells() {
        // Tiny tables force collisions between the two clusters.
        let mut particles = Vec::new();
        for z in 0..4 {
            for y in 0..4 {
                for x in 0..4 {
                    particles.push(particle([x as f32 * 0.1, y as f32 * 0.1, z as f32 * 0.1]));
                }
            }
        }
        for i in 0..8 {
            particles.push(particle([100.0 + i as f32 * 0.1, -50.0, 80.0]));
        }
        let mut grid = SpatialGrid::new(0.1, 2);
        assert_eq!(grid.table_len(), 64);
        grid.rebuild(&particles);

        for index in 0..particles.len() {
            let origin = grid.cell_coords(particles[index].position);
            for neighbor in neighbors(&grid, index) {
                let cell = grid.cell_coords(particles[neighbor].position);
                assert!(
                    (cell[0] - origin[0]).abs() <= 1
                        && (cell[1] - origin[1]).abs() <= 1
                        && (cell[2] - origin[2]).abs() <= 1,
                    "distant hash collision leaked into the neighbours"
                );
            }
        }
    }

    #[test]
    fn grid_neighbor_sets_match_brute_force_for_irregular_coordinates() {
        let mut particles = Vec::new();
        let mut state = 0x1234_5678_u32;
        for _ in 0..160 {
            let mut next = || {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (state >> 8) as f32 / 16_777_216.0
            };
            particles.push(particle([
                next() * 1.2 - 0.6,
                next() * 1.2 - 0.6,
                next() * 1.2 - 0.6,
            ]));
        }

        let mut grid = SpatialGrid::new(0.1, particles.len());
        grid.rebuild(&particles);

        for index in 0..particles.len() {
            let origin = grid.cell_coords(particles[index].position);
            let mut expected = Vec::new();
            for (other_index, other) in particles.iter().enumerate() {
                if index == other_index {
                    continue;
                }
                let cell = grid.cell_coords(other.position);
                if (cell[0] - origin[0]).abs() <= 1
                    && (cell[1] - origin[1]).abs() <= 1
                    && (cell[2] - origin[2]).abs() <= 1
                {
                    expected.push(other_index);
                }
            }
            assert_eq!(neighbors(&grid, index), expected);
        }
    }
}
