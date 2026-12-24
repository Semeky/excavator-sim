//! Procedural unit cube. Each face owns four vertices so every face has a flat normal.

use bytemuck::{Pod, Zeroable};

pub const HALF_EXTENT: f32 = 0.9;
pub const VERTEX_COUNT: usize = 24;
pub const INDEX_COUNT: u32 = 36;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct CubeVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
}

/// Returns cube vertices and triangle indices with counter-clockwise front faces.
pub fn cube_geometry() -> ([CubeVertex; VERTEX_COUNT], [u16; INDEX_COUNT as usize]) {
    // Each triple is (outward normal, tangent, bitangent) with tangent x bitangent = normal.
    // Local quad corners: (-,-), (+,-), (+,+), (-,+), which gives CCW winding from outside.
    const FACES: [([f32; 3], [f32; 3], [f32; 3]); 6] = [
        ([0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]), // +Z
        ([0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]), // -Z
        ([1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]), // +X
        ([-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]), // -X
        ([0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]), // +Y
        ([0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]), // -Y
    ];
    const CORNERS: [(f32, f32); 4] = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)];
    const FACE_INDICES: [u16; 6] = [0, 1, 2, 0, 2, 3];

    let mut vertices = [CubeVertex {
        position: [0.0; 3],
        normal: [0.0; 3],
    }; VERTEX_COUNT];
    let mut indices = [0_u16; INDEX_COUNT as usize];

    for (face_index, (normal, tangent, bitangent)) in FACES.into_iter().enumerate() {
        let vertex_base = (face_index * 4) as u16;

        for (corner_index, (tangent_sign, bitangent_sign)) in CORNERS.into_iter().enumerate() {
            let mut position = [0.0; 3];
            for axis in 0..3 {
                position[axis] = HALF_EXTENT
                    * (normal[axis]
                        + tangent_sign * tangent[axis]
                        + bitangent_sign * bitangent[axis]);
            }
            vertices[face_index * 4 + corner_index] = CubeVertex { position, normal };
        }

        for (corner, index) in FACE_INDICES.into_iter().enumerate() {
            indices[face_index * 6 + corner] = vertex_base + index;
        }
    }

    (vertices, indices)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::Vec3;
    use std::collections::HashSet;

    fn position(vertex: CubeVertex) -> Vec3 {
        Vec3::new(vertex.position[0], vertex.position[1], vertex.position[2])
    }

    fn normal(vertex: CubeVertex) -> Vec3 {
        Vec3::new(vertex.normal[0], vertex.normal[1], vertex.normal[2])
    }

    #[test]
    fn cube_has_six_faces_and_valid_indices() {
        let (vertices, indices) = cube_geometry();
        let face_normals: HashSet<[i32; 3]> = vertices
            .iter()
            .map(|vertex| {
                [
                    vertex.normal[0] as i32,
                    vertex.normal[1] as i32,
                    vertex.normal[2] as i32,
                ]
            })
            .collect();

        assert_eq!(vertices.len(), 24);
        assert_eq!(indices.len(), INDEX_COUNT as usize);
        assert_eq!(face_normals.len(), 6);
        assert!(indices
            .iter()
            .all(|&index| usize::from(index) < vertices.len()));
    }

    #[test]
    fn every_triangle_is_front_facing_toward_its_outward_normal() {
        let (vertices, indices) = cube_geometry();

        for triangle in indices.chunks_exact(3) {
            let a = vertices[triangle[0] as usize];
            let b = vertices[triangle[1] as usize];
            let c = vertices[triangle[2] as usize];
            let geometric_normal = (position(b) - position(a)).cross(position(c) - position(a));

            assert!(geometric_normal.dot(normal(a)) > 0.0);
            assert_eq!(a.normal, b.normal);
            assert_eq!(a.normal, c.normal);
        }
    }

    #[test]
    fn cube_is_centered_and_fits_its_half_extent() {
        let (vertices, _) = cube_geometry();
        let mut min = [f32::INFINITY; 3];
        let mut max = [f32::NEG_INFINITY; 3];

        for vertex in vertices {
            for axis in 0..3 {
                min[axis] = min[axis].min(vertex.position[axis]);
                max[axis] = max[axis].max(vertex.position[axis]);
            }
            let normal = normal(vertex);
            assert!((normal.dot(normal) - 1.0).abs() < 1.0e-6);
        }

        for axis in 0..3 {
            assert!((min[axis] + HALF_EXTENT).abs() < 1.0e-6);
            assert!((max[axis] - HALF_EXTENT).abs() < 1.0e-6);
        }
    }
}
