//! Procedural low-poly sphere used to draw DEM particles on the GPU.

use crate::cube::CubeVertex;
use crate::math::Vec3;
use std::collections::HashMap;

#[cfg(test)]
pub const LONGITUDE_SEGMENTS: u32 = 20;
#[cfg(test)]
pub const LATITUDE_SEGMENTS: u32 = 10;

/// Returns a unit-radius UV sphere with outward normals and counter-clockwise winding.
///
/// Seam columns duplicate positions so UVs (and later smooth shading attributes) can be
/// added without breaking triangles. Only position and normal are needed today.
#[cfg(test)]
pub fn sphere_geometry() -> (Vec<CubeVertex>, Vec<u16>) {
    sphere_geometry_with(LONGITUDE_SEGMENTS, LATITUDE_SEGMENTS)
}

/// Builds a smooth UV sphere with an explicit tessellation, used by the LOD buckets.
pub fn sphere_geometry_with(
    longitude_segments: u32,
    latitude_segments: u32,
) -> (Vec<CubeVertex>, Vec<u16>) {
    assert!(
        longitude_segments >= 3,
        "a sphere needs at least three longitudes"
    );
    assert!(
        latitude_segments >= 2,
        "a sphere needs at least two latitudes"
    );
    let longitude_count = longitude_segments + 1;
    let mut vertices =
        Vec::with_capacity((longitude_segments as usize + 1) * (latitude_segments as usize + 1));
    let mut indices = Vec::with_capacity((longitude_segments * latitude_segments * 6) as usize);

    for latitude in 0..=latitude_segments {
        let theta = std::f32::consts::PI * latitude as f32 / latitude_segments as f32;
        let (sin_theta, cos_theta) = theta.sin_cos();
        for longitude in 0..longitude_count {
            let phi = std::f32::consts::TAU * longitude as f32 / longitude_segments as f32;
            let (sin_phi, cos_phi) = phi.sin_cos();
            let position = [sin_theta * cos_phi, cos_theta, sin_theta * sin_phi];
            vertices.push(CubeVertex {
                position,
                normal: position,
            });
        }
    }

    for latitude in 0..latitude_segments {
        for longitude in 0..longitude_segments {
            let top_left = latitude * longitude_count + longitude;
            let bottom_left = top_left + longitude_count;
            let top_right = top_left + 1;
            let bottom_right = bottom_left + 1;
            indices.extend_from_slice(&[
                top_left as u16,
                top_right as u16,
                bottom_left as u16,
                bottom_left as u16,
                top_right as u16,
                bottom_right as u16,
            ]);
        }
    }
    (vertices, indices)
}

/// Builds a faceted, radially displaced rock. Every triangle owns its three vertices and a
/// flat face normal, which gives gravel and stones angular highlights even at LOD 0.
///
/// `subdivisions` is the icosahedron subdivision level: 0 gives 20 faces, 1 gives 80 and 2
/// gives 320. All subdivision levels share the same radial silhouette function so LOD
/// transitions preserve the shape family.
pub fn rock_geometry(subdivisions: u32) -> (Vec<CubeVertex>, Vec<u16>) {
    assert!(
        subdivisions <= 2,
        "rock LOD supports at most two subdivisions"
    );

    let golden_ratio = (1.0 + 5.0_f32.sqrt()) * 0.5;
    let mut positions: Vec<Vec3> = [
        (-1.0, golden_ratio, 0.0),
        (1.0, golden_ratio, 0.0),
        (-1.0, -golden_ratio, 0.0),
        (1.0, -golden_ratio, 0.0),
        (0.0, -1.0, golden_ratio),
        (0.0, 1.0, golden_ratio),
        (0.0, -1.0, -golden_ratio),
        (0.0, 1.0, -golden_ratio),
        (golden_ratio, 0.0, -1.0),
        (golden_ratio, 0.0, 1.0),
        (-golden_ratio, 0.0, -1.0),
        (-golden_ratio, 0.0, 1.0),
    ]
    .into_iter()
    .map(|(x, y, z)| Vec3::new(x, y, z).normalized())
    .collect();

    let mut faces: Vec<[u32; 3]> = [
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ]
    .into_iter()
    .collect();

    for face in &mut faces {
        let a = positions[face[0] as usize];
        let b = positions[face[1] as usize];
        let c = positions[face[2] as usize];
        if (b - a).cross(c - a).dot(a + b + c) < 0.0 {
            face.swap(1, 2);
        }
    }

    for _ in 0..subdivisions {
        let mut midpoint_cache = HashMap::new();
        let mut children = Vec::with_capacity(faces.len() * 4);
        for [a, b, c] in faces {
            let ab = midpoint_vertex(a, b, &mut positions, &mut midpoint_cache);
            let bc = midpoint_vertex(b, c, &mut positions, &mut midpoint_cache);
            let ca = midpoint_vertex(c, a, &mut positions, &mut midpoint_cache);
            children.extend_from_slice(&[[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]);
        }
        faces = children;
    }

    let displaced: Vec<Vec3> = positions
        .iter()
        .map(|direction| *direction * rock_radius(*direction))
        .collect();
    let mut vertices = Vec::with_capacity(faces.len() * 3);
    let mut indices = Vec::with_capacity(faces.len() * 3);

    for [a, b, c] in faces {
        let pa = displaced[a as usize];
        let pb = displaced[b as usize];
        let pc = displaced[c as usize];
        let mut normal = (pb - pa).cross(pc - pa).normalized();
        let (b_position, c_position) = if normal.dot(pa + pb + pc) < 0.0 {
            normal = -normal;
            (pc, pb)
        } else {
            (pb, pc)
        };

        let base = u16::try_from(vertices.len()).expect("rock LOD has fewer than 65536 vertices");
        vertices.push(CubeVertex {
            position: [pa.x, pa.y, pa.z],
            normal: [normal.x, normal.y, normal.z],
        });
        vertices.push(CubeVertex {
            position: [b_position.x, b_position.y, b_position.z],
            normal: [normal.x, normal.y, normal.z],
        });
        vertices.push(CubeVertex {
            position: [c_position.x, c_position.y, c_position.z],
            normal: [normal.x, normal.y, normal.z],
        });
        indices.extend_from_slice(&[base, base + 1, base + 2]);
    }

    (vertices, indices)
}

fn midpoint_vertex(
    a: u32,
    b: u32,
    positions: &mut Vec<Vec3>,
    cache: &mut HashMap<(u32, u32), u32>,
) -> u32 {
    let key = (a.min(b), a.max(b));
    if let Some(index) = cache.get(&key) {
        return *index;
    }
    let midpoint = (positions[a as usize] + positions[b as usize]).normalized();
    let index = positions.len() as u32;
    positions.push(midpoint);
    cache.insert(key, index);
    index
}

/// Shared radial silhouette for every rock LOD. The maximum radius is exactly one; the
/// renderer's per-instance scale can therefore never make a grain exceed its physical radius.
fn rock_radius(direction: Vec3) -> f32 {
    let lobe_a = (direction.x * 3.7 + 0.8).sin() * (direction.y * 2.9 - 0.3).cos();
    let lobe_b = (direction.z * 4.3 + direction.x * 1.9).sin()
        * (direction.y * 3.1 + direction.z * 1.3).cos();
    (0.90 + 0.085 * lobe_a + 0.05 * lobe_b).clamp(0.78, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sphere_is_unit_radius_with_unit_normals() {
        let (vertices, _) = sphere_geometry();
        assert_eq!(vertices.len(), 21 * 11);
        for vertex in &vertices {
            let position = vertex.position;
            let normal = vertex.normal;
            let radius_squared = position.iter().map(|value| value * value).sum::<f32>();
            let normal_squared = normal.iter().map(|value| value * value).sum::<f32>();
            assert!((radius_squared - 1.0).abs() < 1.0e-5);
            assert!((normal_squared - 1.0).abs() < 1.0e-5);
            assert!((position[0] - normal[0]).abs() < 1.0e-6);
            assert!((position[1] - normal[1]).abs() < 1.0e-6);
            assert!((position[2] - normal[2]).abs() < 1.0e-6);
        }
    }

    #[test]
    fn sphere_triangles_are_front_facing_outward_and_indices_are_valid() {
        let (vertices, indices) = sphere_geometry();
        assert_eq!(indices.len(), 20 * 10 * 6);
        assert!(indices
            .iter()
            .all(|index| usize::from(*index) < vertices.len()));

        for triangle in indices.chunks_exact(3) {
            let a = vertices[triangle[0] as usize];
            let b = vertices[triangle[1] as usize];
            let c = vertices[triangle[2] as usize];
            let ab = [
                b.position[0] - a.position[0],
                b.position[1] - a.position[1],
                b.position[2] - a.position[2],
            ];
            let ac = [
                c.position[0] - a.position[0],
                c.position[1] - a.position[1],
                c.position[2] - a.position[2],
            ];
            let cross = [
                ab[1] * ac[2] - ab[2] * ac[1],
                ab[2] * ac[0] - ab[0] * ac[2],
                ab[0] * ac[1] - ab[1] * ac[0],
            ];
            let dot_an = |v: [f32; 3], n: [f32; 3]| v[0] * n[0] + v[1] * n[1] + v[2] * n[2];
            // The triangles touching a pole are degenerate (one duplicated pole vertex).
            if dot_an(cross, cross) > 1.0e-12 {
                assert!(dot_an(cross, a.normal) > 0.0);
            }
        }
    }

    #[test]
    fn sphere_lods_reduce_the_triangle_count_without_changing_the_shape() {
        for (longitudes, latitudes, expected_indices) in
            [(20, 10, 1_200), (12, 6, 432), (8, 4, 192)]
        {
            let (vertices, indices) = sphere_geometry_with(longitudes, latitudes);
            assert_eq!(
                vertices.len(),
                (longitudes as usize + 1) * (latitudes as usize + 1)
            );
            assert_eq!(indices.len(), expected_indices);
            assert!(vertices.iter().all(|vertex| {
                let length_squared = vertex.position.iter().map(|v| v * v).sum::<f32>();
                (length_squared - 1.0).abs() < 1.0e-5
            }));
        }
    }

    #[test]
    fn rock_lods_are_faceted_outward_and_fit_the_physical_radius() {
        let mut triangle_counts = Vec::new();
        for subdivisions in 0..=2 {
            let (vertices, indices) = rock_geometry(subdivisions);
            assert_eq!(vertices.len(), indices.len());
            assert_eq!(vertices.len() % 3, 0);
            triangle_counts.push(indices.len() / 3);
            assert!(indices
                .iter()
                .all(|index| usize::from(*index) < vertices.len()));

            for triangle in vertices.chunks_exact(3) {
                let a = triangle[0];
                let b = triangle[1];
                let c = triangle[2];
                let ab = Vec3::new(
                    b.position[0] - a.position[0],
                    b.position[1] - a.position[1],
                    b.position[2] - a.position[2],
                );
                let ac = Vec3::new(
                    c.position[0] - a.position[0],
                    c.position[1] - a.position[1],
                    c.position[2] - a.position[2],
                );
                let normal = Vec3::new(a.normal[0], a.normal[1], a.normal[2]);
                assert!((normal.length_squared() - 1.0).abs() < 1.0e-5);
                assert!(
                    ab.cross(ac).dot(normal) > 0.0,
                    "rock face winding is inverted"
                );
                for vertex in triangle {
                    let position =
                        Vec3::new(vertex.position[0], vertex.position[1], vertex.position[2]);
                    assert!(position.length() <= 1.0 + 1.0e-5);
                    assert!(position.length() >= 0.77);
                }
            }
        }
        assert_eq!(triangle_counts, vec![20, 80, 320]);
    }
}
