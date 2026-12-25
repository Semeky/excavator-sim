//! Procedural low-poly sphere used to draw DEM particles on the GPU.

use crate::cube::CubeVertex;

pub const LONGITUDE_SEGMENTS: u32 = 20;
pub const LATITUDE_SEGMENTS: u32 = 10;

/// Returns a unit-radius UV sphere with outward normals and counter-clockwise winding.
///
/// Seam columns duplicate positions so UVs (and later smooth shading attributes) can be
/// added without breaking triangles. Only position and normal are needed today.
pub fn sphere_geometry() -> (Vec<CubeVertex>, Vec<u16>) {
    let longitude_count = LONGITUDE_SEGMENTS + 1;
    let mut vertices =
        Vec::with_capacity((LONGITUDE_SEGMENTS as usize + 1) * (LATITUDE_SEGMENTS as usize + 1));
    let mut indices = Vec::with_capacity((LONGITUDE_SEGMENTS * LATITUDE_SEGMENTS * 6) as usize);

    for latitude in 0..=LATITUDE_SEGMENTS {
        let theta = std::f32::consts::PI * latitude as f32 / LATITUDE_SEGMENTS as f32;
        let (sin_theta, cos_theta) = theta.sin_cos();
        for longitude in 0..longitude_count {
            let phi = std::f32::consts::TAU * longitude as f32 / LONGITUDE_SEGMENTS as f32;
            let (sin_phi, cos_phi) = phi.sin_cos();
            let position = [sin_theta * cos_phi, cos_theta, sin_theta * sin_phi];
            vertices.push(CubeVertex {
                position,
                normal: position,
            });
        }
    }

    for latitude in 0..LATITUDE_SEGMENTS {
        for longitude in 0..LONGITUDE_SEGMENTS {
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
}
