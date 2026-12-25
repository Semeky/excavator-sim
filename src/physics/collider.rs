//! Collision shapes supported by the physics core.

use crate::math::Vec3;

/// A local-space collision shape.
///
/// Planes are infinite half-spaces: their positive side is empty and their surface passes
/// through the owning body's position. A plane's normal is transformed by the body's rotation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Collider {
    Box { half_extents: Vec3 },
    Plane { normal: Vec3 },
}

impl Collider {
    pub fn cuboid(half_extents: Vec3) -> Self {
        debug_assert!(
            half_extents.x > 0.0 && half_extents.y > 0.0 && half_extents.z > 0.0,
            "box half extents must be positive"
        );
        Self::Box { half_extents }
    }

    pub fn plane(normal: Vec3) -> Self {
        debug_assert!(normal.length_squared() > 0.0, "a plane needs a normal");
        Self::Plane {
            normal: normal.normalized(),
        }
    }

    /// Radius of a sphere around the body's center that contains the shape, if finite.
    pub fn bounding_radius(self) -> f32 {
        match self {
            Self::Box { half_extents } => half_extents.length(),
            Self::Plane { .. } => f32::INFINITY,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plane_normal_is_normalized_at_construction() {
        let Collider::Plane { normal } = Collider::plane(Vec3::new(0.0, 3.0, 4.0)) else {
            panic!("expected a plane collider");
        };

        assert!((normal.length() - 1.0).abs() < 1.0e-6);
        assert!((normal.y - 0.6).abs() < 1.0e-6);
    }

    #[test]
    fn box_bounding_radius_is_its_half_space_diagonal() {
        let collider = Collider::cuboid(Vec3::new(1.0, 2.0, 2.0));

        assert!((collider.bounding_radius() - 3.0).abs() < 1.0e-6);
    }
}
