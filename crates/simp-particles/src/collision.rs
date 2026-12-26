//! Contacts between a soft-sphere particle and environment or rigid-body geometry.

use crate::math::{
    add, cross, dot, length_squared, matrix_vec, normalized, normalized_quat, rotate_vector,
    rotate_vector_inverse, scale, sub, V3,
};
use crate::particle::Particle;

/// Infinite solid half-space. The free side satisfies `dot(normal, position) + offset >= 0`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlaneCollider {
    normal: V3,
    offset: f32,
}

impl PlaneCollider {
    /// Builds a plane whose normal points into the free half-space.
    ///
    /// For a floor at height `y`, pass `normal = [0, 1, 0]` and `offset = -y`.
    pub fn new(normal: V3, offset: f32) -> Self {
        let normal = normalized(normal).expect("plane normal must be non-zero");
        assert!(offset.is_finite(), "plane offset must be finite");
        Self { normal, offset }
    }

    pub fn normal(&self) -> V3 {
        self.normal
    }

    pub fn offset(&self) -> f32 {
        self.offset
    }
}

/// Oriented box obstacle that particles can touch.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ObbCollider {
    center: V3,
    half_extents: V3,
    /// Unit quaternion `[x, y, z, w]` mapping local box axes into world space.
    orientation: [f32; 4],
}

impl ObbCollider {
    pub fn new(center: V3, half_extents: V3, orientation: [f32; 4]) -> Self {
        assert!(
            half_extents
                .iter()
                .all(|component| component.is_finite() && *component > 0.0),
            "oriented box half extents must be positive"
        );
        assert!(
            center.iter().all(|component| component.is_finite()),
            "oriented box center must be finite"
        );
        let orientation = normalized_quat(orientation)
            .expect("oriented box quaternion must be finite and non-zero");
        Self {
            center,
            half_extents,
            orientation,
        }
    }

    pub fn center(&self) -> V3 {
        self.center
    }

    pub fn half_extents(&self) -> V3 {
        self.half_extents
    }

    pub fn orientation(&self) -> [f32; 4] {
        self.orientation
    }

    fn local_point(&self, point: V3) -> V3 {
        rotate_vector_inverse(self.orientation, sub(point, self.center))
    }
}

/// Static or moving obstacle that particles can touch.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ParticleCollider {
    Plane(PlaneCollider),
    Sphere { center: V3, radius: f32 },
    Aabb { center: V3, half_extents: V3 },
    Obb(ObbCollider),
}

impl ParticleCollider {
    pub fn plane(normal: V3, offset: f32) -> Self {
        Self::Plane(PlaneCollider::new(normal, offset))
    }

    pub fn sphere(center: V3, radius: f32) -> Self {
        assert!(
            radius.is_finite() && radius > 0.0,
            "collider sphere radius must be positive"
        );
        assert!(
            center.iter().all(|component| component.is_finite()),
            "collider sphere center must be finite"
        );
        Self::Sphere { center, radius }
    }

    pub fn aabb(center: V3, half_extents: V3) -> Self {
        assert!(
            half_extents
                .iter()
                .all(|component| component.is_finite() && *component > 0.0),
            "collider box half extents must be positive"
        );
        assert!(
            center.iter().all(|component| component.is_finite()),
            "collider box center must be finite"
        );
        Self::Aabb {
            center,
            half_extents,
        }
    }

    pub fn obb(center: V3, half_extents: V3, orientation: [f32; 4]) -> Self {
        Self::Obb(ObbCollider::new(center, half_extents, orientation))
    }

    /// Reference point used as the centre of mass by [`ParticleContactBody::kinematic`].
    pub fn center(&self) -> V3 {
        match *self {
            Self::Plane(_) => [0.0; 3],
            Self::Sphere { center, .. }
            | Self::Aabb { center, .. }
            | Self::Obb(ObbCollider { center, .. }) => center,
        }
    }
}

/// A contact in the particle's frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfaceContact {
    /// Unit normal pointing out of the solid and toward the particle.
    pub normal: V3,
    /// Positive overlap depth in metres.
    pub penetration: f32,
    /// Approximate contact point on the solid surface in world space.
    pub point: V3,
}

/// A rigid body as seen by the particle solver.
///
/// `inverse_mass == 0` and a zero inverse-inertia tensor describe either immovable static
/// geometry or a kinematic body. Giving such a body non-zero velocity makes its surface drag
/// particles along, while still preventing particles from moving the body itself.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ParticleContactBody {
    pub collider: ParticleCollider,
    pub center_of_mass: V3,
    pub linear_velocity: V3,
    pub angular_velocity: V3,
    pub inverse_mass: f32,
    /// Column-major world-space inverse inertia tensor around `center_of_mass`.
    pub inverse_inertia: [[f32; 3]; 3],
}

impl ParticleContactBody {
    /// Creates a moving body with infinite mass.
    pub fn kinematic(
        collider: ParticleCollider,
        linear_velocity: V3,
        angular_velocity: V3,
    ) -> Self {
        Self::dynamic(
            collider,
            collider.center(),
            linear_velocity,
            angular_velocity,
            0.0,
            [[0.0; 3]; 3],
        )
    }

    /// Creates a body with finite mass and a world-space inverse inertia tensor.
    pub fn dynamic(
        collider: ParticleCollider,
        center_of_mass: V3,
        linear_velocity: V3,
        angular_velocity: V3,
        inverse_mass: f32,
        inverse_inertia: [[f32; 3]; 3],
    ) -> Self {
        assert!(
            center_of_mass.iter().all(|value| value.is_finite())
                && linear_velocity.iter().all(|value| value.is_finite())
                && angular_velocity.iter().all(|value| value.is_finite()),
            "contact body state must be finite"
        );
        assert!(
            inverse_mass.is_finite() && inverse_mass >= 0.0,
            "contact body inverse mass must be finite and non-negative"
        );
        assert!(
            inverse_inertia
                .iter()
                .flatten()
                .all(|value| value.is_finite()),
            "contact body inverse inertia must be finite"
        );
        Self {
            collider,
            center_of_mass,
            linear_velocity,
            angular_velocity,
            inverse_mass,
            inverse_inertia,
        }
    }

    /// World-space velocity of the body material at `point`.
    pub fn point_velocity(&self, point: V3) -> V3 {
        add(
            self.linear_velocity,
            cross(self.angular_velocity, sub(point, self.center_of_mass)),
        )
    }

    /// Inverse effective mass along `direction` for a contact at `lever` from the centre of
    /// mass. Includes the rotational contribution `(r x d)^T I^-1 (r x d)`.
    pub fn inverse_effective_mass_at(&self, lever: V3, direction: V3) -> f32 {
        let angular_axis = cross(lever, direction);
        self.inverse_mass + dot(angular_axis, matrix_vec(self.inverse_inertia, angular_axis))
    }

    /// Inverse effective mass for a contact at a world-space point.
    pub fn inverse_effective_mass(&self, point: V3, direction: V3) -> f32 {
        self.inverse_effective_mass_at(sub(point, self.center_of_mass), direction)
    }
}

/// Computes the deepest point of overlap between a spherical particle and a collider.
pub fn contact_with(particle: &Particle, collider: &ParticleCollider) -> Option<SurfaceContact> {
    match *collider {
        ParticleCollider::Plane(plane) => plane_contact(particle, plane),
        ParticleCollider::Sphere { center, radius } => sphere_contact(particle, center, radius),
        ParticleCollider::Aabb {
            center,
            half_extents,
        } => aabb_contact(particle, center, half_extents),
        ParticleCollider::Obb(obb) => obb_contact(particle, obb),
    }
}

fn plane_contact(particle: &Particle, plane: PlaneCollider) -> Option<SurfaceContact> {
    let signed_distance = dot(plane.normal, particle.position) + plane.offset;
    let penetration = particle.radius - signed_distance;
    (penetration > 0.0).then(|| surface_contact(particle, plane.normal, penetration))
}

fn sphere_contact(particle: &Particle, center: V3, radius: f32) -> Option<SurfaceContact> {
    let delta = sub(particle.position, center);
    let combined_radius = radius + particle.radius;
    let distance_squared = length_squared(delta);
    if distance_squared >= combined_radius * combined_radius {
        return None;
    }

    let (normal, distance) = normalized(delta)
        .map(|normal| (normal, distance_squared.sqrt()))
        .unwrap_or(([0.0, 1.0, 0.0], 0.0));
    Some(surface_contact(
        particle,
        normal,
        combined_radius - distance,
    ))
}

fn aabb_contact(particle: &Particle, center: V3, half_extents: V3) -> Option<SurfaceContact> {
    let (normal, penetration) = local_box_contact(
        sub(particle.position, center),
        half_extents,
        particle.radius,
    )?;
    Some(surface_contact(particle, normal, penetration))
}

fn obb_contact(particle: &Particle, obb: ObbCollider) -> Option<SurfaceContact> {
    let local = obb.local_point(particle.position);
    let (local_normal, penetration) = local_box_contact(local, obb.half_extents, particle.radius)?;
    let normal = rotate_vector(obb.orientation, local_normal);
    Some(surface_contact(particle, normal, penetration))
}

fn local_box_contact(local: V3, half_extents: V3, radius: f32) -> Option<(V3, f32)> {
    let closest = [
        local[0].clamp(-half_extents[0], half_extents[0]),
        local[1].clamp(-half_extents[1], half_extents[1]),
        local[2].clamp(-half_extents[2], half_extents[2]),
    ];
    let outside = sub(local, closest);
    let distance_squared = length_squared(outside);

    if distance_squared > 1.0e-16 {
        let distance = distance_squared.sqrt();
        if distance >= radius {
            return None;
        }
        return Some((scale(outside, distance.recip()), radius - distance));
    }

    // The centre lies inside or exactly on the box. Pick the nearest face and push the
    // whole sphere out through it, so the overlap depth includes the particle radius.
    let mut best_axis = 0;
    let mut best_distance = f32::INFINITY;
    for axis in 0..3 {
        let distance = half_extents[axis] - local[axis].abs();
        if distance < best_distance {
            best_distance = distance;
            best_axis = axis;
        }
    }
    let mut normal = [0.0; 3];
    normal[best_axis] = if local[best_axis] < 0.0 { -1.0 } else { 1.0 };
    Some((normal, radius + best_distance.max(0.0)))
}

fn surface_contact(particle: &Particle, normal: V3, penetration: f32) -> SurfaceContact {
    SurfaceContact {
        normal,
        penetration,
        point: sub(
            particle.position,
            scale(normal, particle.radius - penetration),
        ),
    }
}

/// Returns the signed distance from a point to the nearest static collider surface.
///
/// Negative values are inside a solid. This helper is useful for debugging and tests; the
/// solver uses [`contact_with`] for the actual normal and overlap.
pub fn signed_distance(point: V3, collider: &ParticleCollider) -> f32 {
    match *collider {
        ParticleCollider::Plane(plane) => dot(plane.normal, point) + plane.offset,
        ParticleCollider::Sphere { center, radius } => {
            length_squared(sub(point, center)).sqrt() - radius
        }
        ParticleCollider::Aabb {
            center,
            half_extents,
        } => {
            let local = sub(point, center);
            let closest = [
                local[0].clamp(-half_extents[0], half_extents[0]),
                local[1].clamp(-half_extents[1], half_extents[1]),
                local[2].clamp(-half_extents[2], half_extents[2]),
            ];
            let delta = sub(local, closest);
            let outside = length_squared(delta).sqrt();
            if outside > 0.0 {
                outside
            } else {
                let distance = (0..3)
                    .map(|axis| half_extents[axis] - local[axis].abs())
                    .fold(f32::INFINITY, f32::min);
                -distance
            }
        }
        ParticleCollider::Obb(obb) => {
            let local = obb.local_point(point);
            let closest = [
                local[0].clamp(-obb.half_extents[0], obb.half_extents[0]),
                local[1].clamp(-obb.half_extents[1], obb.half_extents[1]),
                local[2].clamp(-obb.half_extents[2], obb.half_extents[2]),
            ];
            let delta = sub(local, closest);
            let outside = length_squared(delta).sqrt();
            if outside > 0.0 {
                outside
            } else {
                let distance = (0..3)
                    .map(|axis| obb.half_extents[axis] - local[axis].abs())
                    .fold(f32::INFINITY, f32::min);
                -distance
            }
        }
    }
}

/// A plane and the four static walls of an axis-aligned rectangular tray.
pub fn tray_colliders(min: V3, max: V3) -> Vec<ParticleCollider> {
    assert!(
        min.iter().zip(max).all(|(lo, hi)| *lo < hi),
        "tray bounds must have positive volume"
    );
    vec![
        ParticleCollider::plane([0.0, 1.0, 0.0], -min[1]),
        ParticleCollider::plane([1.0, 0.0, 0.0], -min[0]),
        ParticleCollider::plane([-1.0, 0.0, 0.0], max[0]),
        ParticleCollider::plane([0.0, 0.0, 1.0], -min[2]),
        ParticleCollider::plane([0.0, 0.0, -1.0], max[2]),
    ]
}

/// Builds an infinite floor at `height`.
pub fn ground(height: f32) -> ParticleCollider {
    ParticleCollider::plane([0.0, 1.0, 0.0], -height)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(position: V3) -> Particle {
        Particle::new(position, [0.0; 3], 0.1, 1.0)
    }

    fn assert_vec(actual: V3, expected: V3) {
        for axis in 0..3 {
            assert!(
                (actual[axis] - expected[axis]).abs() < 1.0e-5,
                "component {axis}: expected {expected:?}, got {actual:?}"
            );
        }
    }

    #[test]
    fn plane_contact_is_only_reported_when_the_sphere_overlaps_it() {
        let floor = ground(0.0);
        let contact = contact_with(&at([2.0, 0.08, -1.0]), &floor).expect("floor contact");
        assert_vec(contact.normal, [0.0, 1.0, 0.0]);
        assert!((contact.penetration - 0.02).abs() < 1.0e-6);
        assert!(contact_with(&at([2.0, 0.1, -1.0]), &floor).is_none());
        assert!(contact_with(&at([2.0, 1.0, -1.0]), &floor).is_none());
    }

    #[test]
    fn sphere_contact_handles_penetration_and_coincident_centres() {
        let obstacle = ParticleCollider::sphere([0.0; 3], 1.0);
        let contact = contact_with(&at([1.05, 0.0, 0.0]), &obstacle).expect("sphere contact");
        assert_vec(contact.normal, [1.0, 0.0, 0.0]);
        assert!((contact.penetration - 0.05).abs() < 1.0e-6);

        let centre = contact_with(&at([0.0; 3]), &obstacle).expect("centre contact");
        assert!((centre.penetration - 1.1).abs() < 1.0e-6);
        assert!((signed_distance([1.1, 0.0, 0.0], &obstacle) - 0.1).abs() < 1.0e-5);
    }

    #[test]
    fn aabb_contacts_cover_outside_faces_corners_and_deep_penetration() {
        let block = ParticleCollider::aabb([0.0; 3], [1.0, 1.0, 1.0]);
        let face = contact_with(&at([1.07, 0.2, 0.1]), &block).expect("face contact");
        assert_vec(face.normal, [1.0, 0.0, 0.0]);
        assert!((face.penetration - 0.03).abs() < 1.0e-6);

        let corner = contact_with(&at([1.07, 1.05, 0.0]), &block).expect("corner contact");
        assert!(corner.penetration > 0.0);
        assert!(corner.normal[0] > 0.0 && corner.normal[1] > 0.0);

        let inside = contact_with(&at([0.9, 0.0, 0.0]), &block).expect("inside contact");
        assert_vec(inside.normal, [1.0, 0.0, 0.0]);
        assert!((inside.penetration - 0.2).abs() < 1.0e-6);

        assert!(contact_with(&at([2.0, 2.0, 2.0]), &block).is_none());
    }

    #[test]
    fn tray_faces_point_inward_and_keep_a_sphere_inside() {
        let tray = tray_colliders([-1.0, 0.0, -2.0], [1.0, 2.0, 2.0]);
        assert_eq!(tray.len(), 5);
        let left = contact_with(&at([-0.95, 0.5, 0.0]), &tray[1]).expect("left wall");
        assert_vec(left.normal, [1.0, 0.0, 0.0]);
        let back = contact_with(&at([0.0, 0.5, 1.95]), &tray[4]).expect("back wall");
        assert_vec(back.normal, [0.0, 0.0, -1.0]);
    }

    #[test]
    fn oriented_box_contact_uses_the_rotated_local_frame() {
        let half_angle = std::f32::consts::FRAC_PI_4;
        let quarter_turn_about_z = [0.0, 0.0, half_angle.sin(), half_angle.cos()];
        let block = ParticleCollider::obb([0.0; 3], [1.0, 0.5, 0.5], quarter_turn_about_z);

        // Local +X becomes world +Y after a quarter turn around Z.
        let contact = contact_with(&at([0.0, 1.07, 0.0]), &block).expect("rotated face");
        assert_vec(contact.normal, [0.0, 1.0, 0.0]);
        assert!((contact.penetration - 0.03).abs() < 1.0e-5);
        assert_vec(contact.point, [0.0, 1.0, 0.0]);
        assert!(contact_with(&at([1.07, 0.0, 0.0]), &block).is_none());
        assert!((signed_distance([0.0, 1.07, 0.0], &block) - 0.07).abs() < 1.0e-5);
    }

    #[test]
    fn contact_body_velocity_and_effective_mass_include_rotation() {
        let collider = ParticleCollider::obb([0.0; 3], [0.5; 3], [0.0, 0.0, 0.0, 1.0]);
        let body = ParticleContactBody::dynamic(
            collider,
            [0.0; 3],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 2.0],
            0.5,
            [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        );

        assert_vec(body.point_velocity([0.5, 0.0, 0.0]), [1.0, 1.0, 0.0]);
        let lever = [0.5, 0.0, 0.0];
        let direction = [0.0, 1.0, 0.0];
        // 1/m + (r x d)^T I^-1 (r x d) = 0.5 + 0.5^2 * 4 = 1.5.
        assert!((body.inverse_effective_mass_at(lever, direction) - 1.5).abs() < 1.0e-6);

        let kinematic = ParticleContactBody::kinematic(collider, [2.0, 0.0, 0.0], [0.0; 3]);
        assert_vec(kinematic.point_velocity([0.25, 0.25, 0.0]), [2.0, 0.0, 0.0]);
        assert_eq!(kinematic.inverse_effective_mass_at(lever, direction), 0.0);
    }
}
