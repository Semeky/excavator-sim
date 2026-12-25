//! Narrow-phase collision detection for oriented boxes and infinite planes.
//!
//! Box/box overlap uses the separating axis theorem. Face contacts are produced by
//! clipping the incident face against the reference face, giving up to four contact
//! points for a flat, stable manifold. Edge/edge contacts use one support point.

use super::RigidBody;
use crate::math::{Quat, Vec3};

pub const MAX_CONTACT_POINTS: usize = 4;
/// Small overlap margin that keeps resting contacts alive across discrete steps.
pub const CONTACT_TOLERANCE: f32 = 0.003;

const CLIP_EPSILON: f32 = 1.0e-6;
const AXIS_TIE_EPSILON: f32 = 1.0e-6;
/// Slightly prefer face axes over cross-product axes when SAT overlaps are nearly equal.
const EDGE_AXIS_BIAS: f32 = 1.05;

#[derive(Clone, Copy, Debug)]
pub struct ContactPoint {
    pub position: Vec3,
    pub penetration: f32,
}

/// A contact patch with a normal pointing from body A toward body B.
#[derive(Clone, Copy, Debug)]
pub struct ContactManifold {
    pub body_a: usize,
    pub body_b: usize,
    pub normal: Vec3,
    points: [ContactPoint; MAX_CONTACT_POINTS],
    point_count: usize,
}

impl ContactManifold {
    pub fn points(&self) -> &[ContactPoint] {
        &self.points[..self.point_count]
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct ContactGeometry {
    pub normal: Vec3,
    points: [ContactPoint; MAX_CONTACT_POINTS],
    point_count: usize,
}

impl ContactGeometry {
    fn new(normal: Vec3) -> Self {
        Self {
            normal,
            points: [ContactPoint {
                position: Vec3::ZERO,
                penetration: 0.0,
            }; MAX_CONTACT_POINTS],
            point_count: 0,
        }
    }
}

/// Dispatches narrow-phase detection for a pair of bodies.
///
/// Returns `None` for separated shapes, plane/plane pairs and pairs of two static bodies.
pub fn collide(
    body_a_index: usize,
    body_a: &RigidBody,
    body_b_index: usize,
    body_b: &RigidBody,
) -> Option<ContactManifold> {
    if !body_a.is_dynamic() && !body_b.is_dynamic() {
        return None;
    }

    let geometry = match (body_a.collider, body_b.collider) {
        (
            super::Collider::Box {
                half_extents: half_a,
            },
            super::Collider::Box {
                half_extents: half_b,
            },
        ) => {
            let reach = body_a.collider.bounding_radius()
                + body_b.collider.bounding_radius()
                + CONTACT_TOLERANCE;
            if (body_b.position - body_a.position).length_squared() > reach * reach {
                return None;
            }
            detect_box_box(
                body_a.position,
                body_a.orientation,
                half_a,
                body_b.position,
                body_b.orientation,
                half_b,
            )?
        }
        (super::Collider::Box { half_extents }, super::Collider::Plane { normal }) => {
            let plane_normal = body_b.orientation.rotate_vec(normal);
            let mut geometry = detect_box_plane(
                body_a.position,
                body_a.orientation,
                half_extents,
                body_b.position,
                plane_normal,
            )?;
            // The geometry function returns plane -> box; this pair needs box -> plane.
            geometry.normal = -geometry.normal;
            geometry
        }
        (super::Collider::Plane { normal }, super::Collider::Box { half_extents }) => {
            let plane_normal = body_a.orientation.rotate_vec(normal);
            detect_box_plane(
                body_b.position,
                body_b.orientation,
                half_extents,
                body_a.position,
                plane_normal,
            )?
        }
        (super::Collider::Plane { .. }, super::Collider::Plane { .. }) => return None,
    };

    if geometry.point_count == 0 {
        return None;
    }
    Some(ContactManifold {
        body_a: body_a_index,
        body_b: body_b_index,
        normal: geometry.normal,
        points: geometry.points,
        point_count: geometry.point_count,
    })
}

#[derive(Clone, Copy)]
enum SeparatingAxis {
    FaceA(usize),
    FaceB(usize),
    Edge,
}

#[derive(Clone, Copy)]
struct BestAxis {
    normal: Vec3,
    overlap: f32,
    score: f32,
    kind: SeparatingAxis,
}

/// SAT followed by reference/incident-face clipping for oriented boxes.
pub(super) fn detect_box_box(
    a_center: Vec3,
    a_rotation: Quat,
    a_half: Vec3,
    b_center: Vec3,
    b_rotation: Quat,
    b_half: Vec3,
) -> Option<ContactGeometry> {
    let a_axes = box_axes(a_rotation);
    let b_axes = box_axes(b_rotation);
    let center_delta = b_center - a_center;
    let mut best: Option<BestAxis> = None;

    for (axis_index, axis) in a_axes.into_iter().enumerate() {
        let overlap = projected_radius(&a_axes, a_half, axis)
            + projected_radius(&b_axes, b_half, axis)
            - center_delta.dot(axis).abs();
        if overlap < -CONTACT_TOLERANCE {
            return None;
        }
        consider_axis(
            &mut best,
            orient_toward_b(axis, center_delta),
            overlap.max(0.0),
            SeparatingAxis::FaceA(axis_index),
        );
    }

    for (axis_index, axis) in b_axes.into_iter().enumerate() {
        let overlap = projected_radius(&a_axes, a_half, axis)
            + projected_radius(&b_axes, b_half, axis)
            - center_delta.dot(axis).abs();
        if overlap < -CONTACT_TOLERANCE {
            return None;
        }
        consider_axis(
            &mut best,
            orient_toward_b(axis, center_delta),
            overlap.max(0.0),
            SeparatingAxis::FaceB(axis_index),
        );
    }

    for a_axis in a_axes {
        for b_axis in b_axes {
            let cross = a_axis.cross(b_axis);
            let cross_length_squared = cross.length_squared();
            if cross_length_squared < 1.0e-8 {
                continue;
            }
            let axis = cross * cross_length_squared.sqrt().recip();
            let overlap = projected_radius(&a_axes, a_half, axis)
                + projected_radius(&b_axes, b_half, axis)
                - center_delta.dot(axis).abs();
            if overlap < -CONTACT_TOLERANCE {
                return None;
            }
            consider_axis(
                &mut best,
                orient_toward_b(axis, center_delta),
                overlap.max(0.0),
                SeparatingAxis::Edge,
            );
        }
    }

    let best = best?;
    match best.kind {
        SeparatingAxis::FaceA(axis_index) => {
            let reference_sign = sign_toward(best.normal.dot(a_axes[axis_index]));
            let geometry = clip_face_contacts(
                a_center,
                &a_axes,
                a_half,
                axis_index,
                reference_sign,
                b_center,
                &b_axes,
                b_half,
                best.normal,
                best.overlap,
            );
            Some(geometry)
        }
        SeparatingAxis::FaceB(axis_index) => {
            // The reference normal points out of B toward A, opposite the A -> B manifold normal.
            let reference_normal = -best.normal;
            let reference_sign = sign_toward(reference_normal.dot(b_axes[axis_index]));
            let geometry = clip_face_contacts(
                b_center,
                &b_axes,
                b_half,
                axis_index,
                reference_sign,
                a_center,
                &a_axes,
                a_half,
                best.normal,
                best.overlap,
            );
            Some(geometry)
        }
        SeparatingAxis::Edge => {
            // Each support point lies on the parallel edge furthest along the SAT axis.
            let point_a = support_point(a_center, &a_axes, a_half, best.normal);
            let point_b = support_point(b_center, &b_axes, b_half, -best.normal);
            let mut geometry = ContactGeometry::new(best.normal);
            add_contact_point(&mut geometry, (point_a + point_b) * 0.5, best.overlap);
            Some(geometry)
        }
    }
}

/// Clip an incident face against the side planes and face plane of a reference face.
#[allow(clippy::too_many_arguments)]
fn clip_face_contacts(
    reference_center: Vec3,
    reference_axes: &[Vec3; 3],
    reference_half: Vec3,
    reference_axis_index: usize,
    reference_sign: f32,
    incident_center: Vec3,
    incident_axes: &[Vec3; 3],
    incident_half: Vec3,
    normal_a_to_b: Vec3,
    sat_overlap: f32,
) -> ContactGeometry {
    let reference_normal = reference_axes[reference_axis_index] * reference_sign;
    let reference_face_center =
        reference_center + reference_normal * half_component(reference_half, reference_axis_index);

    // Pick the incident face whose normal is most anti-parallel to the reference normal.
    let incident_axis_index = (0..3)
        .max_by(|&left, &right| {
            incident_axes[left]
                .dot(reference_normal)
                .abs()
                .total_cmp(&incident_axes[right].dot(reference_normal).abs())
        })
        .unwrap_or(0);
    let incident_dot = incident_axes[incident_axis_index].dot(reference_normal);
    let incident_normal =
        incident_axes[incident_axis_index] * if incident_dot > 0.0 { -1.0 } else { 1.0 };
    let incident_face_center =
        incident_center + incident_normal * half_component(incident_half, incident_axis_index);

    let incident_sides = other_two_axes(incident_axis_index);
    let incident_u = incident_axes[incident_sides[0]];
    let incident_v = incident_axes[incident_sides[1]];
    let half_u = half_component(incident_half, incident_sides[0]);
    let half_v = half_component(incident_half, incident_sides[1]);
    let mut polygon = [Vec3::ZERO; 8];
    polygon[0] = incident_face_center + incident_u * half_u + incident_v * half_v;
    polygon[1] = incident_face_center - incident_u * half_u + incident_v * half_v;
    polygon[2] = incident_face_center - incident_u * half_u - incident_v * half_v;
    polygon[3] = incident_face_center + incident_u * half_u - incident_v * half_v;
    let mut polygon_count = 4;

    let reference_sides = other_two_axes(reference_axis_index);
    'sides: for &side_index in &reference_sides {
        let side_axis = reference_axes[side_index];
        let side_half = half_component(reference_half, side_index);
        for sign in [1.0, -1.0] {
            let clip_normal = side_axis * sign;
            let clip_offset = clip_normal.dot(reference_face_center) + side_half;
            let (clipped, clipped_count) =
                clip_polygon(&polygon[..polygon_count], clip_normal, clip_offset);
            polygon = clipped;
            polygon_count = clipped_count;
            if polygon_count == 0 {
                break 'sides;
            }
        }
    }

    let mut geometry = ContactGeometry::new(normal_a_to_b);
    for &point in &polygon[..polygon_count] {
        // Keep points behind the reference face (or barely above it within tolerance).
        let separation = reference_normal.dot(point - reference_face_center);
        if separation <= CONTACT_TOLERANCE {
            add_contact_point(&mut geometry, point, (-separation).max(0.0));
        }
    }

    if geometry.point_count == 0 {
        // Numerical fallback: retain the overlap on a single point on the reference face.
        add_contact_point(&mut geometry, reference_face_center, sat_overlap);
    }
    geometry
}

fn clip_polygon(input: &[Vec3], plane_normal: Vec3, plane_offset: f32) -> ([Vec3; 8], usize) {
    let mut output = [Vec3::ZERO; 8];
    let mut output_count = 0;
    let Some(&last) = input.last() else {
        return (output, 0);
    };

    let mut previous = last;
    let mut previous_distance = previous.dot(plane_normal) - plane_offset;
    let mut previous_inside = previous_distance <= CLIP_EPSILON;

    for &current in input {
        let current_distance = current.dot(plane_normal) - plane_offset;
        let current_inside = current_distance <= CLIP_EPSILON;

        if current_inside != previous_inside {
            let denominator = previous_distance - current_distance;
            if denominator.abs() > 1.0e-9 {
                let fraction = (previous_distance / denominator).clamp(0.0, 1.0);
                let intersection = previous + (current - previous) * fraction;
                if output_count < output.len() {
                    output[output_count] = intersection;
                    output_count += 1;
                }
            }
        }
        if current_inside && output_count < output.len() {
            output[output_count] = current;
            output_count += 1;
        }

        previous = current;
        previous_distance = current_distance;
        previous_inside = current_inside;
    }

    (output, output_count)
}

/// Contact patch between an oriented box and an infinite plane. The normal is plane -> box.
pub(super) fn detect_box_plane(
    box_center: Vec3,
    box_rotation: Quat,
    half_extents: Vec3,
    plane_origin: Vec3,
    plane_normal: Vec3,
) -> Option<ContactGeometry> {
    let plane_normal = plane_normal.normalized_or_zero();
    if plane_normal.length_squared() < 0.5 {
        return None;
    }
    let axes = box_axes(box_rotation);
    let radius = projected_radius(&axes, half_extents, plane_normal);
    let center_distance = plane_normal.dot(box_center - plane_origin);
    let deepest_penetration = radius - center_distance;
    if deepest_penetration < -CONTACT_TOLERANCE {
        return None;
    }

    let mut geometry = ContactGeometry::new(plane_normal);
    for sign_x in [-1.0, 1.0] {
        for sign_y in [-1.0, 1.0] {
            for sign_z in [-1.0, 1.0] {
                let corner = box_center
                    + axes[0] * (half_extents.x * sign_x)
                    + axes[1] * (half_extents.y * sign_y)
                    + axes[2] * (half_extents.z * sign_z);
                let separation = plane_normal.dot(corner - plane_origin);
                if separation <= CONTACT_TOLERANCE {
                    add_contact_point(&mut geometry, corner, (-separation).max(0.0));
                }
            }
        }
    }

    if geometry.point_count == 0 {
        let deepest_corner = support_point(box_center, &axes, half_extents, -plane_normal);
        add_contact_point(&mut geometry, deepest_corner, deepest_penetration.max(0.0));
    }
    Some(geometry)
}

fn consider_axis(best: &mut Option<BestAxis>, normal: Vec3, overlap: f32, kind: SeparatingAxis) {
    let score = if matches!(kind, SeparatingAxis::Edge) {
        overlap * EDGE_AXIS_BIAS
    } else {
        overlap
    };
    let is_better = best.is_none_or(|current| score < current.score - AXIS_TIE_EPSILON);
    if is_better {
        *best = Some(BestAxis {
            normal,
            overlap,
            score,
            kind,
        });
    }
}

fn add_contact_point(geometry: &mut ContactGeometry, position: Vec3, penetration: f32) {
    let duplicate = geometry.points[..geometry.point_count]
        .iter()
        .any(|point| (point.position - position).length_squared() < 1.0e-8);
    if duplicate || geometry.point_count >= MAX_CONTACT_POINTS {
        return;
    }
    geometry.points[geometry.point_count] = ContactPoint {
        position,
        penetration: penetration.max(0.0),
    };
    geometry.point_count += 1;
}

fn box_axes(rotation: Quat) -> [Vec3; 3] {
    [
        rotation.rotate_vec(Vec3::new(1.0, 0.0, 0.0)),
        rotation.rotate_vec(Vec3::new(0.0, 1.0, 0.0)),
        rotation.rotate_vec(Vec3::new(0.0, 0.0, 1.0)),
    ]
}

fn projected_radius(axes: &[Vec3; 3], half_extents: Vec3, axis: Vec3) -> f32 {
    axes[0].dot(axis).abs() * half_extents.x
        + axes[1].dot(axis).abs() * half_extents.y
        + axes[2].dot(axis).abs() * half_extents.z
}

fn support_point(center: Vec3, axes: &[Vec3; 3], half_extents: Vec3, direction: Vec3) -> Vec3 {
    let mut point = center;
    for (axis, half_extent) in axes
        .iter()
        .zip([half_extents.x, half_extents.y, half_extents.z])
    {
        point += *axis * (half_extent * sign_toward(axis.dot(direction)));
    }
    point
}

fn orient_toward_b(axis: Vec3, center_delta: Vec3) -> Vec3 {
    axis * sign_toward(axis.dot(center_delta))
}

fn sign_toward(value: f32) -> f32 {
    if value < 0.0 {
        -1.0
    } else {
        1.0
    }
}

fn half_component(half_extents: Vec3, axis: usize) -> f32 {
    match axis {
        0 => half_extents.x,
        1 => half_extents.y,
        _ => half_extents.z,
    }
}

fn other_two_axes(axis: usize) -> [usize; 2] {
    match axis {
        0 => [1, 2],
        1 => [0, 2],
        _ => [0, 1],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dynamic_box(position: Vec3, half_extent: f32) -> RigidBody {
        RigidBody::dynamic_box(
            position,
            Quat::IDENTITY,
            Vec3::new(half_extent, half_extent, half_extent),
            1.0,
        )
    }

    #[test]
    fn stacked_axis_aligned_boxes_generate_a_four_point_face_manifold() {
        let lower = dynamic_box(Vec3::ZERO, 0.5);
        let upper = dynamic_box(Vec3::new(0.0, 0.99, 0.0), 0.5);
        let manifold = collide(0, &lower, 1, &upper).expect("boxes overlap by 0.01");

        assert_eq!(manifold.points().len(), 4);
        assert!(manifold.normal.y > 0.999);
        for point in manifold.points() {
            assert!((point.position.y - 0.49).abs() < 1.0e-4);
            assert!((point.penetration - 0.01).abs() < 1.0e-4);
        }
    }

    #[test]
    fn separated_boxes_have_no_contact() {
        let lower = dynamic_box(Vec3::ZERO, 0.5);
        let upper = dynamic_box(Vec3::new(0.0, 1.1, 0.0), 0.5);

        assert!(collide(0, &lower, 1, &upper).is_none());
    }

    #[test]
    fn box_box_normal_is_oriented_from_a_to_b() {
        let left = dynamic_box(Vec3::ZERO, 0.5);
        let right = dynamic_box(Vec3::new(0.98, 0.0, 0.0), 0.5);
        let normal = collide(0, &left, 1, &right).expect("boxes overlap").normal;

        assert!(normal.x > 0.999);
        let reversed_normal = collide(1, &right, 0, &left).expect("boxes overlap").normal;
        assert!(reversed_normal.x < -0.999);
    }

    #[test]
    fn rotated_box_contacts_are_detected_with_unit_normals() {
        let lower = dynamic_box(Vec3::ZERO, 0.5);
        let rotated = Quat::from_axis_angle(Vec3::new(0.0, 1.0, 0.0), 0.35);
        let upper = RigidBody::dynamic_box(
            Vec3::new(0.0, 0.95, 0.0),
            rotated,
            Vec3::new(0.5, 0.5, 0.5),
            1.0,
        );
        let manifold = collide(0, &lower, 1, &upper).expect("rotated boxes still overlap");

        assert!(!manifold.points().is_empty() && manifold.points().len() <= 4);
        assert!((manifold.normal.length() - 1.0).abs() < 1.0e-5);
        assert!(manifold.normal.y > 0.9);
    }

    #[test]
    fn plane_contact_uses_all_supported_corners_and_returns_plane_to_box_normal() {
        let plane = RigidBody::fixed_plane(Vec3::ZERO, Vec3::new(0.0, 1.0, 0.0));
        let box_body = dynamic_box(Vec3::new(0.0, 0.49, 0.0), 0.5);
        let manifold = collide(0, &plane, 1, &box_body).expect("box penetrates the plane by 0.01");

        assert_eq!(manifold.points().len(), 4);
        assert!(manifold.normal.y > 0.999);
        for point in manifold.points() {
            assert!((point.position.y + 0.01).abs() < 1.0e-4);
            assert!((point.penetration - 0.01).abs() < 1.0e-4);
        }
    }

    #[test]
    fn reversed_box_plane_pair_flips_the_normal() {
        let plane = RigidBody::fixed_plane(Vec3::ZERO, Vec3::new(0.0, 1.0, 0.0));
        let box_body = dynamic_box(Vec3::new(0.0, 0.49, 0.0), 0.5);
        let manifold = collide(1, &box_body, 0, &plane).expect("box touches the plane");

        assert!(manifold.normal.y < -0.999);
        assert_eq!(manifold.points().len(), 4);
    }

    #[test]
    fn tilted_box_rests_on_its_lowest_corner() {
        let plane = RigidBody::fixed_plane(Vec3::ZERO, Vec3::new(0.0, 1.0, 0.0));
        let tilted = RigidBody::dynamic_box(
            Vec3::new(0.0, 0.5, 0.0),
            Quat::from_axis_angle(Vec3::new(0.0, 0.0, 1.0), std::f32::consts::FRAC_PI_4),
            Vec3::new(0.5, 0.5, 0.5),
            1.0,
        );
        let manifold = collide(0, &plane, 1, &tilted).expect("corner penetrates the plane");

        // An edge is parallel to the ground at the lowest point, so both ends touch it.
        assert_eq!(manifold.points().len(), 2);
        assert!(manifold.normal.y > 0.999);
        assert!((manifold.points()[0].penetration - (0.5_f32.sqrt() - 0.5)).abs() < 1.0e-4);
    }
}
