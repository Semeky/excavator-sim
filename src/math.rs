//! Minimal right-handed linear algebra shared by the renderer and the physics core.
//!
//! Matrices are stored column-major and clip-space depth is in `0..=1`, as wgpu expects.

use std::f32::consts::PI;
use std::ops::{Add, AddAssign, Div, Mul, Neg, Sub, SubAssign};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Vec3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl Vec3 {
    pub const ZERO: Self = Self::new(0.0, 0.0, 0.0);

    pub const fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }

    pub fn length_squared(self) -> f32 {
        self.dot(self)
    }

    pub fn length(self) -> f32 {
        self.length_squared().sqrt()
    }

    pub fn dot(self, other: Self) -> f32 {
        self.x * other.x + self.y * other.y + self.z * other.z
    }

    pub fn cross(self, other: Self) -> Self {
        Self::new(
            self.y * other.z - self.z * other.y,
            self.z * other.x - self.x * other.z,
            self.x * other.y - self.y * other.x,
        )
    }

    pub fn normalized(self) -> Self {
        let length_squared = self.dot(self);
        debug_assert!(
            length_squared > 0.0,
            "cannot normalize a zero-length vector"
        );
        let inverse_length = length_squared.sqrt().recip();
        Self::new(
            self.x * inverse_length,
            self.y * inverse_length,
            self.z * inverse_length,
        )
    }

    /// Normalizes a vector, returning zero instead of NaN for input that is too short.
    pub fn normalized_or_zero(self) -> Self {
        let length_squared = self.length_squared();
        if length_squared > 1.0e-12 {
            self * length_squared.sqrt().recip()
        } else {
            Self::ZERO
        }
    }

    pub fn component_mul(self, other: Self) -> Self {
        Self::new(self.x * other.x, self.y * other.y, self.z * other.z)
    }
}

impl Add for Vec3 {
    type Output = Self;

    fn add(self, rhs: Self) -> Self::Output {
        Self::new(self.x + rhs.x, self.y + rhs.y, self.z + rhs.z)
    }
}

impl AddAssign for Vec3 {
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}

impl Sub for Vec3 {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self::Output {
        Self::new(self.x - rhs.x, self.y - rhs.y, self.z - rhs.z)
    }
}

impl SubAssign for Vec3 {
    fn sub_assign(&mut self, rhs: Self) {
        *self = *self - rhs;
    }
}

impl Mul<f32> for Vec3 {
    type Output = Self;

    fn mul(self, rhs: f32) -> Self::Output {
        Self::new(self.x * rhs, self.y * rhs, self.z * rhs)
    }
}

impl Mul<Vec3> for f32 {
    type Output = Vec3;

    fn mul(self, rhs: Vec3) -> Self::Output {
        rhs * self
    }
}

impl Div<f32> for Vec3 {
    type Output = Self;

    fn div(self, rhs: f32) -> Self::Output {
        Self::new(self.x / rhs, self.y / rhs, self.z / rhs)
    }
}

impl Neg for Vec3 {
    type Output = Self;

    fn neg(self) -> Self::Output {
        Self::new(-self.x, -self.y, -self.z)
    }
}

/// Unit quaternion describing an orientation in a right-handed coordinate system.
///
/// Multiplying `a * b` applies `b` first and then `a`, matching `Mat4`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Quat {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub w: f32,
}

impl Quat {
    pub const IDENTITY: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 0.0,
        w: 1.0,
    };

    pub fn from_axis_angle(axis: Vec3, angle_radians: f32) -> Self {
        let half_angle = angle_radians * 0.5;
        let (sin, cos) = half_angle.sin_cos();
        Self {
            x: axis.x * sin,
            y: axis.y * sin,
            z: axis.z * sin,
            w: cos,
        }
    }

    pub fn normalized(self) -> Self {
        let length_squared = self.x * self.x + self.y * self.y + self.z * self.z + self.w * self.w;
        debug_assert!(
            length_squared > 0.0,
            "cannot normalize a zero-length quaternion"
        );
        let inverse_length = length_squared.sqrt().recip();
        Self {
            x: self.x * inverse_length,
            y: self.y * inverse_length,
            z: self.z * inverse_length,
            w: self.w * inverse_length,
        }
    }

    pub fn conjugate(self) -> Self {
        Self {
            x: -self.x,
            y: -self.y,
            z: -self.z,
            w: self.w,
        }
    }

    /// Rotates a vector by this unit quaternion using the optimized `v' = v + 2q x (q x v + w v)`.
    pub fn rotate_vec(self, vector: Vec3) -> Vec3 {
        let imaginary = Vec3::new(self.x, self.y, self.z);
        let twice_cross = imaginary.cross(vector) * 2.0;
        vector + twice_cross * self.w + imaginary.cross(twice_cross)
    }
}

impl Mul for Quat {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self::Output {
        let lhs_vector = Vec3::new(self.x, self.y, self.z);
        let rhs_vector = Vec3::new(rhs.x, rhs.y, rhs.z);
        let vector = rhs_vector * self.w + lhs_vector * rhs.w + lhs_vector.cross(rhs_vector);
        Self {
            x: vector.x,
            y: vector.y,
            z: vector.z,
            w: self.w * rhs.w - lhs_vector.dot(rhs_vector),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mat4 {
    columns: [[f32; 4]; 4],
}

impl Mat4 {
    pub fn to_cols_array(self) -> [[f32; 4]; 4] {
        self.columns
    }

    /// Builds `T * R * S` from a unit quaternion, a translation and per-axis scale.
    pub fn from_trs(rotation: Quat, translation: Vec3, scale: Vec3) -> Self {
        let x_axis = rotation.rotate_vec(Vec3::new(scale.x, 0.0, 0.0));
        let y_axis = rotation.rotate_vec(Vec3::new(0.0, scale.y, 0.0));
        let z_axis = rotation.rotate_vec(Vec3::new(0.0, 0.0, scale.z));
        Self {
            columns: [
                [x_axis.x, x_axis.y, x_axis.z, 0.0],
                [y_axis.x, y_axis.y, y_axis.z, 0.0],
                [z_axis.x, z_axis.y, z_axis.z, 0.0],
                [translation.x, translation.y, translation.z, 1.0],
            ],
        }
    }

    /// The inverse-transpose of the upper 3x3 of `R * S`, with the last column left at zero.
    /// For `R * diag(scale)` this is simply `R * diag(1 / scale)`.
    pub fn normal_matrix(rotation: Quat, scale: Vec3) -> Self {
        let x_axis = rotation.rotate_vec(Vec3::new(scale.x.recip(), 0.0, 0.0));
        let y_axis = rotation.rotate_vec(Vec3::new(0.0, scale.y.recip(), 0.0));
        let z_axis = rotation.rotate_vec(Vec3::new(0.0, 0.0, scale.z.recip()));
        Self {
            columns: [
                [x_axis.x, x_axis.y, x_axis.z, 0.0],
                [y_axis.x, y_axis.y, y_axis.z, 0.0],
                [z_axis.x, z_axis.y, z_axis.z, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        }
    }

    /// Right-handed perspective projection with wgpu's `0..=1` depth range.
    pub fn perspective_rh(
        vertical_fov_radians: f32,
        aspect_ratio: f32,
        z_near: f32,
        z_far: f32,
    ) -> Self {
        debug_assert!(vertical_fov_radians > 0.0 && vertical_fov_radians < PI);
        debug_assert!(aspect_ratio > 0.0);
        debug_assert!(z_near > 0.0 && z_far > z_near);

        let focal_length = (vertical_fov_radians * 0.5).tan().recip();
        let depth_scale = z_far / (z_near - z_far);
        let depth_translation = z_far * z_near / (z_near - z_far);

        Self {
            columns: [
                [focal_length / aspect_ratio, 0.0, 0.0, 0.0],
                [0.0, focal_length, 0.0, 0.0],
                [0.0, 0.0, depth_scale, -1.0],
                [0.0, 0.0, depth_translation, 0.0],
            ],
        }
    }

    /// Right-handed orthographic projection with wgpu's `0..=1` depth range.
    ///
    /// The camera looks down its local negative Z axis, so geometry between `z_near` and
    /// `z_far` in front of the eye maps to depth `0` and `1` respectively.
    pub fn orthographic_rh(
        left: f32,
        right: f32,
        bottom: f32,
        top: f32,
        z_near: f32,
        z_far: f32,
    ) -> Self {
        debug_assert!(left < right && bottom < top);
        debug_assert!(z_near > 0.0 && z_far > z_near);

        let inverse_width = (right - left).recip();
        let inverse_height = (top - bottom).recip();
        let inverse_depth = (z_near - z_far).recip();
        Self {
            columns: [
                [2.0 * inverse_width, 0.0, 0.0, 0.0],
                [0.0, 2.0 * inverse_height, 0.0, 0.0],
                [0.0, 0.0, inverse_depth, 0.0],
                [
                    -(right + left) * inverse_width,
                    -(top + bottom) * inverse_height,
                    z_near * inverse_depth,
                    1.0,
                ],
            ],
        }
    }

    /// Right-handed view matrix: the camera looks down its local negative Z axis.
    pub fn look_at_rh(eye: Vec3, target: Vec3, up: Vec3) -> Self {
        let forward = (target - eye).normalized();
        let right = forward.cross(up).normalized();
        let camera_up = right.cross(forward);

        Self {
            columns: [
                [right.x, camera_up.x, -forward.x, 0.0],
                [right.y, camera_up.y, -forward.y, 0.0],
                [right.z, camera_up.z, -forward.z, 0.0],
                [-right.dot(eye), -camera_up.dot(eye), forward.dot(eye), 1.0],
            ],
        }
    }
}

impl Mul for Mat4 {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self::Output {
        let mut columns = [[0.0; 4]; 4];
        for (index, column) in columns.iter_mut().enumerate() {
            *column = self * rhs.columns[index];
        }
        Self { columns }
    }
}

impl Mul<[f32; 4]> for Mat4 {
    type Output = [f32; 4];

    fn mul(self, rhs: [f32; 4]) -> Self::Output {
        [
            self.columns[0][0] * rhs[0]
                + self.columns[1][0] * rhs[1]
                + self.columns[2][0] * rhs[2]
                + self.columns[3][0] * rhs[3],
            self.columns[0][1] * rhs[0]
                + self.columns[1][1] * rhs[1]
                + self.columns[2][1] * rhs[2]
                + self.columns[3][1] * rhs[3],
            self.columns[0][2] * rhs[0]
                + self.columns[1][2] * rhs[1]
                + self.columns[2][2] * rhs[2]
                + self.columns[3][2] * rhs[3],
            self.columns[0][3] * rhs[0]
                + self.columns[1][3] * rhs[1]
                + self.columns[2][3] * rhs[2]
                + self.columns[3][3] * rhs[3],
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::{FRAC_PI_2, FRAC_PI_4, PI};

    fn assert_close(actual: f32, expected: f32) {
        assert!(
            (actual - expected).abs() < 1.0e-5,
            "expected {expected}, got {actual}"
        );
    }

    fn assert_array_close(actual: [f32; 4], expected: [f32; 4]) {
        for (actual, expected) in actual.into_iter().zip(expected) {
            assert_close(actual, expected);
        }
    }

    #[test]
    fn vector_products_follow_the_right_hand_rule() {
        let x = Vec3::new(1.0, 0.0, 0.0);
        let y = Vec3::new(0.0, 1.0, 0.0);

        assert_eq!(x.cross(y), Vec3::new(0.0, 0.0, 1.0));
        assert_eq!(x.dot(y), 0.0);
        assert_close(
            Vec3::new(3.0, 0.0, 4.0)
                .normalized()
                .dot(Vec3::new(3.0, 0.0, 4.0).normalized()),
            1.0,
        );
    }

    #[test]
    fn quaternion_rotations_match_matrix_rotations() {
        let quaternion = Quat::from_axis_angle(Vec3::new(0.0, 1.0, 0.0), FRAC_PI_2);
        let rotation = Mat4::from_trs(quaternion, Vec3::ZERO, Vec3::new(1.0, 1.0, 1.0));
        let point = Vec3::new(1.0, 0.0, 0.0);
        let by_matrix = rotation * [point.x, point.y, point.z, 1.0];

        assert_array_close(by_matrix, [0.0, 0.0, -1.0, 1.0]);
        let rotated = quaternion.rotate_vec(point);
        assert_close(rotated.x, 0.0);
        assert_close(rotated.y, 0.0);
        assert_close(rotated.z, -1.0);
    }

    #[test]
    fn quaternion_multiply_applies_the_right_rotation_first() {
        let yaw = Quat::from_axis_angle(Vec3::new(0.0, 1.0, 0.0), FRAC_PI_2);
        let roll = Quat::from_axis_angle(Vec3::new(1.0, 0.0, 0.0), FRAC_PI_2);
        let point = Vec3::new(1.0, 0.0, 0.0);
        let combined = yaw * roll;

        assert_close(combined.rotate_vec(point).y, 0.0);
        assert_close(combined.rotate_vec(point).z, -1.0);
        assert_close((yaw * yaw).rotate_vec(point).x, -1.0);
    }

    #[test]
    fn trs_and_normal_matrices_handle_scale_and_rotation() {
        let rotation = Quat::from_axis_angle(Vec3::new(0.0, 1.0, 0.0), FRAC_PI_4).normalized();
        let translation = Vec3::new(2.0, -1.0, 4.0);
        let scale = Vec3::new(2.0, 3.0, 4.0);
        let model = Mat4::from_trs(rotation, translation, scale);
        let world = model * [1.0, 1.0, -1.0, 1.0];
        let expected = rotation.rotate_vec(Vec3::new(2.0, 3.0, -4.0)) + translation;

        assert_close(world[0], expected.x);
        assert_close(world[1], expected.y);
        assert_close(world[2], expected.z);
        assert_close(world[3], 1.0);

        let normals = Mat4::normal_matrix(rotation, scale);
        let local_up = [0.0, 1.0, 0.0, 0.0];
        let transformed = normals * local_up;
        let expected_normal = rotation.rotate_vec(Vec3::new(0.0, 1.0 / 3.0, 0.0));
        assert_close(transformed[0], expected_normal.x);
        assert_close(transformed[1], expected_normal.y);
        assert_close(transformed[2], expected_normal.z);
        assert_close(transformed[3], 0.0);
    }

    #[test]
    fn matrix_multiply_applies_the_right_matrix_first() {
        let rotation = Mat4::from_trs(
            Quat::from_axis_angle(Vec3::new(0.0, 1.0, 0.0), FRAC_PI_2),
            Vec3::ZERO,
            Vec3::new(1.0, 1.0, 1.0),
        );
        let point = [1.0, 0.0, 0.0, 1.0];

        assert_array_close(rotation * point, [0.0, 0.0, -1.0, 1.0]);
        assert_array_close((rotation * rotation) * point, [-1.0, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn look_at_moves_the_eye_to_the_origin_and_target_to_negative_z() {
        let eye = Vec3::new(3.0, 4.0, 5.0);
        let target = Vec3::new(0.0, 0.0, 0.0);
        let view = Mat4::look_at_rh(eye, target, Vec3::new(0.0, 1.0, 0.0));

        assert_array_close(view * [eye.x, eye.y, eye.z, 1.0], [0.0, 0.0, 0.0, 1.0]);
        assert_array_close(
            view * [target.x, target.y, target.z, 1.0],
            [0.0, 0.0, -50.0_f32.sqrt(), 1.0],
        );
    }

    #[test]
    fn perspective_maps_near_and_far_to_zero_and_one() {
        let projection = Mat4::perspective_rh(PI / 3.0, 16.0 / 9.0, 0.1, 100.0);

        for (view_z, expected_depth) in [(-0.1, 0.0), (-100.0, 1.0)] {
            let clip = projection * [0.0, 0.0, view_z, 1.0];
            assert_close(clip[2] / clip[3], expected_depth);
        }
    }

    #[test]
    fn orthographic_projection_maps_the_shadow_box_to_the_unit_cube() {
        let projection = Mat4::orthographic_rh(-4.0, 6.0, -2.0, 3.0, 1.0, 21.0);

        let near_left = projection * [-4.0, 3.0, -1.0, 1.0];
        let far_right = projection * [6.0, -2.0, -21.0, 1.0];
        assert_array_close(near_left, [-1.0, 1.0, 0.0, 1.0]);
        assert_array_close(far_right, [1.0, -1.0, 1.0, 1.0]);
    }

    #[test]
    fn view_projection_centers_the_target() {
        let eye = Vec3::new(2.6, 1.9, 3.8);
        let projection = Mat4::perspective_rh(40.0_f32.to_radians(), 16.0 / 9.0, 0.1, 100.0);
        let view = Mat4::look_at_rh(eye, Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0));
        let clip = (projection * view) * [0.0, 0.0, 0.0, 1.0];
        let ndc = [clip[0] / clip[3], clip[1] / clip[3], clip[2] / clip[3]];

        assert_close(ndc[0], 0.0);
        assert_close(ndc[1], 0.0);
        assert!(ndc[2] > 0.0 && ndc[2] < 1.0);
    }
}
