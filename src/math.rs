//! Minimal right-handed linear algebra used by the renderer.
//!
//! Matrices are stored column-major and clip-space depth is in `0..=1`, as wgpu expects.

use std::f32::consts::PI;
use std::ops::{Mul, Sub};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Vec3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl Vec3 {
    pub const fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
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
}

impl Sub for Vec3 {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self::Output {
        Self::new(self.x - rhs.x, self.y - rhs.y, self.z - rhs.z)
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

    pub fn rotation_x(angle_radians: f32) -> Self {
        let (sin, cos) = angle_radians.sin_cos();
        Self {
            columns: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, cos, sin, 0.0],
                [0.0, -sin, cos, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        }
    }

    pub fn rotation_y(angle_radians: f32) -> Self {
        let (sin, cos) = angle_radians.sin_cos();
        Self {
            columns: [
                [cos, 0.0, -sin, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [sin, 0.0, cos, 0.0],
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
    use std::f32::consts::{FRAC_PI_2, PI};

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
    fn matrix_multiply_applies_the_right_matrix_first() {
        let rotation = Mat4::rotation_y(FRAC_PI_2);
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
