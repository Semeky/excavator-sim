//! The demo scene: a grounded three-cube stack with a little initial tumble.

use crate::math::{Quat, Vec3};
use crate::physics::{RigidBody, World};

pub const CUBE_HALF_EXTENT: f32 = 0.55;
pub const CUBE_MASS: f32 = 3.0;
pub const GROUND_HALF_EXTENTS: Vec3 = Vec3::new(12.0, 0.22, 12.0);
pub const GROUND_ALBEDO_SRGB: [u8; 3] = [0x39, 0x43, 0x4F];
/// Light gray for the bottom cube, warm amber for the middle and steel blue for the top.
pub const CUBE_ALBEDO_SRGB: [[u8; 3]; 3] =
    [[0xC0, 0xC0, 0xC0], [0xD2, 0x9A, 0x5B], [0x74, 0xA6, 0xC9]];

/// A single box primitive handed to the renderer; all units are world-space.
#[derive(Clone, Copy, Debug)]
pub struct RenderBox {
    pub center: Vec3,
    pub orientation: Quat,
    pub half_extents: Vec3,
    pub albedo_srgb: [u8; 3],
}

#[derive(Clone, Copy, Debug)]
struct Visual {
    body: usize,
    center_offset: Vec3,
    half_extents: Vec3,
    albedo_srgb: [u8; 3],
}

/// Owns the physics world and maps its bodies onto renderable boxes.
pub struct Scene {
    pub world: World,
    visuals: Vec<Visual>,
}

impl Scene {
    /// Builds the demo: a ground plane and three cubes dropped from a loose column.
    pub fn demo() -> Self {
        let mut world = World::default();
        let ground_body =
            world.add_body(RigidBody::fixed_plane(Vec3::ZERO, Vec3::new(0.0, 1.0, 0.0)));

        let mut scene = Self {
            world,
            visuals: vec![Visual {
                body: ground_body,
                // The plane's surface is y = 0; the visible slab hangs just below it.
                center_offset: Vec3::new(0.0, -GROUND_HALF_EXTENTS.y, 0.0),
                half_extents: GROUND_HALF_EXTENTS,
                albedo_srgb: GROUND_ALBEDO_SRGB,
            }],
        };

        let initial_cubes = [
            (
                Vec3::new(0.0, 1.75, 0.0),
                Quat::from_axis_angle(Vec3::new(0.0, 1.0, 0.0), 0.16),
                Vec3::new(0.0, 0.8, 0.0),
            ),
            (
                Vec3::new(0.0, 3.55, 0.0),
                Quat::from_axis_angle(Vec3::new(0.0, 1.0, 0.0), -0.12)
                    * Quat::from_axis_angle(Vec3::new(1.0, 0.0, 0.0), 0.06),
                Vec3::new(0.2, -0.6, 0.1),
            ),
            (
                Vec3::new(0.0, 5.35, 0.0),
                Quat::from_axis_angle(Vec3::new(0.0, 1.0, 0.0), 0.2)
                    * Quat::from_axis_angle(Vec3::new(0.0, 0.0, 1.0), -0.07),
                Vec3::new(-0.15, 0.5, 0.2),
            ),
        ];

        for (index, (center, orientation, angular_velocity)) in
            initial_cubes.into_iter().enumerate()
        {
            let mut body = RigidBody::dynamic_box(
                center,
                orientation,
                Vec3::new(CUBE_HALF_EXTENT, CUBE_HALF_EXTENT, CUBE_HALF_EXTENT),
                CUBE_MASS,
            );
            body.angular_velocity = angular_velocity;
            let body_index = scene.world.add_body(body);
            scene.visuals.push(Visual {
                body: body_index,
                center_offset: Vec3::ZERO,
                half_extents: Vec3::new(CUBE_HALF_EXTENT, CUBE_HALF_EXTENT, CUBE_HALF_EXTENT),
                albedo_srgb: CUBE_ALBEDO_SRGB[index],
            });
        }

        scene
    }

    pub fn render_boxes(&self) -> impl Iterator<Item = RenderBox> + '_ {
        self.visuals.iter().map(|visual| {
            let body = self.world.body(visual.body);
            RenderBox {
                center: body.position + visual.center_offset,
                orientation: body.orientation,
                half_extents: visual.half_extents,
                albedo_srgb: visual.albedo_srgb,
            }
        })
    }
}

impl Default for Scene {
    fn default() -> Self {
        Self::demo()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::physics::DEFAULT_FIXED_DT;

    #[test]
    fn demo_exposes_a_ground_slab_and_three_cubes() {
        let scene = Scene::demo();
        let boxes: Vec<RenderBox> = scene.render_boxes().collect();

        assert_eq!(boxes.len(), 4);
        assert_eq!(boxes.len(), scene.world.bodies().len());
        assert_eq!(scene.world.bodies().len() - 1, 3);
        for cube in &boxes[1..] {
            assert!((cube.half_extents.x - CUBE_HALF_EXTENT).abs() < 1.0e-6);
        }
        assert!(
            (boxes[0].center.y + boxes[0].half_extents.y).abs() < 1.0e-6,
            "the visible ground top must coincide with the collision plane"
        );
    }

    #[test]
    fn demo_cubes_tumble_down_and_finish_in_a_sleeping_stack() {
        let mut scene = Scene::demo();
        let steps = (12.0 / DEFAULT_FIXED_DT).round() as u32;
        for _ in 0..steps {
            scene.world.step(DEFAULT_FIXED_DT);
        }

        let bottom = scene.world.body(1);
        assert!((bottom.position.y - CUBE_HALF_EXTENT).abs() < 0.03);
        assert!(bottom.position.x.abs() < 0.1 && bottom.position.z.abs() < 0.1);

        for (body_index, expected_y) in [(1, 0.55), (2, 1.65), (3, 2.75)] {
            let body = scene.world.body(body_index);
            assert!(
                (body.position.y - expected_y).abs() < 0.02,
                "cube {body_index}: y = {}",
                body.position.y
            );
            assert!(body.linear_velocity.length() < 0.01);
            assert!(body.angular_velocity.length() < 0.01);
            assert!(!body.awake, "cube {body_index} did not fall asleep");
            let up = body.orientation.rotate_vec(Vec3::new(0.0, 1.0, 0.0));
            assert!(
                up.y > 0.98,
                "cube {body_index} did not settle flat: up={up:?}"
            );
        }

        for (lower_index, upper_index) in [(1, 2), (2, 3)] {
            let lower = scene.world.body(lower_index);
            let upper = scene.world.body(upper_index);
            let vertical_gap = upper.position.y - lower.position.y;
            let horizontal_offset = Vec3::new(
                upper.position.x - lower.position.x,
                0.0,
                upper.position.z - lower.position.z,
            );
            assert!(
                (vertical_gap - 2.0 * CUBE_HALF_EXTENT).abs() < 0.025,
                "gap between cubes {lower_index} and {upper_index}: {vertical_gap}"
            );
            assert!(
                horizontal_offset.length() < 0.35,
                "cube {upper_index} slid off cube {lower_index}"
            );
        }

        let positions: Vec<Vec3> = scene
            .world
            .bodies()
            .iter()
            .map(|body| body.position)
            .collect();
        for _ in 0..120 {
            scene.world.step(DEFAULT_FIXED_DT);
        }
        for (body, rested_position) in scene.world.bodies().iter().zip(positions) {
            assert!((body.position - rested_position).length() < 1.0e-7);
        }
    }
}
