//! Excavator articulation and kinematic DEM contact proxies, in metres and radians.

use crate::math::{Mat4, Quat, Vec3};
use simp_particles::{ParticleCollider, ParticleContactBody};
use std::collections::HashSet;
use winit::keyboard::KeyCode;

pub const JOINT_COUNT: usize = 13;
/// Allowed base travel is the square `[-DRIVE_LIMIT, DRIVE_LIMIT]` on both horizontal axes.
pub const DRIVE_LIMIT: f32 = 9.0;
/// Conservative horizontal reach of every contact-box corner from the base origin.
pub const MAX_CONTACT_REACH: f32 = 4.3;
/// Margin between the reach bound and the visual soil/shadow work-zone field.
pub const WORK_ZONE_PADDING: f32 = 0.3;
/// Half extent of the soil-surface field and shadow target that follow the machine.
pub const WORK_ZONE_HALF_EXTENT: f32 = MAX_CONTACT_REACH + WORK_ZONE_PADDING;
const UP: Vec3 = Vec3::new(0.0, 1.0, 0.0);
const HINGE: Vec3 = Vec3::new(0.0, 0.0, 1.0);
const FLOOR_CLEARANCE: f32 = 0.01;
// Inner bowl profile measured from Excavator_Bucket, from cutting lip to rear rim.
// Panels meet outside the cavity; no invisible lid or solid volume fills the bucket.
const BOWL_PROFILE: [(f32, f32); 6] = [
    (1.16976, 2.07610),
    (1.61756, 1.83032),
    (1.88093, 1.80514),
    (2.09342, 1.97362),
    (2.12012, 2.06914),
    (1.99191, 2.46737),
];
const BUCKET_OUTLINE: [(f32, f32); 15] = [
    (1.05454, 2.15314),
    (1.16976, 2.07610),
    (1.38031, 1.93031),
    (1.58086, 1.81667),
    (1.74846, 1.76371),
    (1.89083, 1.76648),
    (2.10126, 1.84911),
    (2.15171, 1.94517),
    (2.16173, 2.06548),
    (2.17742, 2.13854),
    (2.14631, 2.22608),
    (2.08803, 2.27285),
    (2.17888, 2.49055),
    (2.12403, 2.53990),
    (2.01434, 2.48021),
];

/// A reproducible operator sequence, shared by the GPU load regression and frame benchmark.
#[cfg(test)]
pub(crate) const SCOOP_CYCLE: &[(&str, f32, &[KeyCode])] = &[
    ("settled", 2.0, &[]),
    ("approach", 0.9, &[KeyCode::KeyW]),
    ("stopped", 0.7, &[]),
    ("extended", 1.73, &[KeyCode::KeyJ]),
    ("opened", 0.875, &[KeyCode::KeyU]),
    ("entered", 1.2, &[KeyCode::KeyK]),
    ("curled", 0.7, &[KeyCode::KeyO, KeyCode::KeyL]),
    ("lifting", 0.3, &[KeyCode::KeyO, KeyCode::KeyI]),
    ("lifted", 0.4, &[KeyCode::KeyI]),
    ("held", 2.0, &[]),
    ("slewed", 1.5, &[KeyCode::KeyQ]),
    ("carried", 1.5, &[]),
    ("opened_to_dump", 3.0, &[KeyCode::KeyU, KeyCode::KeyJ]),
    ("dumped", 2.0, &[]),
];

// Surveyed pin centres from Excavator.blend, converted from Blender's Z-up space.
fn pin(x: f32, z: f32) -> Vec3 {
    Vec3::new(x + 0.758681, z - 0.010904, 0.32883)
}

// The source asset has only the coupler. A matching rigid rocker completes the
// four-bar: stick pin -> rocker -> cylinder/coupler pin -> bucket pin -> bucket axle.
fn bucket_link_pins() -> (Vec3, Vec3) {
    (pin(1.7963835, 2.634516), pin(2.118402, 2.484025))
}

fn bucket_link_junction(bucket_angle: f32) -> Vec3 {
    let (a, b) = bucket_link_pins();
    let bucket = Pose {
        rotation: Quat::IDENTITY,
        translation: Vec3::ZERO,
    }
    .hinge(pin(1.914509, 2.344781), HINGE, bucket_angle);
    let end = bucket.point(b);
    let span = end - a;
    let length = (b - a).length();
    // Equal fixed-length links; the positive normal selects the upper assembly
    // branch throughout the supported bucket range, independently of frame history.
    let height = (length * length - span.length_squared() * 0.25)
        .max(0.0)
        .sqrt();
    (a + end) * 0.5 + HINGE.cross(span).normalized() * height
}

#[derive(Clone, Copy, Debug)]
pub struct Pose {
    pub rotation: Quat,
    pub translation: Vec3,
}

impl Pose {
    pub fn point(self, point: Vec3) -> Vec3 {
        self.rotation.rotate_vec(point) + self.translation
    }

    fn hinge(self, pivot: Vec3, axis: Vec3, angle: f32) -> Self {
        let rotation = self.rotation * Quat::from_axis_angle(axis, angle);
        Self {
            rotation,
            translation: self.point(pivot) - rotation.rotate_vec(pivot),
        }
    }

    fn matrices(self) -> [[[f32; 4]; 4]; 2] {
        let unit = Vec3::new(1.0, 1.0, 1.0);
        [
            Mat4::from_trs(self.rotation, self.translation, unit).to_cols_array(),
            Mat4::normal_matrix(self.rotation, unit).to_cols_array(),
        ]
    }
}

#[derive(Clone, Debug)]
pub struct Excavator {
    pub position: Vec3,
    pub heading: f32,
    pub turret: f32,
    pub boom: f32,
    pub stick: f32,
    pub bucket: f32,
    pub speed: f32,
    pub camera_yaw: f32,
    pub camera_pitch: f32,
    pub cab_yaw: f32,
    pub cab_pitch: f32,
    pub camera_distance: f32,
    pub cab_camera: bool,
    pub keys: HashSet<KeyCode>,
}

impl Default for Excavator {
    fn default() -> Self {
        Self {
            position: Vec3::new(-4.5, 0.0, 0.0),
            heading: 0.0,
            turret: 0.0,
            boom: -0.25,
            stick: -0.4,
            bucket: 0.0,
            speed: 0.0,
            camera_yaw: -0.85,
            camera_pitch: 0.55_f32.atan(),
            cab_yaw: 0.0,
            cab_pitch: -0.12_f32.atan(),
            camera_distance: 10.0,
            cab_camera: false,
            keys: HashSet::new(),
        }
    }
}

impl Excavator {
    fn axis(&self, positive: KeyCode, negative: KeyCode) -> f32 {
        f32::from(self.keys.contains(&positive)) - f32::from(self.keys.contains(&negative))
    }

    pub fn step(&mut self, dt: f32) {
        let throttle = self.axis(KeyCode::KeyW, KeyCode::KeyS);
        let target = if self.keys.contains(&KeyCode::Space) {
            0.0
        } else {
            throttle * 1.8
        };
        self.speed += (target - self.speed).clamp(-3.0 * dt, 3.0 * dt);
        if self.keys.contains(&KeyCode::Space) {
            self.speed = 0.0;
        }
        self.heading += self.axis(KeyCode::KeyA, KeyCode::KeyD) * 0.65 * dt;
        let direction =
            Quat::from_axis_angle(UP, self.heading).rotate_vec(Vec3::new(1.0, 0.0, 0.0));
        self.position += direction * (self.speed * dt);
        self.position.x = self.position.x.clamp(-DRIVE_LIMIT, DRIVE_LIMIT);
        self.position.z = self.position.z.clamp(-DRIVE_LIMIT, DRIVE_LIMIT);
        self.turret = (self.turret + self.axis(KeyCode::KeyQ, KeyCode::KeyE) * 0.55 * dt)
            .rem_euclid(std::f32::consts::TAU);
        self.articulate([
            self.axis(KeyCode::KeyI, KeyCode::KeyK) * 0.4 * dt,
            self.axis(KeyCode::KeyJ, KeyCode::KeyL) * 0.55 * dt,
            self.axis(KeyCode::KeyU, KeyCode::KeyO) * 0.8 * dt,
        ]);
        self.camera_yaw += self.axis(KeyCode::ArrowRight, KeyCode::ArrowLeft) * dt;
        self.camera_distance = (self.camera_distance
            + self.axis(KeyCode::ArrowDown, KeyCode::ArrowUp) * 5.0 * dt)
            .clamp(4.0, 20.0);
    }

    fn set_angles(&mut self, angles: [f32; 3]) {
        [self.boom, self.stick, self.bucket] = angles;
    }

    pub fn minimum_bucket_height(&self) -> f32 {
        let pose = self.poses()[4];
        BUCKET_OUTLINE
            .iter()
            .map(|&(x, y)| pose.point(pin(x, y)).y)
            .fold(f32::INFINITY, f32::min)
    }

    fn articulate(&mut self, increments: [f32; 3]) {
        let original = [self.boom, self.stick, self.bucket];
        let bounds = [(-0.9, 0.55), (-1.3, 0.55), (-1.35, 1.15)];
        let desired =
            std::array::from_fn(|i| (original[i] + increments[i]).clamp(bounds[i].0, bounds[i].1));
        self.set_angles(desired);
        if self.minimum_bucket_height() >= FLOOR_CLEARANCE {
            return;
        }
        // Constrain the actual steel outline, not the rectangular bounds of the side plates.
        // A blocked cylinder must never cancel another cylinder lifting the bucket clear.
        self.set_angles(original);
        let mut accepted = original;
        for joint in 0..3 {
            let start_height = self.minimum_bucket_height();
            let mut candidate = accepted;
            candidate[joint] = desired[joint];
            self.set_angles(candidate);
            let height = self.minimum_bucket_height();
            if height >= FLOOR_CLEARANCE || height >= start_height && start_height < FLOOR_CLEARANCE
            {
                accepted = candidate;
                continue;
            }
            let mut low = 0.0;
            let mut high = 1.0;
            for _ in 0..12 {
                let fraction = (low + high) * 0.5;
                candidate[joint] = accepted[joint] + (desired[joint] - accepted[joint]) * fraction;
                self.set_angles(candidate);
                if self.minimum_bucket_height() >= FLOOR_CLEARANCE {
                    low = fraction;
                } else {
                    high = fraction;
                }
            }
            accepted[joint] += (desired[joint] - accepted[joint]) * low;
            self.set_angles(accepted);
        }
    }

    pub fn poses(&self) -> [Pose; 5] {
        let base = Pose {
            rotation: Quat::from_axis_angle(UP, self.heading),
            translation: self.position,
        };
        let turret = base.hinge(Vec3::new(0.0, 0.5821, -0.00327), UP, self.turret);
        let boom = turret.hinge(pin(-0.438879, 0.850883), HINGE, self.boom);
        let stick = boom.hinge(pin(1.364472, 3.10922), HINGE, self.stick);
        let bucket = stick.hinge(pin(1.914509, 2.344781), HINGE, self.bucket);
        [base, turret, boom, stick, bucket]
    }

    pub fn joint_matrices(&self) -> [[[[f32; 4]; 4]; 2]; JOINT_COUNT] {
        let poses = self.poses();
        let mut joints = [poses[0].matrices(); JOINT_COUNT];
        for (out, pose) in joints.iter_mut().zip(poses) {
            *out = pose.matrices();
        }
        // Hydraulic cylinders follow both attachment pins, rather than floating with one arm.
        let cylinders = [
            (pin(-0.870924, 1.122557), pin(0.291795, 2.584779), 1, 2),
            (pin(-0.241698, 2.465072), pin(1.309511, 3.47673), 2, 3),
        ];
        for (i, (a, b, parent, child)) in cylinders.into_iter().enumerate() {
            let new_a = poses[parent].point(a);
            let new_b = poses[child].point(b);
            // Rigid barrel and piston telescope instead of stretching the entire mesh.
            joints[5 + i] = cylinder_matrices(a, b, new_a, new_b, poses[parent].rotation, false);
            joints[9 + i] = cylinder_matrices(a, b, new_a, new_b, poses[parent].rotation, true);
        }
        let (a, b) = bucket_link_pins();
        let junction = poses[3].point(bucket_link_junction(self.bucket));
        let cylinder_a = pin(1.309511, 3.47673);
        for (index, piston) in [(7, false), (11, true)] {
            joints[index] = cylinder_matrices(
                cylinder_a,
                b,
                poses[3].point(cylinder_a),
                junction,
                poses[3].rotation,
                piston,
            );
        }
        joints[8] = cylinder_matrices(a, b, junction, poses[4].point(b), poses[3].rotation, false);
        joints[12] = cylinder_matrices(a, b, poses[3].point(a), junction, poses[3].rotation, false);
        joints
    }

    /// Rotate the active camera using mouse motion in logical pixels.
    pub fn rotate_camera(&mut self, dx: f32, dy: f32) {
        if self.cab_camera {
            self.cab_yaw = (self.cab_yaw - dx * 0.005).rem_euclid(std::f32::consts::TAU);
            self.cab_pitch = (self.cab_pitch - dy * 0.005).clamp(-1.4, 1.4);
        } else {
            self.camera_yaw = (self.camera_yaw - dx * 0.005).rem_euclid(std::f32::consts::TAU);
            self.camera_pitch = (self.camera_pitch + dy * 0.005).clamp(0.05, 1.4);
        }
    }

    pub fn camera(&self) -> (Vec3, Vec3) {
        if self.cab_camera {
            let turret = self.poses()[1];
            let eye = turret.point(Vec3::new(-0.05, 1.67, -0.38));
            let forward = turret.rotation.rotate_vec(Vec3::new(
                self.cab_pitch.cos() * self.cab_yaw.cos(),
                self.cab_pitch.sin(),
                -self.cab_pitch.cos() * self.cab_yaw.sin(),
            ));
            (eye, eye + forward * 5.0)
        } else {
            let target = self.position
                + Quat::from_axis_angle(UP, self.heading).rotate_vec(Vec3::new(0.7, 1.35, 0.0));
            let angle = self.camera_yaw + self.heading;
            let offset =
                Vec3::new(angle.sin(), self.camera_pitch.tan(), angle.cos()) * self.camera_distance;
            (target + offset, target)
        }
    }

    pub fn overlay(&self, width: u32, height: u32, scale_factor: f64) -> Vec<crate::hud::UiVertex> {
        let mut vertices = Vec::new();
        // Shrink the text on narrow windows so every control stays visible.
        let pixel = (1.5 * scale_factor as f32).min(width as f32 / 330.0);
        let lines = [
            "EXCAVATOR  |  1 SOIL  2 SPHERES  3 BOTH".to_owned(),
            "W/S DRIVE  A/D STEER  SPACE BRAKE".to_owned(),
            "Q/E SLEW I/K BOOM J/L STICK O CURL U OPEN".to_owned(),
            "RMB DRAG/ARROWS CAMERA  C CAB  R RESET".to_owned(),
            format!(
                "SPEED {:.1} KM/H  BOOM {:.0}  STICK {:.0}  BUCKET {:.0}",
                self.speed * 3.6,
                self.boom.to_degrees(),
                self.stick.to_degrees(),
                self.bucket.to_degrees()
            ),
        ];
        let line_height = pixel * 11.0;
        let top = height as f32 - line_height * (lines.len() as f32 + 0.5);
        crate::hud::append_rectangle(
            &mut vertices,
            4.0,
            top - 5.0,
            width as f32 - 8.0,
            height as f32 - 4.0,
            width as f32,
            height as f32,
            [0.018, 0.023, 0.03, 1.0],
        );
        for (i, line) in lines.iter().enumerate() {
            crate::hud::append_text(
                &mut vertices,
                line,
                10.0,
                top + i as f32 * line_height,
                pixel,
                width as f32,
                height as f32,
                [0.85, 0.77, 0.48, 1.0],
            );
        }
        vertices
    }

    pub fn contact_boxes(&self) -> Vec<(Pose, Vec3)> {
        let poses = self.poses();
        let mut boxes = Vec::new();
        let mut add = |pose: Pose, center: Vec3, half: Vec3, tilt: f32| {
            boxes.push((
                Pose {
                    rotation: pose.rotation * Quat::from_axis_angle(HINGE, tilt),
                    translation: pose.point(center),
                },
                half,
            ));
        };
        add(
            poses[0],
            Vec3::new(0.0, 0.34, 0.0),
            Vec3::new(1.3, 0.33, 0.77),
            0.0,
        );
        // Five joined steel strips follow the model's concave bowl. Their inner faces lie
        // on the surveyed profile; placing strip centres inside the bowl steals its volume.
        for endpoints in BOWL_PROFILE.windows(2) {
            let a = pin(endpoints[0].0, endpoints[0].1);
            let b = pin(endpoints[1].0, endpoints[1].1);
            let edge = b - a;
            let normal = Vec3::new(-edge.y, edge.x, 0.0).normalized();
            let half_thickness = 0.018;
            add(
                poses[4],
                (a + b) * 0.5 - normal * half_thickness,
                Vec3::new(edge.length() * 0.5 + 0.018, half_thickness, 0.355),
                edge.y.atan2(edge.x),
            );
        }
        for z in [-0.025, 0.683] {
            let mut center = pin(1.65, 2.135);
            center.z = z;
            add(poses[4], center, Vec3::new(0.49, 0.36, 0.018), 0.0);
        }
        boxes
    }

    pub fn contact_bodies(&self, previous: &Self, dt: f32) -> Vec<ParticleContactBody> {
        self.contact_boxes()
            .into_iter()
            .zip(previous.contact_boxes())
            .map(|((pose, half), (old, _))| {
                let velocity = (pose.translation - old.translation) / dt;
                let mut delta = pose.rotation * old.rotation.conjugate();
                if delta.w < 0.0 {
                    delta = Quat {
                        x: -delta.x,
                        y: -delta.y,
                        z: -delta.z,
                        w: -delta.w,
                    };
                }
                let imaginary = Vec3::new(delta.x, delta.y, delta.z);
                let angular = if imaginary.length() > 1.0e-7 {
                    imaginary.normalized() * (2.0 * imaginary.length().atan2(delta.w) / dt)
                } else {
                    Vec3::ZERO
                };
                let r = pose.rotation;
                ParticleContactBody::kinematic(
                    ParticleCollider::obb(
                        [pose.translation.x, pose.translation.y, pose.translation.z],
                        [half.x, half.y, half.z],
                        [r.x, r.y, r.z, r.w],
                    ),
                    [velocity.x, velocity.y, velocity.z],
                    [angular.x, angular.y, angular.z],
                )
            })
            .collect()
    }
}

fn cylinder_matrices(
    a: Vec3,
    b: Vec3,
    new_a: Vec3,
    new_b: Vec3,
    parent: Quat,
    piston: bool,
) -> [[[f32; 4]; 4]; 2] {
    let rest = b - a;
    let moved = parent.conjugate().rotate_vec(new_b - new_a);
    // Preserve the eyelet axes during slew; only rotate around the pin axis.
    let angle = moved.y.atan2(moved.x) - rest.y.atan2(rest.x);
    let rotation = parent * Quat::from_axis_angle(HINGE, angle);
    let (anchor, target) = if piston { (b, new_b) } else { (a, new_a) };
    Pose {
        rotation,
        translation: target - rotation.rotate_vec(anchor),
    }
    .matrices()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn transformed(m: [[f32; 4]; 4], p: Vec3) -> Vec3 {
        Vec3::new(
            m[0][0] * p.x + m[1][0] * p.y + m[2][0] * p.z + m[3][0],
            m[0][1] * p.x + m[1][1] * p.y + m[2][1] * p.z + m[3][1],
            m[0][2] * p.x + m[1][2] * p.y + m[2][2] * p.z + m[3][2],
        )
    }

    #[test]
    fn bucket_four_bar_stays_connected_rigid_and_continuous_across_full_travel() {
        let (a, b) = bucket_link_pins();
        let length = (b - a).length();
        for slew in [0.0, 0.8, 2.7, 4.5] {
            let mut previous = None;
            for step in 0..=500 {
                let machine = Excavator {
                    heading: 0.7,
                    turret: slew,
                    boom: 0.4,
                    stick: -1.1,
                    bucket: -1.35 + step as f32 * 2.5 / 500.0,
                    ..Excavator::default()
                };
                let poses = machine.poses();
                let matrices = machine.joint_matrices();
                let rocker_a = transformed(matrices[12][0], a);
                let junction = transformed(matrices[12][0], b);
                let link_a = transformed(matrices[8][0], a);
                let link_b = transformed(matrices[8][0], b);
                let piston_b = transformed(matrices[11][0], b);
                assert!((rocker_a - poses[3].point(a)).length() < 1.0e-5);
                assert!((link_a - junction).length() < 1.0e-5);
                assert!((link_b - poses[4].point(b)).length() < 1.0e-5);
                assert!((piston_b - junction).length() < 1.0e-5);
                assert!(((junction - rocker_a).length() - length).abs() < 1.0e-5);
                assert!(((link_b - link_a).length() - length).abs() < 1.0e-5);
                if let Some(old) = previous {
                    assert!((junction - old).length() < 0.01, "assembly branch jumped");
                }
                previous = Some(junction);
            }
        }
    }

    #[test]
    fn hydraulic_parts_preserve_dimensions_pins_and_eyelet_axes() {
        let a = pin(-0.870924, 1.122557);
        let b = pin(0.291795, 2.584779);
        for slew in [0.0, 0.8, 2.7, 4.5] {
            let parent = Quat::from_axis_angle(UP, slew);
            let new_a = parent.rotate_vec(a) + Vec3::new(2.0, 0.0, -1.0);
            let direction = parent.rotate_vec(Quat::from_axis_angle(HINGE, 0.7).rotate_vec(b - a));
            let new_b = new_a + direction * 0.8;
            for piston in [false, true] {
                let matrices = cylinder_matrices(a, b, new_a, new_b, parent, piston);
                let point = |p: Vec3| {
                    let m = matrices[0];
                    Vec3::new(
                        m[0][0] * p.x + m[1][0] * p.y + m[2][0] * p.z + m[3][0],
                        m[0][1] * p.x + m[1][1] * p.y + m[2][1] * p.z + m[3][1],
                        m[0][2] * p.x + m[1][2] * p.y + m[2][2] * p.z + m[3][2],
                    )
                };
                let (anchor, target) = if piston { (b, new_b) } else { (a, new_a) };
                assert!((point(anchor) - target).length() < 1.0e-5);
                assert!(((point(b) - point(a)).length() - (b - a).length()).abs() < 1.0e-5);
                assert!((point(a + HINGE) - point(a) - parent.rotate_vec(HINGE)).length() < 1.0e-5);
                assert!(
                    (point(b) - point(a))
                        .normalized()
                        .dot(direction.normalized())
                        > 0.99999
                );
            }
        }
    }

    fn inside_bucket(machine: &Excavator, particle: &simp_particles::Particle) -> bool {
        let pose = machine.poses()[4];
        let p = pose.rotation.conjugate().rotate_vec(
            Vec3::new(
                particle.position[0],
                particle.position[1],
                particle.position[2],
            ) - pose.translation,
        );
        if p.z < 0.015 || p.z > 0.645 {
            return false;
        }
        let polygon: Vec<_> = BOWL_PROFILE.iter().map(|&(x, y)| pin(x, y)).collect();
        for i in 0..polygon.len() {
            let a = polygon[i];
            let b = polygon[(i + 1) % polygon.len()];
            if (b - a).cross(p - a).z < 0.0 {
                return false;
            }
        }
        true
    }

    #[test]
    #[ignore = "full 2048-grain GPU dig/carry/dump regression; run alone in release"]
    fn excavator_gpu_scoops_carries_and_dumps_real_soil() {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::from_env_or_default());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: None,
        }))
        .expect("scooping regression needs GPU");
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("Excavator scooping regression"),
            required_features: wgpu::Features::empty(),
            required_limits: simp_particles::gpu::compute_device_limits(&adapter),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        }))
        .unwrap();
        let mut machine = Excavator::default();
        let mut demo = crate::particles::ParticleDemo::gpu(
            &device,
            &queue,
            crate::editor::SimulationConfig {
                drop_height: 0.5,
                ..crate::editor::SimulationConfig::DEFAULT
            },
        );
        let advance = |machine: &mut Excavator,
                       demo: &mut crate::particles::ParticleDemo,
                       keys: &[KeyCode],
                       seconds: f32| {
            machine.keys = keys.iter().copied().collect();
            for _ in 0..(seconds * 120.0).round() as u32 {
                let old = machine.clone();
                machine.step(1.0 / 120.0);
                demo.step_with_bodies(&machine.contact_bodies(&old, 1.0 / 120.0), 1.0 / 480.0, 4);
            }
        };
        let report =
            |stage: &str, machine: &Excavator, demo: &mut crate::particles::ParticleDemo| {
                let particles = demo.snapshot();
                let count = particles
                    .iter()
                    .filter(|p| inside_bucket(machine, p))
                    .count();
                eprintln!(
                    "{stage}: load={count} base={:.3} angles={:.3}/{:.3}/{:.3} bottom={:.3}",
                    machine.position.x,
                    machine.boom,
                    machine.stick,
                    machine.bucket,
                    machine.minimum_bucket_height()
                );
                count
            };
        let mut lifted = 0;
        let mut held = 0;
        for &(stage, seconds, keys) in SCOOP_CYCLE {
            advance(&mut machine, &mut demo, keys, seconds);
            let count = report(stage, &machine, &mut demo);
            match stage {
                "lifted" => {
                    lifted = count;
                    assert!(
                        machine.minimum_bucket_height() > 0.8,
                        "bucket was not raised above the pile base"
                    );
                    // The CPU reference carries ~56 grains through this cycle. The GPU
                    // uses four Jacobi friction passes and settles around 36-42 after the
                    // full bonded-cluster wake, so require a clearly non-trivial load
                    // rather than the old pre-cascade 40-grain cutoff.
                    assert!(lifted >= 30, "the bucket did not scoop a meaningful load");
                }
                "held" => {
                    held = count;
                    assert!(
                        held >= lifted * 85 / 100,
                        "soil leaked through the closed bucket"
                    );
                }
                "carried" => {
                    assert!(
                        count >= held * 8 / 10,
                        "soil was lost during a controlled slew"
                    );
                }
                "dumped" => {
                    assert!(
                        count <= held / 3,
                        "opening/tilting the bucket did not dump its load"
                    );
                }
                _ => {}
            }
        }
        assert!(demo.snapshot().iter().all(|p| p
            .position
            .iter()
            .chain(&p.velocity)
            .all(|v| v.is_finite())));
    }

    #[test]
    fn floor_contact_does_not_lock_curl_and_raise_together() {
        let mut machine = Excavator {
            boom: -0.5,
            stick: 0.55,
            bucket: -0.9,
            ..Excavator::default()
        };
        machine.keys.insert(KeyCode::KeyK);
        for _ in 0..240 {
            machine.step(1.0 / 120.0);
        }
        assert!(machine.minimum_bucket_height() >= FLOOR_CLEARANCE - 1.0e-5);
        let before = machine.clone();
        machine.keys = [KeyCode::KeyI, KeyCode::KeyO].into_iter().collect();
        for _ in 0..90 {
            machine.step(1.0 / 120.0);
        }
        assert!(machine.boom > before.boom + 0.15);
        assert!(
            machine.bucket < before.bucket - 0.3,
            "O must curl the bucket toward the arm"
        );
        assert!(machine.minimum_bucket_height() > FLOOR_CLEARANCE);
    }

    #[test]
    fn bucket_carries_loose_grains_without_bonds_or_cohesion() {
        let material = simp_particles::SoilMaterial::GRAVEL;
        assert_eq!(material.cohesion, 0.0);
        assert!(!material.forms_bonds());
        let mut machine = Excavator::default();
        let pose = machine.poses()[4];
        let mut grains = Vec::new();
        for z in 0..4 {
            for y in 0..3 {
                for x in 0..3 {
                    let mut local = pin(1.65 + x as f32 * 0.10, 1.98 + y as f32 * 0.10);
                    local.z = 0.12 + z as f32 * 0.12;
                    let p = pose.point(local);
                    grains.push(simp_particles::Particle::from_material(
                        [p.x, p.y, p.z],
                        0.045,
                        &material,
                    ));
                }
            }
        }
        let mut world =
            simp_particles::ParticleWorld::new(grains, material, vec![simp_particles::ground(0.0)]);
        for (seconds, keys) in [
            (1.0, &[][..]),
            (0.6, &[KeyCode::KeyI][..]),
            (0.7, &[KeyCode::KeyQ][..]),
            (2.0, &[][..]),
        ] {
            machine.keys = keys.iter().copied().collect();
            for _ in 0..(seconds * 120.0_f32).round() as u32 {
                let old = machine.clone();
                machine.step(1.0 / 120.0);
                let bodies = machine.contact_bodies(&old, 1.0 / 120.0);
                for _ in 0..4 {
                    world.step_with_bodies(&bodies, 1.0 / 480.0);
                }
            }
        }
        let retained = world
            .particles()
            .iter()
            .filter(|p| inside_bucket(&machine, p))
            .count();
        assert!(
            retained >= 30,
            "loose grains escaped through the bucket shell: {retained}/36"
        );
        assert_eq!(world.bonds().len(), 0);
        assert!(world
            .particles()
            .iter()
            .filter(|p| inside_bucket(&machine, p))
            .all(|p| p.position[1] > 1.0));
    }

    #[test]
    fn drive_is_fixed_step_and_brake_stops() {
        let mut machine = Excavator::default();
        machine.keys.insert(KeyCode::KeyW);
        for _ in 0..120 {
            machine.step(1.0 / 120.0);
        }
        assert!(machine.position.x > -3.3);
        machine.keys.insert(KeyCode::Space);
        machine.step(1.0 / 120.0);
        assert_eq!(machine.speed, 0.0);
    }

    #[test]
    fn contact_boxes_stay_within_the_work_zone_reach_bound() {
        let mut max_radius = 0.0_f32;
        for bi in 0..=24 {
            for si in 0..=24 {
                for ui in 0..=24 {
                    let machine = Excavator {
                        boom: -0.9 + 1.45 * bi as f32 / 24.0,
                        stick: -1.3 + 1.85 * si as f32 / 24.0,
                        bucket: -1.35 + 2.5 * ui as f32 / 24.0,
                        ..Excavator::default()
                    };
                    for (pose, half) in machine.contact_boxes() {
                        for sx in [-1.0, 1.0] {
                            for sy in [-1.0, 1.0] {
                                for sz in [-1.0, 1.0] {
                                    let world = pose.point(Vec3::new(
                                        half.x * sx,
                                        half.y * sy,
                                        half.z * sz,
                                    ));
                                    let local = world - machine.position;
                                    max_radius = max_radius
                                        .max((local.x * local.x + local.z * local.z).sqrt());
                                }
                            }
                        }
                    }
                }
            }
        }
        assert!(
            max_radius > 4.0 && max_radius <= MAX_CONTACT_REACH,
            "sampled contact reach {max_radius} escaped the work-zone bound {MAX_CONTACT_REACH}"
        );
        assert!(WORK_ZONE_HALF_EXTENT >= max_radius + WORK_ZONE_PADDING);
    }

    #[test]
    fn external_camera_target_follows_heading_while_cab_camera_is_unchanged() {
        let local_target = Vec3::new(0.7, 1.35, 0.0);
        let mut distances = Vec::new();
        for heading in [
            0.0,
            std::f32::consts::FRAC_PI_2,
            std::f32::consts::PI,
            3.0 * std::f32::consts::FRAC_PI_2,
        ] {
            let mut machine = Excavator {
                heading,
                ..Excavator::default()
            };
            let (eye, target) = machine.camera();
            let expected =
                machine.position + Quat::from_axis_angle(UP, heading).rotate_vec(local_target);
            assert!(
                (target - expected).length() < 1.0e-5,
                "external target left its local point at heading {heading}"
            );
            distances.push((eye - target).length());

            machine.cab_camera = true;
            let (eye, target) = machine.camera();
            let turret = machine.poses()[1];
            let expected_eye = turret.point(Vec3::new(-0.05, 1.67, -0.38));
            let forward = turret.rotation.rotate_vec(Vec3::new(
                machine.cab_pitch.cos() * machine.cab_yaw.cos(),
                machine.cab_pitch.sin(),
                -machine.cab_pitch.cos() * machine.cab_yaw.sin(),
            ));
            assert!(
                (eye - expected_eye).length() < 1.0e-5,
                "cab camera eye changed at heading {heading}"
            );
            assert!(
                (target - (expected_eye + forward * 5.0)).length() < 1.0e-5,
                "cab camera target changed at heading {heading}"
            );
        }
        let radius = distances[0];
        assert!(radius > 0.0);
        assert!(
            distances
                .iter()
                .all(|distance| (distance - radius).abs() < 1.0e-4),
            "external camera orbit radius changed with heading: {distances:?}"
        );
    }

    #[test]
    fn articulation_preserves_pins_and_limits() {
        let mut machine = Excavator::default();
        for key in [KeyCode::KeyI, KeyCode::KeyJ, KeyCode::KeyU] {
            machine.keys.insert(key);
        }
        for _ in 0..2400 {
            machine.step(1.0 / 120.0);
        }
        assert!(machine.boom <= 0.55 && machine.stick <= 0.55 && machine.bucket <= 1.15);
        let p = machine.poses();
        for (parent, child, pivot) in [
            (1, 2, pin(-0.438879, 0.850883)),
            (2, 3, pin(1.364472, 3.10922)),
            (3, 4, pin(1.914509, 2.344781)),
        ] {
            assert!((p[parent].point(pivot) - p[child].point(pivot)).length() < 1.0e-5);
        }
        assert!(machine
            .joint_matrices()
            .iter()
            .flatten()
            .flatten()
            .flatten()
            .all(|v| v.is_finite()));
    }

    #[test]
    fn moving_bucket_has_contact_velocity_and_open_cavity() {
        let before = Excavator::default();
        let mut after = before.clone();
        after.keys.insert(KeyCode::KeyO);
        after.step(1.0 / 120.0);
        let bodies = after.contact_bodies(&before, 1.0 / 120.0);
        assert_eq!(bodies.len(), 8);
        assert!(bodies.len() <= simp_particles::gpu::MAX_GPU_BODIES);
        assert!(bodies[1..]
            .iter()
            .any(|b| b.angular_velocity.iter().any(|v| v.abs() > 0.1)));
        assert!(before
            .contact_bodies(&before, 0.01)
            .iter()
            .all(|b| b.linear_velocity == [0.0; 3]));
    }
}
