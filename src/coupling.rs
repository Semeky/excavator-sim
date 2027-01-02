//! Fixed-step coupling between the CPU DEM particle world and rigid bodies.
//!
//! Every particle step sees the current rigid-body pose, linear velocity, angular velocity and
//! world-space inverse inertia. The particle solver returns the exact opposite impulse for each
//! body; that impulse is applied to the rigid body before the rigid solver advances it. Static
//! and kinematic bodies have zero inverse mass, so they affect particles without receiving a
//! reaction impulse themselves.

use crate::math::{Quat, Vec3};
use crate::physics::{Collider, RigidBody, World};
use simp_particles::gpu::{GpuParticleWorld, MAX_GPU_BODIES};
use simp_particles::{
    Particle, ParticleBodyImpulse, ParticleCollider, ParticleContactBody, ParticleWorld,
};

/// Owns a DEM particle world and a rigid-body world stepped together at the same fixed rate.
pub struct CoupledWorld {
    particles: ParticleWorld,
    rigid: World,
}

impl CoupledWorld {
    /// Wraps existing particle and rigid-body state.
    ///
    /// Static particle colliders stay inside the `ParticleWorld`. Every body in `rigid` is
    /// also offered to the particle solver, so plane and box rigid bodies collide with grains.
    pub fn new(particles: ParticleWorld, rigid: World) -> Self {
        Self { particles, rigid }
    }

    /// Advances both solvers by one shared fixed step.
    pub fn step(&mut self, dt: f32) {
        let contact_bodies: Vec<ParticleContactBody> = self
            .rigid
            .bodies()
            .iter()
            .map(contact_body_from_rigid)
            .collect();
        self.particles.step_with_bodies(&contact_bodies, dt);

        let impulses: Vec<ParticleBodyImpulse> = self.particles.solver().body_impulses().to_vec();
        debug_assert_eq!(impulses.len(), self.rigid.bodies().len());
        for (body_index, impulse) in impulses.into_iter().enumerate() {
            let body = self.rigid.body_mut(body_index);
            body.apply_contact_impulse(
                Vec3::new(impulse.linear[0], impulse.linear[1], impulse.linear[2]),
                Vec3::new(impulse.angular[0], impulse.angular[1], impulse.angular[2]),
            );
        }
        self.rigid.step(dt);
    }

    pub fn particles(&self) -> &[Particle] {
        self.particles.particles()
    }

    #[cfg(test)]
    pub fn particle_world(&self) -> &ParticleWorld {
        &self.particles
    }

    pub fn rigid(&self) -> &World {
        &self.rigid
    }

    pub fn rigid_mut(&mut self) -> &mut World {
        &mut self.rigid
    }
}

/// Owns a GPU DEM particle world and a CPU rigid-body world stepped together at one rate.
///
/// This is the GPU counterpart of [`CoupledWorld`] for moving, kinematic and dynamic bodies.
/// The small body-impulse buffer is read back after every particle step so rigid bodies
/// receive their equal-and-opposite reactions. The interactive GPU particle demo uses static
/// colliders and never synchronizes with the CPU; this world is intended for integration
/// tests and for simulations whose rigid bodies are already simulated on the CPU.
pub struct CoupledGpuWorld {
    particles: GpuParticleWorld,
    rigid: World,
}

impl CoupledGpuWorld {
    /// Wraps existing GPU particle and CPU rigid-body state.
    ///
    /// Every rigid body is offered to the particle solver, so the rigid world may contain at
    /// most [`MAX_GPU_BODIES`] bodies. Use a separate static collider in `particles` for
    /// immovable geometry that should not count toward that limit.
    pub fn new(particles: GpuParticleWorld, rigid: World) -> Self {
        assert!(
            rigid.bodies().len() <= MAX_GPU_BODIES,
            "the GPU particle solver supports at most {MAX_GPU_BODIES} contact bodies"
        );
        Self { particles, rigid }
    }

    /// Advances both solvers by one shared fixed step.
    pub fn step(&mut self, dt: f32) {
        let contact_bodies: Vec<ParticleContactBody> = self
            .rigid
            .bodies()
            .iter()
            .map(contact_body_from_rigid)
            .collect();
        self.particles.step_with_bodies(&contact_bodies, dt);
        let impulses = self.particles.read_body_impulses();
        debug_assert_eq!(impulses.len(), self.rigid.bodies().len());
        for (body_index, impulse) in impulses.into_iter().enumerate() {
            let body = self.rigid.body_mut(body_index);
            body.apply_contact_impulse(
                Vec3::new(impulse.linear[0], impulse.linear[1], impulse.linear[2]),
                Vec3::new(impulse.angular[0], impulse.angular[1], impulse.angular[2]),
            );
        }
        self.rigid.step(dt);
    }

    pub fn particle_world_mut(&mut self) -> &mut GpuParticleWorld {
        &mut self.particles
    }

    pub fn rigid(&self) -> &World {
        &self.rigid
    }

    pub fn rigid_mut(&mut self) -> &mut World {
        &mut self.rigid
    }
}

fn contact_body_from_rigid(body: &RigidBody) -> ParticleContactBody {
    let collider = match body.collider {
        Collider::Box { half_extents } => ParticleCollider::obb(
            [body.position.x, body.position.y, body.position.z],
            [half_extents.x, half_extents.y, half_extents.z],
            quaternion_array(body.orientation),
        ),
        Collider::Plane { normal } => {
            let normal = body.orientation.rotate_vec(normal).normalized();
            ParticleCollider::plane([normal.x, normal.y, normal.z], -normal.dot(body.position))
        }
    };
    let inverse_inertia_axis = |axis: Vec3| {
        let value = body.inverse_inertia_world(axis);
        [value.x, value.y, value.z]
    };
    ParticleContactBody::dynamic(
        collider,
        [body.position.x, body.position.y, body.position.z],
        [
            body.linear_velocity.x,
            body.linear_velocity.y,
            body.linear_velocity.z,
        ],
        [
            body.angular_velocity.x,
            body.angular_velocity.y,
            body.angular_velocity.z,
        ],
        body.inverse_mass(),
        [
            inverse_inertia_axis(Vec3::new(1.0, 0.0, 0.0)),
            inverse_inertia_axis(Vec3::new(0.0, 1.0, 0.0)),
            inverse_inertia_axis(Vec3::new(0.0, 0.0, 1.0)),
        ],
    )
}

fn quaternion_array(orientation: Quat) -> [f32; 4] {
    [orientation.x, orientation.y, orientation.z, orientation.w]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::physics::DEFAULT_FIXED_DT;
    use simp_particles::ParticleMaterial;

    fn gpu_test_device(label: &str) -> Option<(wgpu::Device, wgpu::Queue)> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::from_env_or_default());
        let Some(adapter) =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                compatible_surface: None,
            }))
            .ok()
        else {
            simp_particles::gpu::test_support::allow_skip(label, "no compute adapter");
            return None;
        };
        let Some(device) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("SIMP GPU coupling unit-test device"),
            required_features: wgpu::Features::empty(),
            required_limits: simp_particles::gpu::compute_device_limits(&adapter),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        }))
        .ok() else {
            simp_particles::gpu::test_support::allow_skip(label, "no compute device");
            return None;
        };
        Some(device)
    }

    #[test]
    fn particle_impulse_pushes_a_finite_mass_box_and_conserves_momentum() {
        let material = ParticleMaterial {
            linear_drag: 0.0,
            ..ParticleMaterial::default()
        };
        let mut rigid = World::new(Vec3::ZERO);
        let mut box_body =
            RigidBody::dynamic_box(Vec3::ZERO, Quat::IDENTITY, Vec3::new(0.2, 0.2, 0.2), 2.0);
        box_body.linear_damping = 0.0;
        box_body.angular_damping = 0.0;
        let box_index = rigid.add_body(box_body);
        let particles = ParticleWorld::new(
            vec![Particle::new([-0.27, 0.0, 0.0], [1.5, 0.0, 0.0], 0.05, 1.0)],
            material,
            Vec::new(),
        );
        let mut coupled = CoupledWorld::new(particles, rigid);
        let dt = 1.0 / 480.0;
        for _ in 0..30 {
            coupled.step(dt);
        }

        let body = coupled.rigid().body(box_index);
        let particle = coupled.particles()[0];
        assert!(
            body.linear_velocity.x > 0.05,
            "the particle did not push the box: {:?}",
            body.linear_velocity
        );
        assert!(
            particle.velocity[0] < 1.49,
            "the box did not slow the particle: {:?}",
            particle.velocity
        );
        let momentum_after = particle.mass * particle.velocity[0] + 2.0 * body.linear_velocity.x;
        assert!(
            (momentum_after - 1.5).abs() < 1.0e-3,
            "x momentum changed from 1.5 to {momentum_after}"
        );
    }

    #[test]
    fn rigid_plane_is_visible_to_particles_through_coupling() {
        let material = ParticleMaterial::default();
        let mut rigid = World::default();
        let floor = rigid.add_body(RigidBody::fixed_plane(
            Vec3::new(0.0, 0.5, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
        ));
        let particle_world = ParticleWorld::new(
            vec![Particle::new([0.0, 0.7, 0.0], [0.0; 3], 0.05, 1.0)],
            material,
            Vec::new(),
        );
        let mut coupled = CoupledWorld::new(particle_world, rigid);
        for _ in 0..240 {
            coupled.step(DEFAULT_FIXED_DT);
        }

        let particle = coupled.particles()[0];
        assert!(particle.position[1] > 0.5 + particle.radius - 0.02);
        assert!(coupled.rigid().body(floor).linear_velocity.length() == 0.0);
    }

    #[test]
    fn gpu_coupled_world_matches_the_cpu_coupled_world_and_conserves_momentum() {
        let Some((device, queue)) = gpu_test_device("GPU coupling test") else {
            return;
        };
        let material = ParticleMaterial {
            static_friction: 0.0,
            dynamic_friction: 0.0,
            linear_drag: 0.0,
            ..ParticleMaterial::default()
        };
        let particle = Particle::new([-0.27, 0.0, 0.0], [1.5, 0.0, 0.0], 0.05, 1.0);
        let make_rigid = || {
            let mut rigid = World::new(Vec3::ZERO);
            let mut body =
                RigidBody::dynamic_box(Vec3::ZERO, Quat::IDENTITY, Vec3::new(0.2, 0.2, 0.2), 2.0);
            body.linear_damping = 0.0;
            body.angular_damping = 0.0;
            rigid.add_body(body);
            rigid
        };
        let make_cpu_particles = || {
            let mut world = ParticleWorld::new(vec![particle], material, Vec::new());
            world.solver_mut().set_gravity([0.0; 3]);
            world
        };
        let make_gpu_particles = || {
            let mut world = GpuParticleWorld::new(&device, &queue, &[particle], &material, &[]);
            world.set_gravity([0.0; 3]);
            world
        };
        let mut cpu = CoupledWorld::new(make_cpu_particles(), make_rigid());
        let mut gpu = CoupledGpuWorld::new(make_gpu_particles(), make_rigid());
        let dt = DEFAULT_FIXED_DT;
        for _ in 0..120 {
            cpu.step(dt);
            gpu.step(dt);
        }

        let gpu_particles = gpu.particle_world_mut().read_particles();
        let cpu_body = cpu.rigid().body(0);
        let gpu_body = gpu.rigid().body(0);
        let cpu_particle = cpu.particles()[0];
        let gpu_particle = gpu_particles[0];
        let cpu_velocity = [
            cpu_body.linear_velocity.x,
            cpu_body.linear_velocity.y,
            cpu_body.linear_velocity.z,
        ];
        let gpu_velocity = [
            gpu_body.linear_velocity.x,
            gpu_body.linear_velocity.y,
            gpu_body.linear_velocity.z,
        ];
        for axis in 0..3 {
            assert!((cpu_velocity[axis] - gpu_velocity[axis]).abs() < 2.0e-2);
            assert!((cpu_particle.velocity[axis] - gpu_particle.velocity[axis]).abs() < 2.0e-2);
        }
        assert!(gpu_body.linear_velocity.x > 0.05);
        assert!(gpu_particle.velocity[0] < 1.49);
        let momentum_after =
            gpu_particle.mass * gpu_particle.velocity[0] + 2.0 * gpu_body.linear_velocity.x;
        assert!(
            (momentum_after - 1.5).abs() < 1.0e-3,
            "x momentum changed from 1.5 to {momentum_after}"
        );
    }
}
