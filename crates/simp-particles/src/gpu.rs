//! wgpu compute backend for the soft-sphere DEM solver.
//!
//! One step is a chain of dispatches on the `particles` storage buffer: rebuild the spatial
//! hash grid, wake sleeping neighbours, accumulate normal forces, integrate velocities, run
//! several Jacobi friction relaxations and finally integrate positions. The buffer can be
//! bound directly as read-only storage by a vertex shader, so no per-frame CPU readback or
//! instance upload is needed for rendering.

use crate::collision::ParticleCollider;
use crate::material::ParticleMaterial;
use crate::particle::Particle;
use crate::solver::{DEFAULT_SLEEP_SPEED, DEFAULT_SLEEP_TIME, STANDARD_GRAVITY};
use bytemuck::{Pod, Zeroable};
use std::mem::size_of;
use std::num::NonZeroU64;
use wgpu::util::DeviceExt;

const WORKGROUP_SIZE: u32 = 64;
const FRICTION_PASSES: u32 = 4;
const FRICTION_RELAXATION: f32 = 0.5;
/// Static colliders are passed inline in the uniform block on the GPU path.
pub const MAX_GPU_COLLIDERS: usize = 8;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct GridEntry {
    next: i32,
    cell: [i32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct GpuCollider {
    kind: u32,
    _padding: [u32; 3],
    // Plane: normal in xyz. Sphere or box: centre in xyz.
    primary: [f32; 4],
    // Plane: offset in x. Sphere: radius in x. Box: half extents in xyz.
    shape: [f32; 4],
    // OBB: world-from-local rotation quaternion `[x, y, z, w]`.
    frame: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct GpuParams {
    gravity_dt: [f32; 4],
    grid: [f32; 4],
    counts: [u32; 4],
    material: [f32; 4],
    sleep: [f32; 4],
    colliders: [GpuCollider; MAX_GPU_COLLIDERS],
}

const _: () = {
    assert!(size_of::<GridEntry>() == 16);
    assert!(size_of::<GpuCollider>() == 64);
    assert!(size_of::<GpuParams>() == 592);
};

struct GpuPipelines {
    clear_grid: wgpu::ComputePipeline,
    build_grid: wgpu::ComputePipeline,
    wake_sleepers: wgpu::ComputePipeline,
    compute_forces: wgpu::ComputePipeline,
    integrate_velocities: wgpu::ComputePipeline,
    friction_pass: wgpu::ComputePipeline,
    apply_friction: wgpu::ComputePipeline,
    integrate_positions: wgpu::ComputePipeline,
}

/// GPU-resident particle world. All simulation state stays in storage buffers between steps.
pub struct GpuParticleWorld {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipelines: GpuPipelines,
    bind_group: wgpu::BindGroup,
    particle_buffer: wgpu::Buffer,
    forces_buffer: wgpu::Buffer,
    grid_entries_buffer: wgpu::Buffer,
    state_buffer: wgpu::Buffer,
    params_buffer: wgpu::Buffer,
    params: GpuParams,
    particle_count: usize,
    table_size: usize,
    steps: u64,
}

impl GpuParticleWorld {
    /// Uploads the initial state and creates all compute resources.
    ///
    /// `particles` must not be empty. Every particle radius must fit the grid cell based on
    /// the largest radius; the same contract is enforced by the CPU [`crate::DemSolver`].
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        particles: &[Particle],
        material: &ParticleMaterial,
        colliders: &[ParticleCollider],
    ) -> Self {
        material.validate();
        assert!(
            !particles.is_empty(),
            "the GPU particle world needs at least one particle"
        );
        assert!(
            particles.iter().all(|particle| particle
                .position
                .iter()
                .all(|value| value.is_finite())
                && particle.velocity.iter().all(|value| value.is_finite())
                && particle.radius.is_finite()
                && particle.radius > 0.0
                && particle.mass.is_finite()
                && particle.mass > 0.0),
            "GPU particles must be finite and have positive radius and mass"
        );

        let particle_count = particles.len();
        let table_size = particle_count.saturating_mul(4).max(64).next_power_of_two();
        let particle_count_u32 =
            u32::try_from(particle_count).expect("particle count must fit in u32");
        let table_size_u32 = u32::try_from(table_size).expect("spatial hash table must fit in u32");
        let collider_count =
            u32::try_from(colliders.len()).expect("collider count must fit in u32");
        assert!(
            colliders.len() <= MAX_GPU_COLLIDERS,
            "the GPU particle path supports at most {MAX_GPU_COLLIDERS} static colliders"
        );
        let max_radius = particles
            .iter()
            .map(|particle| particle.radius)
            .fold(0.0_f32, f32::max);
        let cell_size = (2.0 * max_radius * 1.001).max(0.01);
        let damping_ratio = material.damping_ratio();

        let params = GpuParams {
            gravity_dt: [
                STANDARD_GRAVITY[0],
                STANDARD_GRAVITY[1],
                STANDARD_GRAVITY[2],
                crate::DEFAULT_STEP_SECONDS,
            ],
            grid: [cell_size, cell_size.recip(), 0.0, 0.0],
            counts: [
                particle_count_u32,
                table_size_u32,
                collider_count,
                FRICTION_PASSES,
            ],
            material: [
                material.normal_stiffness,
                material.friction,
                damping_ratio,
                material.linear_drag,
            ],
            sleep: [
                DEFAULT_SLEEP_SPEED,
                DEFAULT_SLEEP_TIME,
                DEFAULT_SLEEP_SPEED * 2.0,
                FRICTION_RELAXATION,
            ],
            colliders: {
                let mut inline = [GpuCollider::zeroed(); MAX_GPU_COLLIDERS];
                for (destination, collider) in inline.iter_mut().zip(colliders) {
                    *destination = gpu_collider(collider);
                }
                inline
            },
        };

        let particle_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Particles simulation buffer"),
            contents: bytemuck::cast_slice(particles),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
        });
        let forces_buffer = zero_buffer(
            device,
            "Particle force buffer",
            particle_count * size_of::<[f32; 8]>(),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        );
        let grid_entries_buffer = zero_buffer(
            device,
            "Spatial hash entries",
            particle_count * size_of::<GridEntry>(),
            wgpu::BufferUsages::STORAGE,
        );
        // Heads + sleep flags + sleep timers share one atomic buffer.
        let state_words = table_size + particle_count * 2;
        let state_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Particle atomic state buffer"),
            contents: bytemuck::cast_slice(&vec![0_u32; state_words]),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let params_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Particle solver parameters"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("SIMP Particles DEM compute shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("gpu/dem.wgsl").into()),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("SIMP Particles DEM bind group layout"),
            entries: &[
                storage_layout_entry(0, false),
                storage_layout_entry(1, false),
                storage_layout_entry(2, false),
                storage_layout_entry(3, false),
                uniform_layout_entry(4),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("SIMP Particles DEM pipeline layout"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });

        let make_pipeline = |label: &'static str, entry_point: &'static str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some(entry_point),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        };
        let pipelines = GpuPipelines {
            clear_grid: make_pipeline("SIMP clear spatial hash", "clear_grid"),
            build_grid: make_pipeline("SIMP build spatial hash", "build_grid"),
            wake_sleepers: make_pipeline("SIMP wake particles", "wake_sleepers"),
            compute_forces: make_pipeline("SIMP DEM normal forces", "compute_forces"),
            integrate_velocities: make_pipeline(
                "SIMP DEM integrate velocities",
                "integrate_velocities",
            ),
            friction_pass: make_pipeline("SIMP DEM friction pass", "friction_pass"),
            apply_friction: make_pipeline("SIMP apply friction", "apply_friction"),
            integrate_positions: make_pipeline(
                "SIMP DEM integrate positions",
                "integrate_positions",
            ),
        };

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("SIMP Particles DEM bind group"),
            layout: &bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: particle_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: forces_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: grid_entries_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: state_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: params_buffer.as_entire_binding(),
                },
            ],
        });

        Self {
            device: device.clone(),
            queue: queue.clone(),
            pipelines,
            bind_group,
            particle_buffer,
            forces_buffer,
            grid_entries_buffer,
            state_buffer,
            params_buffer,
            params,
            particle_count,
            table_size,
            steps: 0,
        }
    }

    /// Storage buffer containing `array<Particle>`; also usable as a read-only vertex input.
    pub fn particle_buffer(&self) -> &wgpu::Buffer {
        &self.particle_buffer
    }

    pub fn particle_count(&self) -> usize {
        self.particle_count
    }

    pub fn steps(&self) -> u64 {
        self.steps
    }

    pub fn gravity(&self) -> [f32; 3] {
        [
            self.params.gravity_dt[0],
            self.params.gravity_dt[1],
            self.params.gravity_dt[2],
        ]
    }

    pub fn set_gravity(&mut self, gravity: [f32; 3]) {
        assert!(
            gravity.iter().all(|component| component.is_finite()),
            "gravity must be finite"
        );
        self.params.gravity_dt[0..3].copy_from_slice(&gravity);
        self.queue
            .write_buffer(&self.params_buffer, 0, bytemuck::bytes_of(&self.params));
    }

    /// Enqueues all compute dispatches for one DEM step. The CPU never waits for the GPU.
    pub fn step(&mut self, dt: f32) {
        assert!(
            dt.is_finite() && dt > 0.0,
            "the DEM time step must be finite and positive"
        );
        self.params.gravity_dt[3] = dt;
        self.queue
            .write_buffer(&self.params_buffer, 0, bytemuck::bytes_of(&self.params));

        let particle_groups = self.particle_count.div_ceil(WORKGROUP_SIZE as usize) as u32;
        let table_groups = self.table_size.div_ceil(WORKGROUP_SIZE as usize) as u32;
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("SIMP Particles DEM step encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("SIMP Particles DEM step"),
                timestamp_writes: None,
            });
            pass.set_bind_group(0, &self.bind_group, &[]);

            pass.set_pipeline(&self.pipelines.clear_grid);
            pass.dispatch_workgroups(table_groups, 1, 1);
            pass.set_pipeline(&self.pipelines.build_grid);
            pass.dispatch_workgroups(particle_groups, 1, 1);
            pass.set_pipeline(&self.pipelines.wake_sleepers);
            pass.dispatch_workgroups(particle_groups, 1, 1);
            pass.set_pipeline(&self.pipelines.compute_forces);
            pass.dispatch_workgroups(particle_groups, 1, 1);
            pass.set_pipeline(&self.pipelines.integrate_velocities);
            pass.dispatch_workgroups(particle_groups, 1, 1);

            for _ in 0..FRICTION_PASSES {
                pass.set_pipeline(&self.pipelines.friction_pass);
                pass.dispatch_workgroups(particle_groups, 1, 1);
                pass.set_pipeline(&self.pipelines.apply_friction);
                pass.dispatch_workgroups(particle_groups, 1, 1);
            }

            pass.set_pipeline(&self.pipelines.integrate_positions);
            pass.dispatch_workgroups(particle_groups, 1, 1);
        }
        self.queue.submit(Some(encoder.finish()));
        self.steps += 1;
    }

    /// Copies the particle buffer back to the CPU and waits for the copy to finish.
    ///
    /// Intended for tests, diagnostics and benchmarks; the render path never calls it.
    pub fn read_particles(&mut self) -> Vec<Particle> {
        read_buffer(
            &self.device,
            &self.queue,
            &self.particle_buffer,
            self.particle_count * size_of::<Particle>(),
        )
    }

    /// Reads the sleep flags as `0` (awake) or `1` (asleep).
    pub fn read_sleep_flags(&mut self) -> Vec<u32> {
        let state: Vec<u32> = read_buffer(
            &self.device,
            &self.queue,
            &self.state_buffer,
            (self.table_size + self.particle_count * 2) * size_of::<u32>(),
        );
        state[self.table_size..self.table_size + self.particle_count].to_vec()
    }

    /// Number of frozen particles after the last submitted step.
    pub fn sleeping_count(&mut self) -> usize {
        self.read_sleep_flags()
            .into_iter()
            .filter(|flag| *flag != 0)
            .count()
    }

    /// Number of awake particles that had at least one contact on the last step.
    pub fn contacted_particle_count(&mut self) -> usize {
        let records: Vec<[f32; 8]> = read_buffer(
            &self.device,
            &self.queue,
            &self.forces_buffer,
            self.particle_count * size_of::<[f32; 8]>(),
        );
        records.iter().filter(|record| record[3] > 0.5).count()
    }

    /// Accesses the internal buffers by role for debug validation.
    #[doc(hidden)]
    pub fn buffer_sizes(&self) -> [u64; 5] {
        [
            self.forces_buffer.size(),
            self.grid_entries_buffer.size(),
            self.state_buffer.size(),
            self.params_buffer.size(),
            self.particle_buffer.size(),
        ]
    }
}

fn gpu_collider(collider: &ParticleCollider) -> GpuCollider {
    match *collider {
        ParticleCollider::Plane(plane) => {
            let normal = plane.normal();
            GpuCollider {
                kind: 0,
                primary: [normal[0], normal[1], normal[2], 0.0],
                shape: [plane.offset(), 0.0, 0.0, 0.0],
                ..GpuCollider::zeroed()
            }
        }
        ParticleCollider::Sphere { center, radius } => GpuCollider {
            kind: 1,
            primary: [center[0], center[1], center[2], 0.0],
            shape: [radius, 0.0, 0.0, 0.0],
            ..GpuCollider::zeroed()
        },
        ParticleCollider::Aabb {
            center,
            half_extents,
        } => GpuCollider {
            kind: 2,
            primary: [center[0], center[1], center[2], 0.0],
            shape: [half_extents[0], half_extents[1], half_extents[2], 0.0],
            ..GpuCollider::zeroed()
        },
        ParticleCollider::Obb(obb) => {
            let center = obb.center();
            let half_extents = obb.half_extents();
            let orientation = obb.orientation();
            GpuCollider {
                kind: 3,
                primary: [center[0], center[1], center[2], 0.0],
                shape: [half_extents[0], half_extents[1], half_extents[2], 0.0],
                frame: orientation,
                ..GpuCollider::zeroed()
            }
        }
    }
}

fn zero_buffer(
    device: &wgpu::Device,
    label: &str,
    size: usize,
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size.max(4) as u64,
        usage,
        mapped_at_creation: false,
    })
}

fn storage_layout_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn uniform_layout_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: NonZeroU64::new(size_of::<GpuParams>() as u64),
        },
        count: None,
    }
}

fn read_buffer<T: Pod>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    source: &wgpu::Buffer,
    byte_count: usize,
) -> Vec<T> {
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Particle readback staging buffer"),
        size: byte_count.max(4) as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("Particle readback copy"),
    });
    encoder.copy_buffer_to_buffer(source, 0, &staging, 0, byte_count as u64);
    queue.submit(Some(encoder.finish()));

    let slice = staging.slice(..);
    let (sender, receiver) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = sender.send(result);
    });
    device
        .poll(wgpu::PollType::Wait)
        .expect("failed to wait for particle readback");
    receiver
        .recv()
        .expect("particle readback callback was dropped")
        .expect("failed to map particle readback buffer");

    let mapped = slice.get_mapped_range();
    let result = bytemuck::cast_slice(&mapped)[..byte_count / size_of::<T>()].to_vec();
    drop(mapped);
    staging.unmap();
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::collision::tray_colliders;
    use crate::world::ParticleWorld;
    use crate::{pour_pile, DEFAULT_STEP_SECONDS};

    fn test_device() -> Option<(wgpu::Device, wgpu::Queue)> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::from_env_or_default());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: None,
        }))
        .ok()?;
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("SIMP Particles unit-test device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::downlevel_defaults().using_resolution(adapter.limits()),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        }))
        .ok()
    }

    #[test]
    fn gpu_normal_collision_matches_the_cpu_reference() {
        let Some((device, queue)) = test_device() else {
            eprintln!("no compute adapter; skipping GPU parity test");
            return;
        };
        let material = ParticleMaterial::default();
        let initial = vec![
            Particle::new([-0.06, 0.0, 0.0], [0.4, 0.0, 0.0], 0.05, 1.0),
            Particle::new([0.06, 0.0, 0.0], [-0.4, 0.0, 0.0], 0.05, 1.0),
        ];
        let mut cpu = ParticleWorld::new(initial.clone(), material, Vec::new());
        cpu.solver_mut().set_gravity([0.0; 3]);
        let mut gpu = GpuParticleWorld::new(&device, &queue, &initial, &material, &[]);
        gpu.set_gravity([0.0; 3]);
        for _ in 0..160 {
            cpu.step(DEFAULT_STEP_SECONDS);
            gpu.step(DEFAULT_STEP_SECONDS);
        }

        let gpu_particles = gpu.read_particles();
        for (cpu_particle, gpu_particle) in cpu.particles().iter().zip(&gpu_particles) {
            for axis in 0..3 {
                assert!(
                    (cpu_particle.position[axis] - gpu_particle.position[axis]).abs() < 2.0e-3,
                    "position mismatch on axis {axis}: CPU {:?}, GPU {:?}",
                    cpu_particle.position,
                    gpu_particle.position
                );
                assert!(
                    (cpu_particle.velocity[axis] - gpu_particle.velocity[axis]).abs() < 2.0e-2,
                    "velocity mismatch on axis {axis}: CPU {:?}, GPU {:?}",
                    cpu_particle.velocity,
                    gpu_particle.velocity
                );
            }
        }
        assert!(gpu_particles[0].position[0] < gpu_particles[1].position[0]);
        assert!(gpu_particles[0].velocity[0] < 0.0);
        assert!(gpu_particles[1].velocity[0] > 0.0);
    }

    #[test]
    fn gpu_tray_pile_settles_and_goes_to_sleep() {
        let Some((device, queue)) = test_device() else {
            eprintln!("no compute adapter; skipping GPU pile test");
            return;
        };
        let material = ParticleMaterial::default();
        let particles = pour_pile(128, 0.065, &material, 0.0);
        let colliders = tray_colliders([-1.3, 0.0, -1.3], [1.3, 20.0, 1.3]);
        let mut gpu = GpuParticleWorld::new(&device, &queue, &particles, &material, &colliders);
        let steps = (4.0 / DEFAULT_STEP_SECONDS).round() as u32;
        for _ in 0..steps {
            gpu.step(DEFAULT_STEP_SECONDS);
        }
        let states = gpu.read_particles();
        let asleep = gpu.sleeping_count();
        let max_speed = states.iter().map(Particle::speed).fold(0.0_f32, f32::max);
        assert!(states.iter().all(|particle| {
            particle.position.iter().all(|value| value.is_finite())
                && particle.velocity.iter().all(|value| value.is_finite())
        }));
        assert!(states.iter().all(|particle| particle.position[1] > 0.04));
        assert!(asleep >= 120, "only {asleep} of 128 particles slept");
        assert!(max_speed < 0.2, "pile is still moving: vmax={max_speed}");
    }

    #[test]
    fn gpu_static_oriented_box_matches_the_cpu_contact() {
        let Some((device, queue)) = test_device() else {
            eprintln!("no compute adapter; skipping GPU oriented-box test");
            return;
        };
        let material = ParticleMaterial::default();
        let angle: f32 = 30.0_f32.to_radians();
        let rotation = [0.0, 0.0, (angle * 0.5).sin(), (angle * 0.5).cos()];
        let collider = crate::collision::ParticleCollider::obb([0.0; 3], [2.0, 0.1, 2.0], rotation);
        let local_center = crate::math::rotate_vector(rotation, [0.0, 0.14, 0.0]);
        let initial = vec![Particle::from_material(local_center, 0.05, &material)];
        let mut cpu = ParticleWorld::new(initial.clone(), material, vec![collider]);
        let mut gpu = GpuParticleWorld::new(&device, &queue, &initial, &material, &[collider]);
        for _ in 0..120 {
            cpu.step(DEFAULT_STEP_SECONDS);
            gpu.step(DEFAULT_STEP_SECONDS);
        }

        let gpu_particles = gpu.read_particles();
        let cpu_particle = cpu.particles()[0];
        let gpu_particle = gpu_particles[0];
        for axis in 0..3 {
            assert!(
                (cpu_particle.position[axis] - gpu_particle.position[axis]).abs() < 2.0e-3,
                "position mismatch on axis {axis}: CPU {:?}, GPU {:?}",
                cpu_particle.position,
                gpu_particle.position
            );
        }
        assert!(
            gpu_particle.position[0] < local_center[0] - 0.02,
            "the GPU particle did not slide down the oriented box"
        );
    }

    #[test]
    #[ignore = "large GPU regression; run with --release --features gpu -- --ignored"]
    fn gpu_large_open_floor_pile_sleeps() {
        let Some((device, queue)) = test_device() else {
            eprintln!("no compute adapter; skipping large GPU pile test");
            return;
        };
        let material = ParticleMaterial::default();
        let initial = pour_pile(3_072, 0.065, &material, 0.0);
        let mut gpu =
            GpuParticleWorld::new(&device, &queue, &initial, &material, &[crate::ground(0.0)]);
        let steps = (6.0 / DEFAULT_STEP_SECONDS).round() as u32;
        for _ in 0..steps {
            gpu.step(DEFAULT_STEP_SECONDS);
        }
        let states = gpu.read_particles();
        assert_eq!(gpu.sleeping_count(), 3_072);
        assert!(states.iter().all(|particle| particle.speed() == 0.0));
        assert!(states.iter().all(|particle| particle.position[1] > 0.05));
        let max_y = states
            .iter()
            .map(|particle| particle.position[1])
            .fold(0.0_f32, f32::max);
        assert!(max_y > 0.8, "the GPU heap collapsed flat");
    }
}
