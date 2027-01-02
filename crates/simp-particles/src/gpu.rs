//! wgpu compute backend for the clump-grain DEM solver with spherical contact proxies.
//!
//! One step is a chain of dispatches on the `particles` storage buffer: rebuild the spatial
//! hash grid, wake sleeping neighbours, accumulate normal forces, integrate velocities, run
//! several Jacobi friction relaxations and finally integrate positions. The buffer can be
//! bound directly as read-only storage by a vertex shader, so no per-frame CPU readback or
//! instance upload is needed for rendering.

use crate::bond::{bond_links, Bond, MAX_BONDS_PER_PARTICLE};
use crate::collision::{ParticleCollider, ParticleContactBody};
use crate::material::ParticleMaterial;
use crate::particle::Particle;
use crate::solver::{
    ParticleBodyImpulse, DEFAULT_SLEEP_SPEED, DEFAULT_SLEEP_TIME, STANDARD_GRAVITY,
};
use bytemuck::{Pod, Zeroable};
use std::mem::size_of;
use std::num::NonZeroU64;
use wgpu::util::DeviceExt;

const WORKGROUP_SIZE: u32 = 64;
const FRICTION_PASSES: u32 = 4;
const FRICTION_RELAXATION: f32 = 0.5;
/// Static colliders are passed inline in the uniform block on the GPU path.
pub const MAX_GPU_COLLIDERS: usize = 8;
/// Moving and dynamic contact bodies passed inline in the uniform block on the GPU path.
pub const MAX_GPU_BODIES: usize = 8;
/// Per-body atomic words in the shared state buffer. See `body_state_offset`.
const BODY_STATE_WORDS: usize = 16;
const BODY_NORMAL_LINEAR: usize = 0;
const BODY_NORMAL_ANGULAR: usize = 3;
const BODY_FRICTION_LINEAR: usize = 6;
const BODY_FRICTION_ANGULAR: usize = 9;
const BODY_CONTACT_COUNT: usize = 12;
/// Fixed-point scale for atomically accumulated body impulses. This keeps the GPU
/// accumulation deterministic (integer atomics commute) and avoids float CAS contention.
/// Must match `BODY_IMPULSE_SCALE` in `dem.wgsl`.
const BODY_IMPULSE_SCALE: f32 = 16_384.0;

/// Compute bind groups bind particles, force records, the hash grid, shared atomic state,
/// bond rest data and the parameter uniform. That is five storage buffers per stage, one
/// above wgpu's `downlevel_defaults` value of four.
pub const REQUIRED_STORAGE_BUFFERS_PER_SHADER_STAGE: u32 = 5;

/// Device limits for the DEM compute path: `downlevel_defaults` with the five storage
/// buffers needed by the bond-extended bind group. Resolution limits follow the adapter.
pub fn compute_device_limits(adapter: &wgpu::Adapter) -> wgpu::Limits {
    let mut limits = wgpu::Limits::downlevel_defaults().using_resolution(adapter.limits());
    limits.max_storage_buffers_per_shader_stage = limits
        .max_storage_buffers_per_shader_stage
        .max(REQUIRED_STORAGE_BUFFERS_PER_SHADER_STAGE);
    limits
}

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
struct GpuBody {
    collider: GpuCollider,
    // xyz = centre of mass, w = inverse mass (zero for static or kinematic bodies).
    center_of_mass: [f32; 4],
    linear_velocity: [f32; 4],
    angular_velocity: [f32; 4],
    // Column-major world-space inverse inertia tensor around the centre of mass.
    inverse_inertia_x: [f32; 4],
    inverse_inertia_y: [f32; 4],
    inverse_inertia_z: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct GpuParams {
    gravity_dt: [f32; 4],
    grid: [f32; 4],
    counts: [u32; 4],
    material: [f32; 4],
    sleep: [f32; 4],
    material_extra: [f32; 4],
    colliders: [GpuCollider; MAX_GPU_COLLIDERS],
    bodies: [GpuBody; MAX_GPU_BODIES],
    /// Young's modulus, tensile strength, compressive strength and shear strength of bonds.
    bond_material: [f32; 4],
    /// `x` is the number of bonds; the remaining words are reserved.
    bonds: [u32; 4],
}

const _: () = {
    assert!(size_of::<GridEntry>() == 16);
    assert!(size_of::<GpuCollider>() == 64);
    assert!(size_of::<GpuBody>() == 160);
    assert!(std::mem::offset_of!(GpuParams, colliders) == 96);
    assert!(std::mem::offset_of!(GpuParams, bodies) == 608);
    assert!(std::mem::offset_of!(GpuParams, bond_material) == 1_888);
    assert!(std::mem::offset_of!(GpuParams, bonds) == 1_904);
    assert!(size_of::<GpuParams>() == 1_920);
};

struct GpuPipelines {
    emit_grains: wgpu::ComputePipeline,
    clear_grid: wgpu::ComputePipeline,
    clear_body_state: wgpu::ComputePipeline,
    build_grid: wgpu::ComputePipeline,
    wake_sleepers: wgpu::ComputePipeline,
    wake_bonded_clusters: wgpu::ComputePipeline,
    compute_forces: wgpu::ComputePipeline,
    integrate_velocities: wgpu::ComputePipeline,
    friction_pass: wgpu::ComputePipeline,
    apply_friction: wgpu::ComputePipeline,
    integrate_positions: wgpu::ComputePipeline,
    bond_forces: wgpu::ComputePipeline,
    bond_sleep: wgpu::ComputePipeline,
    retire_bonds: wgpu::ComputePipeline,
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
    bond_buffer: wgpu::Buffer,
    params: GpuParams,
    particle_count: usize,
    bond_count: usize,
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
        Self::new_with_bonds(device, queue, particles, &[], material, colliders)
    }

    /// Uploads particles together with an intact cohesive bond network.
    ///
    /// Bonds are static rest data in their own storage buffer; intact/broken flags and the
    /// fixed adjacency list live at the end of the shared atomic state buffer. The rest
    /// geometry uses the same [`Bond`] layout as the CPU solver and the same WGSL beam law.
    pub fn new_with_bonds(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        particles: &[Particle],
        bonds: &[Bond],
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
        let bond_count = bonds.len();
        let bond_count_u32 = u32::try_from(bond_count).expect("bond count must fit in u32");
        let links = bond_links(particle_count, bonds);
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
            counts: [particle_count_u32, table_size_u32, collider_count, 0],
            material: [
                material.stiffness,
                material.static_friction,
                material.dynamic_friction,
                damping_ratio,
            ],
            sleep: [
                DEFAULT_SLEEP_SPEED,
                DEFAULT_SLEEP_TIME,
                DEFAULT_SLEEP_SPEED * 2.0,
                FRICTION_RELAXATION,
            ],
            material_extra: [
                material.cohesion,
                material.rolling_resistance,
                material.linear_drag,
                material.bond_damping,
            ],
            colliders: {
                let mut inline = [GpuCollider::zeroed(); MAX_GPU_COLLIDERS];
                for (destination, collider) in inline.iter_mut().zip(colliders) {
                    *destination = gpu_collider(collider);
                }
                inline
            },
            bodies: [GpuBody::zeroed(); MAX_GPU_BODIES],
            bond_material: [
                material.bond_modulus,
                material.bond_tensile_strength,
                material.bond_compressive_strength,
                material.bond_shear_strength,
            ],
            bonds: [bond_count_u32, 0, 0, 0],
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
            particle_count * size_of::<[f32; 12]>(),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        );
        let grid_entries_buffer = zero_buffer(
            device,
            "Spatial hash entries",
            particle_count * size_of::<GridEntry>(),
            wgpu::BufferUsages::STORAGE,
        );
        // Heads + sleep flags + sleep timers + per-body impulse accumulators + bond
        // alive/break flags + the fixed per-particle bond link table + the contact cache and
        // the bond-wake signal share one atomic buffer.
        let bond_active_offset =
            table_size + particle_count * 2 + MAX_GPU_BODIES * BODY_STATE_WORDS;
        let bond_link_offset = bond_active_offset + bond_count;
        // 32 cached contacts plus a count per grain; overflow uses the full hash search.
        let state_words = bond_link_offset + particle_count * (MAX_BONDS_PER_PARTICLE + 33) + 1;
        let mut state_data = vec![0_u32; state_words];
        state_data[..table_size].fill(u32::MAX);
        state_data[bond_active_offset..bond_link_offset].fill(1);
        state_data[bond_link_offset..bond_link_offset + links.len()].copy_from_slice(&links);
        let state_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Particle atomic state buffer"),
            contents: bytemuck::cast_slice(&state_data),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        });
        let params_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Particle solver parameters"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let bond_buffer = if bonds.is_empty() {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Particle bond rest buffer"),
                contents: bytemuck::bytes_of(&Bond::zeroed()),
                usage: wgpu::BufferUsages::STORAGE,
            })
        } else {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Particle bond rest buffer"),
                contents: bytemuck::cast_slice(bonds),
                usage: wgpu::BufferUsages::STORAGE,
            })
        };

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
                storage_layout_entry(5, true),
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
            emit_grains: make_pipeline("SIMP deposit fresh grains", "emit_grains"),
            clear_grid: make_pipeline("SIMP clear spatial hash", "clear_grid"),
            clear_body_state: make_pipeline("SIMP clear body impulses", "clear_body_state"),
            build_grid: make_pipeline("SIMP build spatial hash", "build_grid"),
            wake_sleepers: make_pipeline("SIMP wake particles", "wake_sleepers"),
            wake_bonded_clusters: make_pipeline(
                "SIMP wake bonded clusters",
                "wake_bonded_clusters",
            ),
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
            bond_forces: make_pipeline("SIMP DEM cohesive bond forces", "bond_forces"),
            bond_sleep: make_pipeline("SIMP DEM bonded grain sleep", "bond_sleep"),
            retire_bonds: make_pipeline("SIMP DEM retire broken bonds", "retire_bonds"),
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
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: bond_buffer.as_entire_binding(),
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
            bond_buffer,
            params,
            particle_count,
            bond_count,
            table_size,
            steps: 0,
        }
    }

    /// Storage buffer containing `array<Particle>`; also usable as a read-only vertex input.
    pub fn particle_buffer(&self) -> &wgpu::Buffer {
        &self.particle_buffer
    }

    /// Read-only storage buffer containing the uploaded `array<Bond>` rest geometry.
    pub fn bond_buffer(&self) -> &wgpu::Buffer {
        &self.bond_buffer
    }

    /// Marks stationary reserve slots in a freshly constructed world as asleep.
    pub fn park_particles(&mut self) {
        self.queue.write_buffer(
            &self.state_buffer,
            (self.table_size * 4) as u64,
            bytemuck::cast_slice(&vec![1u32; self.particle_count]),
        );
    }
    /// Releases an unused contiguous packet above the settled bed, entirely on GPU.
    /// Existing slots and bonds retain their state. The supplied height is clearance.
    pub fn release_particles(&mut self, first: usize, grains: &[Particle]) {
        if grains.is_empty() {
            return;
        }
        assert!(grains.iter().all(|p| p.mass.is_finite()
            && p.mass > 0.0
            && p.radius.is_finite()
            && p.radius > 0.0
            && p.radius * 2.0 <= self.params.grid[0]
            && p.position.iter().chain(&p.velocity).all(|v| v.is_finite())));
        assert!(first + grains.len() <= self.particle_count);
        self.queue.write_buffer(
            &self.particle_buffer,
            (first * size_of::<Particle>()) as u64,
            bytemuck::cast_slice(grains),
        );
        self.params.bonds[1] = first as u32;
        self.params.bonds[2] = grains.len() as u32;
        self.queue
            .write_buffer(&self.params_buffer, 0, bytemuck::bytes_of(&self.params));
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&self.pipelines.emit_grains);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        self.queue.submit(Some(encoder.finish()));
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

    /// Number of moving or dynamic contact bodies used by the next step.
    pub fn body_count(&self) -> usize {
        self.params.counts[3] as usize
    }

    /// Replaces the moving or dynamic contact bodies without stepping the simulation.
    ///
    /// Call this every step when body poses or velocities change, then call [`Self::step`].
    /// Bodies are uploaded inline with the other solver parameters, so the CPU does not wait
    /// for the GPU. Up to [`MAX_GPU_BODIES`] bodies are supported; the CPU path is not limited.
    pub fn set_bodies(&mut self, bodies: &[ParticleContactBody]) {
        assert!(
            bodies.len() <= MAX_GPU_BODIES,
            "the GPU particle path supports at most {MAX_GPU_BODIES} contact bodies"
        );
        for body in bodies {
            assert!(
                body.center_of_mass
                    .iter()
                    .chain(body.linear_velocity.iter())
                    .chain(body.angular_velocity.iter())
                    .chain(body.inverse_inertia.iter().flatten())
                    .all(|value| value.is_finite())
                    && body.inverse_mass.is_finite()
                    && body.inverse_mass >= 0.0,
                "GPU contact body state must be finite with a non-negative inverse mass"
            );
        }
        self.params.counts[3] =
            u32::try_from(bodies.len()).expect("contact body count must fit in u32");
        self.params.bodies = [GpuBody::zeroed(); MAX_GPU_BODIES];
        for (destination, body) in self.params.bodies.iter_mut().zip(bodies) {
            *destination = gpu_body(body);
        }
        self.queue
            .write_buffer(&self.params_buffer, 0, bytemuck::bytes_of(&self.params));
    }

    /// Removes all moving or dynamic contact bodies.
    pub fn clear_bodies(&mut self) {
        self.set_bodies(&[]);
    }

    /// Uploads `bodies` and enqueues all compute dispatches for one DEM step.
    ///
    /// Body reactions are accumulated on the GPU and are available through
    /// [`Self::read_body_impulses`] after the step. Read them when the bodies belong to a
    /// dynamic rigid-body world that must receive the equal-and-opposite impulses.
    pub fn step_with_bodies(&mut self, bodies: &[ParticleContactBody], dt: f32) {
        self.set_bodies(bodies);
        self.step(dt);
    }

    /// Enqueues all compute dispatches for one DEM step. The CPU never waits for the GPU.
    pub fn step(&mut self, dt: f32) {
        self.step_many(dt, 1);
    }

    /// Enqueues fixed substeps in one submission, preserving all per-step barriers.
    /// Bodies and parameters stay constant throughout the batch. Reaction readback
    /// reports the final substep, just as after repeated calls to step.
    pub fn step_many(&mut self, dt: f32, steps: u32) {
        if steps == 0 {
            return;
        }
        assert!(
            dt.is_finite() && dt > 0.0,
            "the DEM time step must be finite and positive"
        );
        self.params.gravity_dt[3] = dt;
        self.queue
            .write_buffer(&self.params_buffer, 0, bytemuck::bytes_of(&self.params));

        let particle_groups = self.particle_count.div_ceil(WORKGROUP_SIZE as usize) as u32;
        let table_groups = self.table_size.div_ceil(WORKGROUP_SIZE as usize) as u32;
        let bond_groups = self.bond_count.div_ceil(WORKGROUP_SIZE as usize) as u32;
        let body_state_groups =
            (MAX_GPU_BODIES * BODY_STATE_WORDS).div_ceil(WORKGROUP_SIZE as usize) as u32;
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

            for _ in 0..steps {
                pass.set_pipeline(&self.pipelines.clear_grid);
                pass.dispatch_workgroups(table_groups, 1, 1);
                if self.body_count() > 0 {
                    pass.set_pipeline(&self.pipelines.clear_body_state);
                    pass.dispatch_workgroups(body_state_groups, 1, 1);
                }
                pass.set_pipeline(&self.pipelines.build_grid);
                pass.dispatch_workgroups(particle_groups, 1, 1);
                pass.set_pipeline(&self.pipelines.wake_sleepers);
                pass.dispatch_workgroups(particle_groups, 1, 1);
                if self.bond_count > 0 {
                    pass.set_pipeline(&self.pipelines.wake_bonded_clusters);
                    pass.dispatch_workgroups(1, 1, 1);
                }
                pass.set_pipeline(&self.pipelines.compute_forces);
                pass.dispatch_workgroups(particle_groups, 1, 1);
                if self.bond_count > 0 {
                    pass.set_pipeline(&self.pipelines.bond_forces);
                    pass.dispatch_workgroups(particle_groups, 1, 1);
                }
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
                if self.bond_count > 0 {
                    pass.set_pipeline(&self.pipelines.bond_sleep);
                    pass.dispatch_workgroups(particle_groups, 1, 1);
                    pass.set_pipeline(&self.pipelines.retire_bonds);
                    pass.dispatch_workgroups(bond_groups, 1, 1);
                }
            }
        }
        self.queue.submit(Some(encoder.finish()));
        self.steps += u64::from(steps);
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

    /// Number of cohesive bonds uploaded with this world.
    pub fn bond_count(&self) -> usize {
        self.bond_count
    }

    fn bond_active_word_offset(&self) -> usize {
        self.table_size + self.particle_count * 2 + MAX_GPU_BODIES * BODY_STATE_WORDS
    }

    /// Reads the atomic bond flags. Bit 0 is "intact"; bit 1 is "failed this step, to be
    /// retired at the end of the step".
    pub fn read_bond_flags(&mut self) -> Vec<u32> {
        if self.bond_count == 0 {
            return Vec::new();
        }
        read_buffer_range(
            &self.device,
            &self.queue,
            &self.state_buffer,
            self.bond_active_word_offset() * size_of::<u32>(),
            self.bond_count * size_of::<u32>(),
        )
    }

    /// Number of bonds that are still intact after the last submitted step.
    pub fn active_bond_count(&mut self) -> usize {
        self.read_bond_flags()
            .into_iter()
            .filter(|flag| flag & 1 != 0)
            .count()
    }

    /// Number of bonds that have failed since the world was created.
    pub fn broken_bond_count(&mut self) -> usize {
        self.bond_count - self.active_bond_count()
    }

    /// Copies the last step's equal-and-opposite impulses for the uploaded contact bodies.
    ///
    /// The slice is aligned with the `bodies` argument passed to the last
    /// [`Self::step_with_bodies`] or [`Self::set_bodies`]. Reading waits for the GPU copy to
    /// finish, so the interactive render loop does not call it; it is intended for a rigid
    /// body world that needs the reaction and for tests and benchmarks.
    pub fn read_body_impulses(&mut self) -> Vec<ParticleBodyImpulse> {
        let count = self.body_count();
        if count == 0 {
            return Vec::new();
        }
        let first_word = self.table_size + self.particle_count * 2;
        let words: Vec<u32> = read_buffer_range(
            &self.device,
            &self.queue,
            &self.state_buffer,
            first_word * size_of::<u32>(),
            count * BODY_STATE_WORDS * size_of::<u32>(),
        );
        words
            .chunks_exact(BODY_STATE_WORDS)
            .map(|words| {
                let linear_axis = |axis: usize| {
                    (words[BODY_NORMAL_LINEAR + axis] as i32
                        + words[BODY_FRICTION_LINEAR + axis] as i32) as f32
                        / BODY_IMPULSE_SCALE
                };
                let angular_axis = |axis: usize| {
                    (words[BODY_NORMAL_ANGULAR + axis] as i32
                        + words[BODY_FRICTION_ANGULAR + axis] as i32) as f32
                        / BODY_IMPULSE_SCALE
                };
                ParticleBodyImpulse {
                    linear: [linear_axis(0), linear_axis(1), linear_axis(2)],
                    angular: [angular_axis(0), angular_axis(1), angular_axis(2)],
                    contact_count: words[BODY_CONTACT_COUNT],
                }
            })
            .collect()
    }

    /// Number of awake particles that had at least one contact on the last step.
    pub fn contacted_particle_count(&mut self) -> usize {
        let records: Vec<[f32; 12]> = read_buffer(
            &self.device,
            &self.queue,
            &self.forces_buffer,
            self.particle_count * size_of::<[f32; 12]>(),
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

fn gpu_body(body: &ParticleContactBody) -> GpuBody {
    GpuBody {
        collider: gpu_collider(&body.collider),
        center_of_mass: [
            body.center_of_mass[0],
            body.center_of_mass[1],
            body.center_of_mass[2],
            body.inverse_mass,
        ],
        linear_velocity: [
            body.linear_velocity[0],
            body.linear_velocity[1],
            body.linear_velocity[2],
            0.0,
        ],
        angular_velocity: [
            body.angular_velocity[0],
            body.angular_velocity[1],
            body.angular_velocity[2],
            0.0,
        ],
        // The CPU matrix is column-major: matrix[column][row].
        inverse_inertia_x: [
            body.inverse_inertia[0][0],
            body.inverse_inertia[0][1],
            body.inverse_inertia[0][2],
            0.0,
        ],
        inverse_inertia_y: [
            body.inverse_inertia[1][0],
            body.inverse_inertia[1][1],
            body.inverse_inertia[1][2],
            0.0,
        ],
        inverse_inertia_z: [
            body.inverse_inertia[2][0],
            body.inverse_inertia[2][1],
            body.inverse_inertia[2][2],
            0.0,
        ],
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
    read_buffer_range(device, queue, source, 0, byte_count)
}

fn read_buffer_range<T: Pod>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    source: &wgpu::Buffer,
    source_offset: usize,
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
    encoder.copy_buffer_to_buffer(source, source_offset as u64, &staging, 0, byte_count as u64);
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

/// Policy shared by every GPU test in the workspace.
///
/// A missing adapter is tolerated by default for headless CPU-only runs. Setting
/// `SIMP_REQUIRE_GPU=1` turns that silent skip into a test failure so a verification run
/// cannot pass without exercising the GPU path.
#[doc(hidden)]
pub mod test_support {
    /// Environment variable that upgrades a missing-GPU skip into a failure.
    pub const REQUIRE_GPU_ENV: &str = "SIMP_REQUIRE_GPU";

    /// Parses the value of [`REQUIRE_GPU_ENV`].
    pub fn parse_require_gpu(value: Option<&str>) -> bool {
        matches!(
            value.map(str::trim),
            Some("1" | "true" | "TRUE" | "yes" | "YES" | "on" | "ON")
        )
    }

    /// Returns whether the current process requires a working GPU.
    pub fn gpu_required() -> bool {
        parse_require_gpu(std::env::var(REQUIRE_GPU_ENV).ok().as_deref())
    }

    /// Reports an unavailable GPU test. Panics when `SIMP_REQUIRE_GPU=1` is set.
    pub fn allow_skip(label: &str, reason: &str) {
        if gpu_required() {
            panic!("{label} requires a GPU, but {reason} while {REQUIRE_GPU_ENV}=1 is set");
        }
        eprintln!(
            "skipping {label}: {reason}; set {REQUIRE_GPU_ENV}=1 to make this failure instead"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::collision::tray_colliders;
    use crate::world::ParticleWorld;
    use crate::{pour_pile, DEFAULT_STEP_SECONDS};

    fn test_device(label: &str) -> Option<(wgpu::Device, wgpu::Queue)> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::from_env_or_default());
        let Some(adapter) =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                compatible_surface: None,
            }))
            .ok()
        else {
            crate::gpu::test_support::allow_skip(label, "no compute adapter");
            return None;
        };
        let Some(device) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("SIMP Particles unit-test device"),
            required_features: wgpu::Features::empty(),
            required_limits: compute_device_limits(&adapter),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        }))
        .ok() else {
            crate::gpu::test_support::allow_skip(label, "no compute device");
            return None;
        };
        Some(device)
    }

    fn apply_test_body_impulse(body: &mut ParticleContactBody, impulse: ParticleBodyImpulse) {
        for axis in 0..3 {
            body.linear_velocity[axis] += impulse.linear[axis] * body.inverse_mass;
        }
        let angular = crate::math::matrix_vec(body.inverse_inertia, impulse.angular);
        for axis in 0..3 {
            body.angular_velocity[axis] += angular[axis];
        }
    }

    #[test]
    fn gpu_requirement_policy_parses_explicit_values() {
        for value in ["1", "true", "TRUE", "yes", "YES", "on", "ON", " 1 "] {
            assert!(
                test_support::parse_require_gpu(Some(value)),
                "{value:?} must require a GPU"
            );
        }
        for value in [
            None,
            Some(""),
            Some("0"),
            Some("false"),
            Some("no"),
            Some("off"),
        ] {
            assert!(
                !test_support::parse_require_gpu(value),
                "{value:?} must allow a documented skip"
            );
        }
    }

    #[test]
    fn gpu_dense_contacts_dissipate_small_spin_without_jacobi_overshoot() {
        let Some((device, queue)) = test_device("GPU dense-contact spin test") else {
            return;
        };
        let material = ParticleMaterial {
            cohesion: 0.0,
            linear_drag: 0.0,
            ..ParticleMaterial::DRY_SOIL
        };
        let mut initial = vec![Particle::from_material([0.0; 3], 0.05, &material)];
        initial[0].angular_velocity = [0.0, 0.1, 0.0];
        let d = 0.099 / 2.0_f32.sqrt();
        for zero in 0..3 {
            for a in [-1.0, 1.0] {
                for b in [-1.0, 1.0] {
                    let mut position = [0.0; 3];
                    position[(zero + 1) % 3] = a * d;
                    position[(zero + 2) % 3] = b * d;
                    initial.push(Particle::from_material(position, 0.05, &material));
                }
            }
        }
        let spin_energy = |particles: &[Particle]| -> f32 {
            particles
                .iter()
                .map(|p| 0.5 * (0.4 * p.mass * p.radius * p.radius) * p.angular_speed().powi(2))
                .sum()
        };
        let before = spin_energy(&initial);
        let mut gpu = GpuParticleWorld::new(&device, &queue, &initial, &material, &[]);
        gpu.set_gravity([0.0; 3]);
        gpu.step(DEFAULT_STEP_SECONDS);
        let after = spin_energy(&gpu.read_particles());
        assert!(
            after <= before * 1.05 + 1.0e-8,
            "friction injected spin energy: {before} -> {after}"
        );
    }

    #[test]
    fn gpu_contact_cache_overflow_preserves_contacts_and_momentum() {
        let Some((device, queue)) = test_device("GPU contact-cache overflow test") else {
            return;
        };
        let material = ParticleMaterial {
            cohesion: 0.0,
            linear_drag: 0.0,
            ..ParticleMaterial::DRY_SOIL
        };
        // Deliberately overpacked line: each grain touches all 47 others, exceeding the cache.
        let initial: Vec<_> = (0..48)
            .map(|i| {
                let mut p = Particle::from_material([i as f32 * 0.001, 0.0, 0.0], 0.05, &material);
                p.velocity = [0.0, 0.0, if i % 2 == 0 { 0.1 } else { -0.1 }];
                p
            })
            .collect();
        let mut gpu = GpuParticleWorld::new(&device, &queue, &initial, &material, &[]);
        gpu.set_gravity([0.0; 3]);
        gpu.step(DEFAULT_STEP_SECONDS);
        let offset = gpu.bond_active_word_offset() + 48 * MAX_BONDS_PER_PARTICLE;
        let cache: Vec<u32> = read_buffer_range(
            &device,
            &queue,
            &gpu.state_buffer,
            offset * size_of::<u32>(),
            48 * 33 * size_of::<u32>(),
        );
        assert!(cache.chunks_exact(33).all(|c| c[0] == 47));
        let states = gpu.read_particles();
        for axis in 0..3 {
            let momentum: f32 = states.iter().map(|p| p.mass * p.velocity[axis]).sum();
            assert!(
                momentum.abs() < 0.02,
                "overflow lost pair reactions: {momentum}"
            );
        }
        assert!(states
            .iter()
            .all(|p| p.position.iter().chain(&p.velocity).all(|v| v.is_finite())));
    }

    #[test]
    fn gpu_normal_collision_matches_the_cpu_reference() {
        let Some((device, queue)) = test_device("GPU parity test") else {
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
        let Some((device, queue)) = test_device("GPU pile test") else {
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
        let Some((device, queue)) = test_device("GPU oriented-box test") else {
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
                (cpu_particle.position[axis] - gpu_particle.position[axis]).abs() < 3.0e-3,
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
    fn gpu_friction_drives_angular_velocity_like_the_cpu_reference() {
        let Some((device, queue)) = test_device("GPU spin test") else {
            return;
        };
        let material = ParticleMaterial {
            linear_drag: 0.0,
            cohesion: 0.0,
            ..ParticleMaterial::default()
        };
        let initial = vec![Particle::new(
            [0.0, 0.0495, 0.0],
            [1.2, 0.0, 0.0],
            0.05,
            1.0,
        )];
        let collider = crate::collision::ground(0.0);
        let mut cpu = ParticleWorld::new(initial.clone(), material, vec![collider]);
        let mut gpu = GpuParticleWorld::new(&device, &queue, &initial, &material, &[collider]);
        cpu.solver_mut().set_gravity([0.0; 3]);
        gpu.set_gravity([0.0; 3]);
        for _ in 0..30 {
            cpu.step(DEFAULT_STEP_SECONDS);
            gpu.step(DEFAULT_STEP_SECONDS);
        }
        let cpu_particle = cpu.particles()[0];
        let gpu_particle = gpu.read_particles()[0];
        let cpu_spin = cpu_particle.angular_velocity[2];
        let gpu_spin = gpu_particle.angular_velocity[2];
        assert!(
            cpu_spin < -0.1 && gpu_spin < -0.1,
            "friction did not spin both paths: CPU {cpu_spin}, GPU {gpu_spin}"
        );
        assert!(
            (cpu_spin - gpu_spin).abs() < 0.35,
            "angular velocity diverged too far: CPU {cpu_spin}, GPU {gpu_spin}"
        );
        for axis in 0..3 {
            assert!(
                (cpu_particle.position[axis] - gpu_particle.position[axis]).abs() < 3.0e-3,
                "position mismatch on axis {axis}: CPU {:?}, GPU {:?}",
                cpu_particle.position,
                gpu_particle.position
            );
        }
        let mut finite_cpu = cpu_particle
            .orientation
            .iter()
            .all(|value| value.is_finite());
        finite_cpu &= gpu_particle
            .orientation
            .iter()
            .all(|value| value.is_finite());
        assert!(finite_cpu, "friction produced a non-finite orientation");
    }

    #[test]
    fn gpu_moving_kinematic_body_matches_the_cpu_reference() {
        let Some((device, queue)) = test_device("GPU moving-body test") else {
            return;
        };
        let material = ParticleMaterial {
            static_friction: 0.0,
            dynamic_friction: 0.0,
            linear_drag: 0.0,
            ..ParticleMaterial::default()
        };
        let initial = vec![Particle::new([0.36, 0.0, 0.0], [0.0; 3], 0.05, 1.0)];
        let mut cpu = ParticleWorld::new(initial.clone(), material, Vec::new());
        cpu.solver_mut().set_gravity([0.0; 3]);
        let mut gpu = GpuParticleWorld::new(&device, &queue, &initial, &material, &[]);
        gpu.set_gravity([0.0; 3]);
        let dt = DEFAULT_STEP_SECONDS;
        for step in 1..=24 {
            // The game script advances the kinematic pose; the solver only sees the supplied
            // pose and material velocity.
            let collider = ParticleCollider::obb(
                [2.0 * step as f32 * dt, 0.0, 0.0],
                [0.3; 3],
                [0.0, 0.0, 0.0, 1.0],
            );
            let body = ParticleContactBody::kinematic(collider, [2.0, 0.0, 0.0], [0.0; 3]);
            cpu.step_with_bodies(&[body], dt);
            gpu.step_with_bodies(&[body], dt);
        }

        let cpu_particle = cpu.particles()[0];
        let gpu_particles = gpu.read_particles();
        let gpu_particle = gpu_particles[0];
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
        assert!(gpu_particle.velocity[0] > 0.1);
        assert!(gpu_particle.position[0] > 0.36);
        // The kinematic body has infinite mass, so its reported impulse on this final
        // contact-free step is zero.
        assert_eq!(
            gpu.read_body_impulses(),
            vec![ParticleBodyImpulse::default()]
        );
    }

    #[test]
    fn gpu_dynamic_body_impulses_match_the_cpu_reference() {
        let Some((device, queue)) = test_device("GPU dynamic-body test") else {
            return;
        };
        let material = ParticleMaterial {
            static_friction: 0.0,
            dynamic_friction: 0.0,
            linear_drag: 0.0,
            ..ParticleMaterial::default()
        };
        let collider = ParticleCollider::obb([0.0; 3], [0.2; 3], [0.0, 0.0, 0.0, 1.0]);
        let inverse_inertia = [[18.75, 0.0, 0.0], [0.0, 18.75, 0.0], [0.0, 0.0, 18.75]];
        let initial_body = ParticleContactBody::dynamic(
            collider,
            [0.0; 3],
            [0.0; 3],
            [0.0; 3],
            0.5,
            inverse_inertia,
        );
        let initial_particle = Particle::new([-0.27, 0.0, 0.0], [1.5, 0.0, 0.0], 0.05, 1.0);
        let mut cpu_world = ParticleWorld::new(vec![initial_particle], material, Vec::new());
        cpu_world.solver_mut().set_gravity([0.0; 3]);
        let mut gpu_world =
            GpuParticleWorld::new(&device, &queue, &[initial_particle], &material, &[]);
        gpu_world.set_gravity([0.0; 3]);
        let mut cpu_body = initial_body;
        let mut gpu_body = initial_body;
        let dt = DEFAULT_STEP_SECONDS;

        for _ in 0..30 {
            cpu_world.step_with_bodies(&[cpu_body], dt);
            let cpu_impulse = cpu_world.solver().body_impulses()[0];
            apply_test_body_impulse(&mut cpu_body, cpu_impulse);

            gpu_world.step_with_bodies(&[gpu_body], dt);
            let gpu_impulse = gpu_world.read_body_impulses()[0];
            for axis in 0..3 {
                assert!(
                    (cpu_impulse.linear[axis] - gpu_impulse.linear[axis]).abs() < 2.0e-3,
                    "body impulse mismatch on axis {axis}: CPU {cpu_impulse:?}, GPU {gpu_impulse:?}"
                );
                assert!(
                    (cpu_impulse.angular[axis] - gpu_impulse.angular[axis]).abs() < 2.0e-3,
                    "body angular impulse mismatch on axis {axis}: CPU {cpu_impulse:?}, GPU {gpu_impulse:?}"
                );
            }
            assert_eq!(cpu_impulse.contact_count, gpu_impulse.contact_count);
            apply_test_body_impulse(&mut gpu_body, gpu_impulse);
        }

        let cpu_particle = cpu_world.particles()[0];
        let gpu_particles = gpu_world.read_particles();
        let gpu_particle = gpu_particles[0];
        for axis in 0..3 {
            assert!(
                (cpu_particle.position[axis] - gpu_particle.position[axis]).abs() < 2.0e-3,
                "particle position mismatch on axis {axis}: CPU {:?}, GPU {:?}",
                cpu_particle.position,
                gpu_particle.position
            );
            assert!(
                (cpu_particle.velocity[axis] - gpu_particle.velocity[axis]).abs() < 2.0e-2,
                "particle velocity mismatch on axis {axis}: CPU {:?}, GPU {:?}",
                cpu_particle.velocity,
                gpu_particle.velocity
            );
            assert!(
                (cpu_body.linear_velocity[axis] - gpu_body.linear_velocity[axis]).abs() < 2.0e-2,
                "body velocity mismatch on axis {axis}: CPU {:?}, GPU {:?}",
                cpu_body.linear_velocity,
                gpu_body.linear_velocity
            );
        }
        assert!(gpu_body.linear_velocity[0] > 0.05);
        assert!(gpu_particle.velocity[0] < 1.49);
        let momentum_after =
            gpu_particle.mass * gpu_particle.velocity[0] + 2.0 * gpu_body.linear_velocity[0];
        assert!(
            (momentum_after - 1.5).abs() < 1.0e-3,
            "x momentum changed from 1.5 to {momentum_after}"
        );
    }

    #[test]
    fn gpu_body_friction_spins_a_dynamic_box() {
        let Some((device, queue)) = test_device("GPU body-friction test") else {
            return;
        };
        let material = ParticleMaterial {
            linear_drag: 0.0,
            ..ParticleMaterial::default()
        };
        let collider = ParticleCollider::obb([0.0; 3], [0.5, 0.1, 0.5], [0.0, 0.0, 0.0, 1.0]);
        let mut body = ParticleContactBody::dynamic(
            collider,
            [0.0; 3],
            [0.0; 3],
            [0.0; 3],
            0.1,
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        );
        let initial = vec![Particle::new([0.0, 0.14, 0.0], [1.0, 0.0, 0.0], 0.05, 1.0)];
        let mut gpu = GpuParticleWorld::new(&device, &queue, &initial, &material, &[]);
        gpu.set_gravity([0.0; 3]);
        let dt = DEFAULT_STEP_SECONDS;

        for _ in 0..6 {
            gpu.step_with_bodies(&[body], dt);
            let impulse = gpu.read_body_impulses()[0];
            apply_test_body_impulse(&mut body, impulse);
        }

        let particle = gpu.read_particles()[0];
        assert!(particle.velocity[0] < 1.0);
        assert!(body.linear_velocity[0] > 0.0);
        assert!(
            body.angular_velocity[2] < 0.0,
            "friction on the top face should spin the body about -Z: {:?}",
            body.angular_velocity
        );
    }

    #[test]
    fn gpu_moving_body_wakes_a_sleeping_particle() {
        let Some((device, queue)) = test_device("GPU wake test") else {
            return;
        };
        let material = ParticleMaterial::default();
        let initial = vec![Particle::from_material([0.0, 0.05, 0.0], 0.05, &material)];
        let mut gpu =
            GpuParticleWorld::new(&device, &queue, &initial, &material, &[crate::ground(0.0)]);
        let settle_steps = (1.0 / DEFAULT_STEP_SECONDS).round() as u32;
        for _ in 0..settle_steps {
            gpu.step(DEFAULT_STEP_SECONDS);
        }
        assert_eq!(
            gpu.sleeping_count(),
            1,
            "the single particle did not settle"
        );

        let collider = ParticleCollider::obb([0.0, 0.05, 0.0], [0.1; 3], [0.0, 0.0, 0.0, 1.0]);
        let pusher = ParticleContactBody::kinematic(collider, [1.0, 0.0, 0.0], [0.0; 3]);
        gpu.step_with_bodies(&[pusher], DEFAULT_STEP_SECONDS);

        assert_eq!(
            gpu.sleeping_count(),
            0,
            "the moving body did not wake the particle"
        );
        assert!(gpu.read_particles()[0].speed() > 0.0);
    }

    #[test]
    fn gpu_wake_cascade_reaches_the_far_end_of_a_bonded_chain() {
        let Some((device, queue)) = test_device("GPU bond wake cascade test") else {
            return;
        };
        let material = ParticleMaterial {
            linear_drag: 0.0,
            bond_damping: 0.0,
            cohesion: 0.0,
            bond_tensile_strength: 1.0e12,
            bond_compressive_strength: 1.0e12,
            bond_shear_strength: 1.0e12,
            ..ParticleMaterial::DRY_SOIL
        };
        let particles: Vec<_> = (0..8)
            .map(|index| Particle::from_material([index as f32 * 0.13, 0.0, 0.0], 0.065, &material))
            .collect();
        let bonds = crate::create_bonds(&particles, &material, 0.14);
        assert_eq!(bonds.len(), particles.len() - 1);
        let settle_steps = ((DEFAULT_SLEEP_TIME + 0.1) / DEFAULT_STEP_SECONDS).ceil() as u32;

        let mut cpu =
            ParticleWorld::new_with_bonds(particles.clone(), bonds.clone(), material, Vec::new());
        cpu.solver_mut().set_gravity([0.0; 3]);
        for _ in 0..settle_steps {
            cpu.step(DEFAULT_STEP_SECONDS);
        }
        assert_eq!(cpu.solver().sleeping_count(), particles.len());
        // Only the near end receives an impulse. The far end is seven intact bonds away.
        cpu.particles_mut()[0].velocity = [0.01, 0.0, 0.0];
        cpu.step(DEFAULT_STEP_SECONDS);
        let cpu_awake = particles.len() - cpu.solver().sleeping_count();
        assert_eq!(
            cpu_awake,
            particles.len(),
            "the CPU reference did not wake the whole chain"
        );

        let mut gpu =
            GpuParticleWorld::new_with_bonds(&device, &queue, &particles, &bonds, &material, &[]);
        gpu.set_gravity([0.0; 3]);
        gpu.step_many(DEFAULT_STEP_SECONDS, settle_steps);
        assert_eq!(gpu.sleeping_count(), particles.len());
        gpu.step(DEFAULT_STEP_SECONDS);
        assert_eq!(
            gpu.sleeping_count(),
            particles.len(),
            "a fully sleeping bonded chain woke without a trigger"
        );

        let mut launched = gpu.read_particles();
        launched[0].velocity = [0.01, 0.0, 0.0];
        queue.write_buffer(&gpu.particle_buffer, 0, bytemuck::cast_slice(&launched));
        gpu.step(DEFAULT_STEP_SECONDS);
        let flags = gpu.read_sleep_flags();
        assert_eq!(
            flags.last(),
            Some(&0),
            "the far end stayed asleep after the near end was woken"
        );
        let gpu_awake = flags.iter().filter(|flag| **flag == 0).count();
        assert_eq!(
            gpu_awake, cpu_awake,
            "GPU and CPU awoke different numbers of chain grains"
        );
    }

    #[test]
    #[ignore = "large GPU regression; run with --release --features gpu -- --ignored"]
    fn gpu_large_open_floor_pile_sleeps() {
        let Some((device, queue)) = test_device("large GPU pile test") else {
            return;
        };
        let material = ParticleMaterial::default();
        let initial = pour_pile(12_288, 0.065, &material, 0.0);
        let mut gpu =
            GpuParticleWorld::new(&device, &queue, &initial, &material, &[crate::ground(0.0)]);
        // Cohesive contacts need longer to settle than the old repulsive-only fixture.
        let steps = (12.0 / DEFAULT_STEP_SECONDS).round() as u32;
        for _ in 0..steps {
            gpu.step(DEFAULT_STEP_SECONDS);
        }
        let states = gpu.read_particles();
        assert_eq!(gpu.sleeping_count(), 12_288);
        assert!(states.iter().all(|particle| particle.speed() == 0.0));
        // A soft sphere of radius 0.065 rests slightly below its nominal centre height.
        assert!(states.iter().all(|particle| particle.position[1] > 0.04));
        let max_y = states
            .iter()
            .map(|particle| particle.position[1])
            .fold(0.0_f32, f32::max);
        // This legacy test drops a wide unbonded cloud all at once. Require multiple
        // grain layers; the separate 8192 deposition regression checks the tall mound.
        assert!(
            max_y > 6.0 * 0.065,
            "the GPU heap collapsed to a single layer: {max_y}"
        );
    }

    #[test]
    fn gpu_bonded_clod_free_flight_matches_the_cpu_reference() {
        let Some((device, queue)) = test_device("GPU bonded free-flight test") else {
            return;
        };
        let material = ParticleMaterial::DRY_SOIL;
        let clod = crate::cohesive_clod(128, 0.065, &material, 0.0);
        let total_bonds = clod.bonds.len();
        assert!(total_bonds > 0);
        let mut cpu = ParticleWorld::new_with_bonds(
            clod.particles.clone(),
            clod.bonds.clone(),
            material,
            Vec::new(),
        );
        cpu.solver_mut().set_gravity([0.0; 3]);
        let mut gpu = GpuParticleWorld::new_with_bonds(
            &device,
            &queue,
            &clod.particles,
            &clod.bonds,
            &material,
            &[],
        );
        gpu.set_gravity([0.0; 3]);
        for _ in 0..240 {
            cpu.step(DEFAULT_STEP_SECONDS);
        }
        assert_eq!(
            cpu.active_bond_count(),
            total_bonds,
            "a CPU bond broke in free flight"
        );
        assert_eq!(
            gpu.active_bond_count(),
            total_bonds,
            "a GPU bond broke in free flight"
        );
        gpu.step_many(DEFAULT_STEP_SECONDS, 240);
        assert_eq!(gpu.steps(), 240);
        let states = gpu.read_particles();
        for (index, (cpu_particle, gpu_particle)) in cpu.particles().iter().zip(&states).enumerate()
        {
            for axis in 0..3 {
                assert!(
                    (cpu_particle.position[axis] - gpu_particle.position[axis]).abs() < 1.0e-3,
                    "free-flight position mismatch for {index}, axis {axis}: CPU {:?}, GPU {:?}",
                    cpu_particle.position,
                    gpu_particle.position
                );
                assert!(
                    (cpu_particle.velocity[axis] - gpu_particle.velocity[axis]).abs() < 1.0e-2,
                    "free-flight velocity mismatch for {index}, axis {axis}: CPU {:?}, GPU {:?}",
                    cpu_particle.velocity,
                    gpu_particle.velocity
                );
            }
        }
    }

    #[test]
    fn gpu_bonded_clod_breaks_on_high_drop_and_settles_into_wide_heap() {
        let Some((device, queue)) = test_device("GPU bonded impact test") else {
            return;
        };
        let material = ParticleMaterial::DRY_SOIL;
        let clod = crate::cohesive_clod(512, 0.065, &material, 0.0);
        let total_bonds = clod.bonds.len();
        assert!(total_bonds > 2_000);
        let mut gpu = GpuParticleWorld::new_with_bonds(
            &device,
            &queue,
            &clod.particles,
            &clod.bonds,
            &material,
            &[crate::ground(0.0)],
        );
        assert_eq!(gpu.active_bond_count(), total_bonds);
        let steps = (6.0 / DEFAULT_STEP_SECONDS).round() as u32;
        for _ in 0..steps {
            gpu.step(DEFAULT_STEP_SECONDS);
        }
        let active = gpu.active_bond_count();
        assert!(
            active > 0 && active * 2 < total_bonds,
            "impact should break most bonds into small clods: {active} of {total_bonds} remain"
        );
        let asleep = gpu.sleeping_count();
        assert!(
            asleep >= 500,
            "the broken GPU heap did not finish sleeping: {asleep} of 512"
        );
        let states = gpu.read_particles();
        assert!(states.iter().all(|particle| {
            particle.position.iter().all(|value| value.is_finite())
                && particle.velocity.iter().all(|value| value.is_finite())
        }));
        let min_x = states
            .iter()
            .map(|particle| particle.position[0])
            .fold(f32::INFINITY, f32::min);
        let max_x = states
            .iter()
            .map(|particle| particle.position[0])
            .fold(f32::NEG_INFINITY, f32::max);
        let max_y = states
            .iter()
            .map(|particle| particle.position[1])
            .fold(0.0_f32, f32::max);
        assert!(max_x - min_x > 0.5 && max_x - min_x < 10.0);
        assert!(max_y < 0.7, "GPU heap is too tall: {max_y}");
    }
}
