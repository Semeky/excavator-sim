//! Baked Blender triangles and GPU joint transforms, rendered in one draw call.
use crate::excavator::{Excavator, JOINT_COUNT};
use wgpu::util::DeviceExt;

const MESH: &[u8] = include_bytes!("../assets/excavator.mesh");
const ATTRIBUTES: [wgpu::VertexAttribute; 4] =
    wgpu::vertex_attr_array![0 => Uint32, 1 => Float32x3, 2 => Float32x3, 3 => Float32x3];

pub struct ExcavatorRenderer {
    pipeline: wgpu::RenderPipeline,
    vertices: wgpu::Buffer,
    joints: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    vertex_count: u32,
}

impl ExcavatorRenderer {
    pub fn new(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        scene_layout: &wgpu::BindGroupLayout,
    ) -> Self {
        assert_eq!(&MESH[..8], b"SIMPX001");
        let vertex_count = u32::from_le_bytes(MESH[8..12].try_into().unwrap());
        assert_eq!(MESH.len(), 12 + vertex_count as usize * 40);
        let vertices = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Excavator.blend triangles"),
            contents: &MESH[12..],
            usage: wgpu::BufferUsages::VERTEX,
        });
        let joints = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Excavator joints"),
            size: (JOINT_COUNT * 128) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let joint_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Excavator joints layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Excavator joint transforms"),
            layout: &joint_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: joints.as_entire_binding(),
            }],
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Excavator material shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/excavator.wgsl").into()),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Excavator pipeline layout"),
            bind_group_layouts: &[scene_layout, &joint_layout],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Excavator mesh pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[wgpu::VertexBufferLayout {
                    array_stride: 40,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &ATTRIBUTES,
                }],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview: None,
            cache: None,
        });
        Self {
            pipeline,
            vertices,
            joints,
            bind_group,
            vertex_count,
        }
    }

    pub fn update(&self, queue: &wgpu::Queue, excavator: &Excavator) {
        queue.write_buffer(
            &self.joints,
            0,
            bytemuck::cast_slice(&excavator.joint_matrices()),
        );
    }

    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>, scene: &wgpu::BindGroup) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, scene, &[]);
        pass.set_bind_group(1, &self.bind_group, &[]);
        pass.set_vertex_buffer(0, self.vertices.slice(..));
        pass.draw(0..self.vertex_count, 0..1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn baked_mesh_has_valid_triangles_materials_and_joint_indices() {
        assert_eq!(&MESH[..8], b"SIMPX001");
        let count = u32::from_le_bytes(MESH[8..12].try_into().unwrap()) as usize;
        assert_eq!(count % 3, 0);
        assert!(count > 10_000);
        assert_eq!(MESH.len(), 12 + count * 40);
        let mut used = [false; JOINT_COUNT];
        for vertex in MESH[12..].chunks_exact(40) {
            let joint = u32::from_le_bytes(vertex[..4].try_into().unwrap()) as usize;
            assert!(joint < JOINT_COUNT);
            used[joint] = true;
            assert!(vertex[4..]
                .chunks_exact(4)
                .all(|v| f32::from_le_bytes(v.try_into().unwrap()).is_finite()));
        }
        assert!(used.into_iter().all(|v| v));
    }
}
