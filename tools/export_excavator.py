"""Run: blender -b Excavator.blend --python tools/export_excavator.py.

Export evaluated triangles and linear material colors; never execute embedded scripts.
The engine consumes this baked asset without requiring Blender at runtime.
"""
import bpy
import pathlib
import struct
from mathutils import Vector

ROOT = pathlib.Path(__file__).resolve().parents[1]
GROUPS = {
    'Base': 0, 'Tracs': 0, 'Idlers': 0,
    'Arm_Long_01': 2, 'Arm_Long_02': 2, 'Axle_03': 2, 'Axle_04': 2,
    'Arm_Short': 3, 'Axle_05': 3, 'Axle_06': 2,
    'Bucket': 4, 'Axle_09': 4,
    'Cylinder_01': 5, 'Cylinder_02': 6, 'Cylinder_03': 7,
    'Arm_Bucket': 8, 'Axle_07': 3, 'Axle_08': 4,
}


def convert(v):
    # Blender Z-up to right-handed Y-up; the machine drives along +X.
    return (v.x + 0.758681, v.z - 0.010904, -v.y)


records = bytearray()
rocker_records = bytearray()
depsgraph = bpy.context.evaluated_depsgraph_get()
for obj in sorted(bpy.context.scene.objects, key=lambda o: o.name):
    if obj.type != 'MESH' or not obj.name.startswith('Excavator_'):
        continue
    evaluated = obj.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh()
    mesh.calc_loop_triangles()
    matrix = obj.matrix_world
    normals = matrix.to_3x3().inverted().transposed()
    group = GROUPS.get(obj.name.removeprefix('Excavator_'), 1)
    for tri in mesh.loop_triangles:
        triangle_group = group
        # Rigid piston ranges in the original mesh topology; keep barrels separate.
        name = obj.name.removeprefix('Excavator_')
        rod = {
            'Cylinder_01': lambda i: i >= 96,
            'Cylinder_02': lambda i: 96 <= i < 144,
            'Cylinder_03': lambda i: 32 <= i < 48 or i >= 80,
        }.get(name)
        if rod and all(rod(i) for i in tri.vertices):
            triangle_group = group + 4
        color = (0.3, 0.3, 0.3)
        if tri.material_index < len(obj.material_slots):
            mat = obj.material_slots[tri.material_index].material
            if mat and mat.node_tree:
                shader = next((n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None)
                if shader:
                    color = tuple(shader.inputs['Base Color'].default_value[:3])
        normal = (normals @ tri.normal).normalized()
        n = (normal.x, normal.z, -normal.y)
        for index in tri.vertices:
            p = convert(matrix @ mesh.vertices[index].co)
            records.extend(struct.pack('<I9f', triangle_group, *p, *n, *color))
            # Complete the missing rocker using the same rigid paired-link mesh.
            # Group 12 maps the original Axle_07/Axle_08 centres onto the rocker
            # endpoints at runtime; a copy of Axle_08 forms its moving joint.
            if name in ('Arm_Bucket', 'Axle_08'):
                rocker_records.extend(struct.pack('<I9f', 12, *p, *n, *color))
    evaluated.to_mesh_clear()

records.extend(rocker_records)
destination = ROOT / 'assets' / 'excavator.mesh'
destination.parent.mkdir(exist_ok=True)
destination.write_bytes(b'SIMPX001' + struct.pack('<I', len(records) // 40) + records)
print(f'Exported {len(records) // 120} triangles to {destination}')
