// Uniform tail shared with HybridParams; the unused prefix is five 16-byte vectors.
struct SoilBarrierParams {
    unused: array<vec4<f32>, 5>,
    barriers: array<array<vec4<f32>, 3>, 8>,
}

// Shared segment/steel intersection for neighbourhoods, ground support and clod geometry.
// Barrier center.w is its conservative world bounding radius (zero disables the slot).
fn soil_barrier_near(point: vec3<f32>, reach: f32, barrier: array<vec4<f32>, 3>) -> bool {
    let delta = point - barrier[0].xyz;
    let radius = reach + barrier[0].w;
    return barrier[0].w > 0.0 && dot(delta, delta) <= radius * radius;
}

// A miss has w = 2; a hit stores its outward world normal and segment fraction.
fn soil_barrier_local(point: vec3<f32>, barrier: array<vec4<f32>, 3>) -> vec3<f32> {
    let offset = point - barrier[0].xyz;
    let q = barrier[2];
    return offset + 2.0 * cross(-q.xyz, cross(-q.xyz, offset) + q.w * offset);
}

fn soil_barrier_hit(start: vec3<f32>, end: vec3<f32>, barrier: array<vec4<f32>, 3>) -> vec4<f32> {
    if (barrier[0].w == 0.0) { return vec4<f32>(0.0, 0.0, 0.0, 2.0); }
    // Cheap world-space rejection avoids quaternion transforms for distant steel.
    let low = min(start, end) - barrier[0].xyz;
    let high = max(start, end) - barrier[0].xyz;
    if (any(low > vec3<f32>(barrier[0].w)) || any(high < vec3<f32>(-barrier[0].w))) {
        return vec4<f32>(0.0, 0.0, 0.0, 2.0);
    }
    let origin = soil_barrier_local(start, barrier);
    let direction = soil_barrier_local(end, barrier) - origin;
    let half_size = barrier[1].xyz;
    var near = 0.0;
    var far = 1.0;
    var normal = vec3<f32>(0.0);
    for (var axis = 0u; axis < 3u; axis += 1u) {
        if (abs(direction[axis]) < 1.0e-7) {
            if (abs(origin[axis]) > half_size[axis]) { return vec4<f32>(0.0, 0.0, 0.0, 2.0); }
        } else {
            let a = (-half_size[axis] - origin[axis]) / direction[axis];
            let b = (half_size[axis] - origin[axis]) / direction[axis];
            let entry = min(a, b);
            if (entry >= near) {
                near = entry;
                normal = vec3<f32>(0.0);
                normal[axis] = -sign(direction[axis]);
            }
            far = min(far, max(a, b));
            if (near > far) { return vec4<f32>(0.0, 0.0, 0.0, 2.0); }
        }
    }
    let q = barrier[2];
    let world_normal = normal + 2.0 * cross(q.xyz, cross(q.xyz, normal) + q.w * normal);
    return vec4<f32>(world_normal, near);
}
