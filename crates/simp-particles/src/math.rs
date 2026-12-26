//! Small vector helpers kept private so the particle crate stays dependency-free.

pub(crate) type V3 = [f32; 3];

pub(crate) const ZERO: V3 = [0.0, 0.0, 0.0];

pub(crate) fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

pub(crate) fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

pub(crate) fn scale(a: V3, amount: f32) -> V3 {
    [a[0] * amount, a[1] * amount, a[2] * amount]
}

pub(crate) fn dot(a: V3, b: V3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub(crate) fn length_squared(a: V3) -> f32 {
    dot(a, a)
}

pub(crate) fn length(a: V3) -> f32 {
    length_squared(a).sqrt()
}

pub(crate) fn normalized(a: V3) -> Option<V3> {
    let len_sq = length_squared(a);
    if len_sq > 1.0e-20 {
        Some(scale(a, len_sq.sqrt().recip()))
    } else {
        None
    }
}

/// Normalizes a quaternion stored as `[x, y, z, w]`.
pub(crate) fn normalized_quat(quaternion: [f32; 4]) -> Option<[f32; 4]> {
    let len_sq = quaternion.iter().map(|value| value * value).sum::<f32>();
    if len_sq > 1.0e-20 && len_sq.is_finite() {
        let inverse_length = len_sq.sqrt().recip();
        Some(quaternion.map(|value| value * inverse_length))
    } else {
        None
    }
}

pub(crate) fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Rotates `vector` by the unit quaternion `[x, y, z, w]`.
pub(crate) fn rotate_vector(quaternion: [f32; 4], vector: V3) -> V3 {
    let imaginary = [quaternion[0], quaternion[1], quaternion[2]];
    let doubled_cross = scale(cross(imaginary, vector), 2.0);
    add(
        add(vector, scale(doubled_cross, quaternion[3])),
        cross(imaginary, doubled_cross),
    )
}

/// Rotates `vector` by the conjugate of the unit quaternion `[x, y, z, w]`.
pub(crate) fn rotate_vector_inverse(quaternion: [f32; 4], vector: V3) -> V3 {
    rotate_vector(
        [
            -quaternion[0],
            -quaternion[1],
            -quaternion[2],
            quaternion[3],
        ],
        vector,
    )
}

/// Hamilton product of two quaternions stored as `[x, y, z, w]`.
///
/// `a * b` applies `b` first and then `a`.
pub(crate) fn quat_mul(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    let a_axis = [a[0], a[1], a[2]];
    let b_axis = [b[0], b[1], b[2]];
    let vector = add(
        add(scale(b_axis, a[3]), scale(a_axis, b[3])),
        cross(a_axis, b_axis),
    );
    [
        vector[0],
        vector[1],
        vector[2],
        a[3] * b[3] - dot(a_axis, b_axis),
    ]
}

/// Conjugate of a unit quaternion, i.e. the inverse rotation.
pub(crate) fn quat_conj(quaternion: [f32; 4]) -> [f32; 4] {
    [
        -quaternion[0],
        -quaternion[1],
        -quaternion[2],
        quaternion[3],
    ]
}

/// Axis-angle logarithm of a unit quaternion as a rotation vector in radians.
///
/// The result is continuous near the identity and uses the shortest-arc branch.
pub(crate) fn quat_log(quaternion: [f32; 4]) -> V3 {
    let mut vector = [quaternion[0], quaternion[1], quaternion[2]];
    let mut scalar = quaternion[3];
    if scalar < 0.0 {
        vector = scale(vector, -1.0);
        scalar = -scalar;
    }
    let vector_length = length(vector);
    if vector_length < 1.0e-7 {
        return scale(vector, 2.0);
    }
    scale(vector, 2.0 * vector_length.atan2(scalar) / vector_length)
}

/// Multiplies a column-major 3x3 matrix by a vector.
pub(crate) fn matrix_vec(matrix: [[f32; 3]; 3], vector: V3) -> V3 {
    add(
        add(scale(matrix[0], vector[0]), scale(matrix[1], vector[1])),
        scale(matrix[2], vector[2]),
    )
}
