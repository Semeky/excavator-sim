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
