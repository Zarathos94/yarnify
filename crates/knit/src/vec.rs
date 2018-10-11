//! A tiny 3-vector, dependency-free. The whole simulator is built on `Vec3`, so it stays small,
//! `Copy`, and inlinable rather than pulling in a linear-algebra crate for what is a handful of
//! operations.

/// A 3-component vector in `f32` (the storage width the GPU path uses, so the CPU reference and the
/// shaders agree bit-for-bit up to rounding).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vec3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

#[inline]
pub const fn vec3(x: f32, y: f32, z: f32) -> Vec3 {
    Vec3 { x, y, z }
}

impl Vec3 {
    pub const ZERO: Vec3 = Vec3 {
        x: 0.0,
        y: 0.0,
        z: 0.0,
    };

    #[inline]
    pub fn splat(v: f32) -> Vec3 {
        Vec3 { x: v, y: v, z: v }
    }

    #[inline]
    pub fn dot(self, o: Vec3) -> f32 {
        self.x * o.x + self.y * o.y + self.z * o.z
    }

    #[inline]
    pub fn cross(self, o: Vec3) -> Vec3 {
        Vec3 {
            x: self.y * o.z - self.z * o.y,
            y: self.z * o.x - self.x * o.z,
            z: self.x * o.y - self.y * o.x,
        }
    }

    #[inline]
    pub fn len_sq(self) -> f32 {
        self.dot(self)
    }

    #[inline]
    pub fn len(self) -> f32 {
        self.len_sq().sqrt()
    }

    #[inline]
    pub fn normalized(self) -> Vec3 {
        let l = self.len();
        if l > 1e-12 {
            self * (1.0 / l)
        } else {
            Vec3::ZERO
        }
    }

    /// Normalize, returning both the unit direction and the original length (0 direction if
    /// degenerate). Handy for spring forces, which need both.
    #[inline]
    pub fn dir_len(self) -> (Vec3, f32) {
        let l = self.len();
        if l > 1e-12 {
            (self * (1.0 / l), l)
        } else {
            (Vec3::ZERO, 0.0)
        }
    }

    #[inline]
    pub fn scale(self, s: f32) -> Vec3 {
        self * s
    }

    #[inline]
    pub fn min(self, o: Vec3) -> Vec3 {
        vec3(self.x.min(o.x), self.y.min(o.y), self.z.min(o.z))
    }

    #[inline]
    pub fn max(self, o: Vec3) -> Vec3 {
        vec3(self.x.max(o.x), self.y.max(o.y), self.z.max(o.z))
    }
}

impl core::ops::Add for Vec3 {
    type Output = Vec3;
    #[inline]
    fn add(self, o: Vec3) -> Vec3 {
        vec3(self.x + o.x, self.y + o.y, self.z + o.z)
    }
}
impl core::ops::Sub for Vec3 {
    type Output = Vec3;
    #[inline]
    fn sub(self, o: Vec3) -> Vec3 {
        vec3(self.x - o.x, self.y - o.y, self.z - o.z)
    }
}
impl core::ops::Mul<f32> for Vec3 {
    type Output = Vec3;
    #[inline]
    fn mul(self, s: f32) -> Vec3 {
        vec3(self.x * s, self.y * s, self.z * s)
    }
}
impl core::ops::Neg for Vec3 {
    type Output = Vec3;
    #[inline]
    fn neg(self) -> Vec3 {
        vec3(-self.x, -self.y, -self.z)
    }
}
impl core::ops::AddAssign for Vec3 {
    #[inline]
    fn add_assign(&mut self, o: Vec3) {
        self.x += o.x;
        self.y += o.y;
        self.z += o.z;
    }
}
impl core::ops::SubAssign for Vec3 {
    #[inline]
    fn sub_assign(&mut self, o: Vec3) {
        self.x -= o.x;
        self.y -= o.y;
        self.z -= o.z;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dot_cross_len() {
        let a = vec3(1.0, 2.0, 3.0);
        let b = vec3(-2.0, 0.5, 1.0);
        assert!((a.dot(b) - (-2.0 + 1.0 + 3.0)).abs() < 1e-6);
        // cross is orthogonal to both
        let c = a.cross(b);
        assert!(c.dot(a).abs() < 1e-5);
        assert!(c.dot(b).abs() < 1e-5);
        assert!((vec3(3.0, 4.0, 0.0).len() - 5.0).abs() < 1e-6);
    }

    #[test]
    fn dir_len_matches() {
        let v = vec3(0.0, 0.0, 2.0);
        let (d, l) = v.dir_len();
        assert!((l - 2.0).abs() < 1e-6);
        assert!((d.z - 1.0).abs() < 1e-6);
        assert_eq!(Vec3::ZERO.dir_len().1, 0.0);
    }
}
