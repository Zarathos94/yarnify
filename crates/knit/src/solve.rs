//! The reference integrator — the ground truth the WGSL shaders are checked against.
//!
//! Semi-implicit (symplectic) Euler: accumulate forces, damp and advance velocities, filter the
//! relative tangential velocity at active contacts for Coulomb friction (Kaldor et al.'s velocity
//! filter), then advance positions. Pinned nodes are held at a target each step, which is how the
//! anisotropy test grips one edge and pulls the other. Kept deliberately simple and explicit so it
//! translates line-for-line into a compute shader.

use crate::model::forces;
use crate::topology::Fabric;
use crate::vec::Vec3;
use crate::Params;

/// A node held at a fixed target position (velocity zeroed each step).
#[derive(Clone, Copy, Debug)]
pub struct Pin {
    pub node: u32,
    pub target: Vec3,
}

/// A live simulation: the fabric, the parameters, and the mutable node state.
#[derive(Clone)]
pub struct Sim {
    pub fab: Fabric,
    pub p: Params,
    pub x: Vec<Vec3>,
    pub v: Vec<Vec3>,
    pub pins: Vec<Pin>,
    f: Vec<Vec3>,
    inv_m: f32,
}

impl Sim {
    /// Build a simulation at the fabric's rest state (positions = rest, velocities = 0).
    pub fn new(fab: Fabric, p: Params) -> Sim {
        let x = fab.rest.clone();
        let v = vec![Vec3::ZERO; x.len()];
        let inv_m = if p.mass > 0.0 { 1.0 / p.mass } else { 0.0 };
        Sim {
            fab,
            p,
            x,
            v,
            pins: Vec::new(),
            f: Vec::new(),
            inv_m,
        }
    }

    pub fn pin(&mut self, node: u32, target: Vec3) {
        self.pins.push(Pin { node, target });
    }

    pub fn clear_pins(&mut self) {
        self.pins.clear();
    }

    /// One integration step.
    pub fn step(&mut self) {
        let dt = self.p.dt;
        forces(&self.fab, &self.x, &self.p, &mut self.f);

        // Damped velocity update. The implicit `1/(1+cdt)` damping is unconditionally stable.
        let damp = 1.0 / (1.0 + self.p.damping * dt);
        let a = self.inv_m * dt;
        for i in 0..self.x.len() {
            self.v[i] = (self.v[i] + self.f[i] * a) * damp;
        }

        self.contact_friction();

        // Advance positions, then clamp pinned nodes onto their targets.
        for i in 0..self.x.len() {
            self.x[i] += self.v[i] * dt;
        }
        for pin in &self.pins {
            let n = pin.node as usize;
            self.x[n] = pin.target;
            self.v[n] = Vec3::ZERO;
        }
    }

    /// Run `steps` steps.
    pub fn relax(&mut self, steps: usize) {
        for _ in 0..steps {
            self.step();
        }
    }

    /// Velocity-filter Coulomb friction: at each active (penetrating) contact, damp the relative
    /// tangential velocity of the pair toward sticking, by the friction coefficient.
    fn contact_friction(&mut self) {
        let blend = 0.5 * self.p.friction.clamp(0.0, 1.0);
        if blend <= 0.0 {
            return;
        }
        for c in &self.fab.contacts {
            let (a, b) = (c.a as usize, c.b as usize);
            let (n, len) = (self.x[b] - self.x[a]).dir_len();
            if len < 1e-9 || len >= c.rest {
                continue; // only interlocked (touching) crossings carry friction
            }
            let vrel = self.v[b] - self.v[a];
            let vt = vrel - n * vrel.dot(n); // tangential relative velocity
            self.v[a] += vt * blend;
            self.v[b] -= vt * blend;
        }
    }

    pub fn kinetic(&self) -> f32 {
        let mut k = 0.0;
        for vi in &self.v {
            k += vi.len_sq();
        }
        0.5 * self.p.mass * k
    }

    /// Largest node speed — a convergence signal for `relax`.
    pub fn max_speed(&self) -> f32 {
        self.v.iter().fold(0.0, |m, vi| m.max(vi.len()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom::Gauge;
    use crate::topology::stockinette;

    #[test]
    fn relaxation_is_stable_and_dissipative() {
        // A pre-stressed patch (rest_curl < 1) stores bending energy at rest; relaxing converts it
        // to motion, which damping must bleed away. The invariant is that *total* mechanical energy
        // never rises and the patch settles — never blows up. This is the integrator's stability
        // gate.
        use crate::model::potential;
        let fab = stockinette(6, 6, Gauge::default());
        let p = Params {
            gravity: 0.0,
            ..Params::default()
        };
        let mut sim = Sim::new(fab, p);
        let e0 = sim.kinetic() + potential(&sim.fab, &sim.x, &sim.p).total(); // = PE at rest
        sim.relax(8000);
        let e1 = sim.kinetic() + potential(&sim.fab, &sim.x, &sim.p).total();
        assert!(
            e1.is_finite()
                && sim
                    .x
                    .iter()
                    .all(|q| q.x.is_finite() && q.y.is_finite() && q.z.is_finite())
        );
        assert!(e1 <= e0 + 1e-3, "total energy must dissipate: {e0} -> {e1}");
        assert!(
            sim.max_speed() < 1.0,
            "patch should be settling, max_speed = {}",
            sim.max_speed()
        );
    }

    #[test]
    fn pins_hold() {
        let fab = stockinette(4, 4, Gauge::default());
        let target = fab.rest[0] + crate::vec::vec3(3.0, 0.0, 0.0);
        let mut sim = Sim::new(fab, Params::default());
        sim.pin(0, target);
        sim.relax(200);
        assert!(
            (sim.x[0] - target).len() < 1e-5,
            "pinned node must sit on its target"
        );
    }
}
