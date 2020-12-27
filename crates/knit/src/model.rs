//! The yarn force model: stretch, bending about the rest curvature, and a two-sided contact tether
//! that holds each yarn crossing near its assembled separation, plus gravity. Every force is the
//! negative gradient of a potential, so the whole model is conservative and a single finite-difference
//! test validates all of it at once (see the tests). Friction, which is dissipative, lives in the
//! integrator ([`crate::solve`]). The tether is what makes the interlocked stockinette a *stable*
//! ordered minimum: with pure repulsion the loops slowly slide into a lower-energy tangle.

use crate::topology::Fabric;
use crate::vec::Vec3;
use crate::Params;

/// Accumulate the total elastic + gravity force on every node into `out` (resized and zeroed here).
pub fn forces(fab: &Fabric, x: &[Vec3], p: &Params, out: &mut Vec<Vec3>) {
    out.clear();
    out.resize(x.len(), Vec3::ZERO);
    add_stretch(fab, x, p, out);
    add_bend(fab, x, p, out);
    add_contact(fab, x, p, out);
    if p.gravity != 0.0 {
        let fg = -p.mass * p.gravity; // along -y
        for f in out.iter_mut() {
            f.y += fg;
        }
    }
}

/// Along-yarn Hookean stretch. `E = ½ k (len − rest)²`.
fn add_stretch(fab: &Fabric, x: &[Vec3], p: &Params, out: &mut [Vec3]) {
    for s in &fab.stretch {
        let (a, b) = (s.a as usize, s.b as usize);
        let (dir, len) = (x[b] - x[a]).dir_len();
        if len < 1e-9 {
            continue;
        }
        let f = dir * (p.k_stretch * (len - s.rest));
        out[a] += f;
        out[b] -= f;
    }
}

/// Discrete bending about the seeded rest turning angle. `E = ½ k (θ − θ₀)²`, with the analytic
/// gradient of the turning angle `θ = acos(û·v̂)` distributed over the three nodes.
fn add_bend(fab: &Fabric, x: &[Vec3], p: &Params, out: &mut [Vec3]) {
    for e in &fab.bend {
        let (a, b, c) = (e.a as usize, e.b as usize, e.c as usize);
        let (u, l0) = (x[b] - x[a]).dir_len();
        let (v, l1) = (x[c] - x[b]).dir_len();
        if l0 < 1e-6 || l1 < 1e-6 {
            continue;
        }
        let s = u.dot(v).clamp(-1.0, 1.0);
        let sin = (1.0 - s * s).sqrt();
        if sin < 1e-4 {
            continue; // straight: no well-defined bending direction, and no bending force
        }
        let theta = s.acos();
        // Gradients of s = cosθ w.r.t. the endpoints (translation-invariant: g_b = −(g_a+g_c)).
        let ga = (v - u * s) * (-1.0 / l0);
        let gc = (u - v * s) * (1.0 / l1);
        let gb = -(ga + gc);
        let rest = e.rest_angle * p.rest_curl;
        let coef = p.k_bend * (theta - rest) / sin;
        out[a] += ga * coef;
        out[b] += gb * coef;
        out[c] += gc * coef;
    }
}

/// Two-sided tether at persistent yarn crossings: the pair is held near its rest separation `2r` —
/// pushed apart when the yarns press together and pulled back when they drift apart — so the
/// interlock cannot unravel into a tangle. `E = ½ k (rest − len)²`. This is what makes the assembled
/// stockinette a stable, ordered minimum rather than a state the relaxation slides out of.
fn add_contact(fab: &Fabric, x: &[Vec3], p: &Params, out: &mut [Vec3]) {
    for c in &fab.contacts {
        let (a, b) = (c.a as usize, c.b as usize);
        let (dir, len) = (x[b] - x[a]).dir_len();
        if len < 1e-9 {
            continue;
        }
        let disp = c.rest - len; // >0 pressed together (repel), <0 drifted apart (attract)
        let f = dir * (p.k_contact * disp); // points a→b
        out[a] -= f;
        out[b] += f;
    }
}

/// The potential energy split by term, for diagnostics and the energy gate. Gravity is measured
/// against `y = 0`.
#[derive(Clone, Copy, Debug, Default)]
pub struct Potential {
    pub stretch: f32,
    pub bend: f32,
    pub contact: f32,
    pub gravity: f32,
}

impl Potential {
    pub fn total(&self) -> f32 {
        self.stretch + self.bend + self.contact + self.gravity
    }
}

pub fn potential(fab: &Fabric, x: &[Vec3], p: &Params) -> Potential {
    let mut e = Potential::default();
    for s in &fab.stretch {
        let len = (x[s.b as usize] - x[s.a as usize]).len();
        let d = len - s.rest;
        e.stretch += 0.5 * p.k_stretch * d * d;
    }
    for b in &fab.bend {
        let (u, l0) = (x[b.b as usize] - x[b.a as usize]).dir_len();
        let (v, l1) = (x[b.c as usize] - x[b.b as usize]).dir_len();
        if l0 < 1e-6 || l1 < 1e-6 {
            continue;
        }
        let theta = u.dot(v).clamp(-1.0, 1.0).acos();
        let d = theta - b.rest_angle * p.rest_curl;
        e.bend += 0.5 * p.k_bend * d * d;
    }
    for c in &fab.contacts {
        let len = (x[c.b as usize] - x[c.a as usize]).len();
        let disp = c.rest - len;
        e.contact += 0.5 * p.k_contact * disp * disp;
    }
    if p.gravity != 0.0 {
        for xi in x {
            e.gravity += p.mass * p.gravity * xi.y;
        }
    }
    e
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom::Gauge;
    use crate::topology::stockinette;

    /// The headline correctness check: the accumulated force equals `−∇E` to finite-difference
    /// tolerance across every node and every term (stretch, bend, contact, gravity together). A
    /// wrong sign or a missing gradient term fails here.
    #[test]
    fn force_matches_negative_energy_gradient() {
        let g = Gauge::default();
        let fab = stockinette(4, 4, g);
        let mut p = Params {
            gravity: 9.81,
            ..Params::default()
        };
        p.friction = 0.0;

        // Perturb off the rest state so bending/contact terms are active and non-degenerate.
        let mut x = fab.rest.clone();
        let mut seed = 12345u64;
        let mut rnd = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((seed >> 33) as f32 / (1u64 << 31) as f32 - 1.0) * 0.4
        };
        for xi in x.iter_mut() {
            xi.x += rnd();
            xi.y += rnd();
            xi.z += rnd();
        }

        let mut f = Vec::new();
        forces(&fab, &x, &p, &mut f);

        let eps = 1e-3_f32;
        let mut max_err = 0.0_f32;
        // Check a spread of nodes (all of them is fine at this size).
        for i in 0..x.len() {
            for axis in 0..3 {
                let mut xp = x.clone();
                let mut xm = x.clone();
                match axis {
                    0 => {
                        xp[i].x += eps;
                        xm[i].x -= eps;
                    }
                    1 => {
                        xp[i].y += eps;
                        xm[i].y -= eps;
                    }
                    _ => {
                        xp[i].z += eps;
                        xm[i].z -= eps;
                    }
                }
                let ep = potential(&fab, &xp, &p).total();
                let em = potential(&fab, &xm, &p).total();
                let numeric = -(ep - em) / (2.0 * eps); // −dE/dx
                let analytic = match axis {
                    0 => f[i].x,
                    1 => f[i].y,
                    _ => f[i].z,
                };
                max_err = max_err.max((numeric - analytic).abs());
            }
        }
        // Forces here are O(100s); a few tenths absolute is well within central-difference error.
        assert!(max_err < 0.5, "force vs −∇E mismatch: max_err = {max_err}");
    }

    #[test]
    fn contact_tethers_crossings() {
        // The contact is a two-sided tether: pulling every crossing well past its rest separation
        // stores energy (a one-sided repulsion would read zero there), and clearing the contacts
        // removes the term entirely.
        let g = Gauge::default();
        let mut fab = stockinette(3, 3, g);
        let p = Params::default();
        let spread: Vec<Vec3> = fab.rest.iter().map(|v| *v * 2.0).collect();
        assert!(
            potential(&fab, &spread, &p).contact > 0.0,
            "a two-sided tether stores energy when the crossings are pulled apart"
        );
        fab.contacts.clear();
        assert_eq!(potential(&fab, &spread, &p).contact, 0.0);
    }
}
