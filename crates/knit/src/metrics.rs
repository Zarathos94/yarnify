//! The measurements that gate correctness: total energy (stability), the out-of-plane **curl** of a
//! relaxed patch's free edges, and the **course/wale anisotropy** of its in-plane stiffness. The
//! last two are the signatures of real knit that a triangle sheet with a normal map cannot produce,
//! and matching them is how yarnify earns the claim of being yarn-level rather than a fake.

use crate::model::{forces, potential};
use crate::solve::Sim;
use crate::topology::Fabric;
use crate::vec::Vec3;
use crate::Params;

/// Energy of the current state, split by term.
#[derive(Clone, Copy, Debug, Default)]
pub struct Energy {
    pub kinetic: f32,
    pub stretch: f32,
    pub bend: f32,
    pub contact: f32,
    pub gravity: f32,
}

impl Energy {
    pub fn potential(&self) -> f32 {
        self.stretch + self.bend + self.contact + self.gravity
    }
    pub fn total(&self) -> f32 {
        self.kinetic + self.potential()
    }
}

pub fn energy(sim: &Sim) -> Energy {
    let pe = potential(&sim.fab, &sim.x, &sim.p);
    Energy {
        kinetic: sim.kinetic(),
        stretch: pe.stretch,
        bend: pe.bend,
        contact: pe.contact,
        gravity: pe.gravity,
    }
}

/// Signed out-of-plane deflection of the free edges relative to the patch interior. Real stockinette
/// rolls its **course** edges (top/bottom) toward the technical face and its **wale** edges
/// (left/right) toward the back — so a genuine knit shows a large `course`, a large `wale`, and the
/// two with **opposite sign**. A flat sheet shows neither.
#[derive(Clone, Copy, Debug, Default)]
pub struct Curl {
    pub course: f32,
    pub wale: f32,
}

impl Curl {
    /// A single positive figure of merit: how far, in total, the edges leave the mid-plane.
    pub fn magnitude(&self) -> f32 {
        self.course.abs() + self.wale.abs()
    }
    /// Whether the two edge families roll opposite ways — the stockinette signature.
    pub fn opposed(&self) -> bool {
        self.course * self.wale < 0.0
    }
}

pub fn curl(fab: &Fabric, x: &[Vec3]) -> Curl {
    // Work in the patch's own frame: subtract the mean out-of-plane (z) of the interior, which is the
    // mid-surface, and read edge deflection against it. The patch is seeded in the xy-plane, so z is
    // the out-of-plane axis throughout.
    let mean = |idx: &[u32]| -> f32 {
        if idx.is_empty() {
            return 0.0;
        }
        idx.iter().map(|&i| x[i as usize].z).sum::<f32>() / idx.len() as f32
    };
    let interior: Vec<u32> = (0..x.len() as u32)
        .filter(|&i| !fab.boundary[i as usize])
        .collect();
    let z0 = mean(&interior);
    let e = fab.edges();
    let course = 0.5 * (mean(&e.top) + mean(&e.bottom)) - z0;
    let wale = 0.5 * (mean(&e.left) + mean(&e.right)) - z0;
    Curl { course, wale }
}

/// In-plane stiffness measured along the course and the wale, and their ratio. Anisotropy `> 1`
/// (the two directions differ) is the knit signature; a sheet is nearly isotropic.
#[derive(Clone, Copy, Debug, Default)]
pub struct Anisotropy {
    pub course: f32,
    pub wale: f32,
    pub ratio: f32,
}

/// Relax a fresh patch, then grip two opposite edges and pull them apart by a small strain along
/// each fabric axis in turn; the internal force resisting the pull is the directional stiffness.
pub fn anisotropy(fab: &Fabric, p: &Params, strain: f32) -> Anisotropy {
    let course = directional_stiffness(fab, p, true, strain);
    let wale = directional_stiffness(fab, p, false, strain);
    let (lo, hi) = (course.min(wale), course.max(wale));
    Anisotropy {
        course,
        wale,
        ratio: if lo > 1e-9 { hi / lo } else { f32::INFINITY },
    }
}

fn directional_stiffness(fab: &Fabric, p: &Params, along_course: bool, strain: f32) -> f32 {
    // Quasi-static: no gravity, strong damping, relax to equilibrium at each stage.
    let qp = Params {
        gravity: 0.0,
        damping: 12.0,
        ..*p
    };
    let mut sim = Sim::new(fab.clone(), qp);
    sim.relax(1500);

    let e = sim.fab.edges();
    let (fixed, moved) = if along_course {
        (e.left, e.right)
    } else {
        (e.bottom, e.top)
    };
    let axis = if along_course {
        fab.course_dir
    } else {
        fab.wale_dir
    };
    let span = if along_course {
        (fab.cols - 1) as f32 * fab.gauge.stitch_w
    } else {
        (fab.rows - 1) as f32 * fab.gauge.stitch_h
    };
    let disp = axis * (strain * span);

    for &n in &fixed {
        sim.pin(n, sim.x[n as usize]);
    }
    let targets: Vec<Vec3> = moved.iter().map(|&n| sim.x[n as usize] + disp).collect();
    for (k, &n) in moved.iter().enumerate() {
        sim.pin(n, targets[k]);
    }
    sim.relax(3000);

    // Internal elastic force on the held (moved) edge, projected on the pull axis, per unit strain.
    let mut f = Vec::new();
    forces(&sim.fab, &sim.x, &sim.p, &mut f);
    let reaction: f32 = moved.iter().map(|&n| f[n as usize].dot(axis)).sum();
    reaction.abs() / strain.max(1e-6)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom::Gauge;
    use crate::topology::stockinette;

    #[test]
    fn energy_terms_are_finite_and_nonneg() {
        let fab = stockinette(5, 5, Gauge::default());
        let sim = Sim::new(fab, Params::default());
        let e = energy(&sim);
        assert!(e.stretch >= 0.0 && e.bend >= 0.0 && e.contact >= 0.0);
        assert!(e.total().is_finite());
    }

    #[test]
    fn curl_is_zero_for_a_flat_grid() {
        // A trivial flat point grid (no z) must read zero curl — sanity for the metric itself.
        let mut fab = stockinette(4, 4, Gauge::default());
        for r in fab.rest.iter_mut() {
            r.z = 0.0;
        }
        let c = curl(&fab, &fab.rest.clone());
        assert!(c.magnitude() < 1e-4, "flat grid should not curl: {c:?}");
    }
}
