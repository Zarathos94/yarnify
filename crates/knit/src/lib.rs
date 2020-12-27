//! `knit` — the yarn-level knit fabric core.
//!
//! A knitted fabric is modelled the way it is actually made: as one long yarn threaded into
//! interlocking loops, not as a triangle sheet with a normal map. The yarn is a chain of nodes with
//! **stretch** and **bending** elasticity; where loops interlock, **persistent contacts** — fixed at
//! build time from the stitch-mesh topology, so there is never a runtime collision search — hold the
//! yarns apart with a repulsion and resist sliding through **Coulomb friction**. This follows the
//! yarn-level line of Kaldor et al. (2008), the stitch meshes of Yuksel et al. (2012), and the
//! sliding persistent contacts of Cirio & Otaduy (2014/2017).
//!
//! The crate is dependency-free and `#![forbid(unsafe_code)]`. It owns the topology generation, the
//! force model, and a reference integrator — the ground truth the GPU shaders are checked against —
//! and the metrics that gate correctness: total energy, the edge **curl**, and the course/wale
//! **anisotropy** that a real knit has and a sheet cannot fake.

pub mod geom;
pub mod metrics;
pub mod model;
pub mod solve;
pub mod topology;
pub mod vec;

pub use geom::Gauge;
pub use solve::Sim;
pub use topology::{stockinette, Fabric, Pattern};
pub use vec::{vec3, Vec3};

/// Material and numerical parameters. Stiffnesses are in force-per-unit-strain; lengths in the same
/// unit as [`Gauge`] (mm). Defaults are a stable, chunky wool that relaxes into recognizable knit.
#[derive(Clone, Copy, Debug)]
pub struct Params {
    /// Along-yarn stretch stiffness. Yarn is nearly inextensible, so this is stiff.
    pub k_stretch: f32,
    /// Bending stiffness about the yarn's rest curvature — the loop's memory of its own shape.
    pub k_bend: f32,
    /// Fraction of the assembled loop curvature the *yarn itself* wants at rest, in `[0, 1]`. `1`
    /// makes the flat assembled patch a stress-free equilibrium (it will not curl); below `1` the
    /// loops are bent past the yarn's natural set, so the patch is pre-stressed and relaxes into the
    /// curled, edge-rolling shape real stockinette has. This is the physical driver of curl.
    pub rest_curl: f32,
    /// Contact repulsion stiffness keeping interlocking yarns a diameter apart.
    pub k_contact: f32,
    /// Coulomb friction coefficient at yarn crossings (resists sliding; enables snag and hold).
    pub friction: f32,
    /// Gravitational acceleration magnitude along `-y` (0 disables gravity, e.g. the free-curl test).
    pub gravity: f32,
    /// Global velocity damping rate (1/time); bleeds kinetic energy so the patch settles.
    pub damping: f32,
    /// Per-node mass.
    pub mass: f32,
    /// Integration step.
    pub dt: f32,
}

impl Default for Params {
    fn default() -> Self {
        // Chosen for an unconditionally settling, non-stiff explicit step: the stiffest mode is
        // stretch, ω = √(k/m) = √(800/5e-3) ≈ 400 rad/s, and ω·dt ≈ 0.27 ≪ 2, well inside the
        // symplectic-Euler stability limit.
        Params {
            k_stretch: 800.0,
            k_bend: 6.0,
            rest_curl: 0.55,
            k_contact: 250.0,
            friction: 0.3,
            gravity: 0.0,
            // The two-sided contact tethers make the fabric stiffer than a pure repulsion model, so
            // a little more damping keeps the frustrated bending/tether balance from ringing.
            damping: 10.0,
            mass: 5.0e-3,
            dt: 1.0 / 1500.0,
        }
    }
}
