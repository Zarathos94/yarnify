//! Loop geometry — the shape of a single stitch, and the analytic curve a length of yarn traces as
//! it forms one stockinette loop.
//!
//! A stockinette (jersey) stitch is not a flat sheet cell: the yarn arcs up into a *head* and back
//! down two *legs*, and the head of each loop is drawn forward through the loop in the row above.
//! That three-dimensional, front–back-asymmetric shape is the whole reason knit behaves as it does —
//! it is why stockinette curls and why it stretches far more across the course than along the wale.
//! We seed the yarn in this rest shape so the simulation relaxes *from* real knit geometry rather
//! than discovering it from a flat sheet (which it could not, at this node resolution).

use crate::vec::{vec3, Vec3};

/// Dimensions of one stitch cell and the yarn, in the same length unit throughout (millimetres, by
/// convention). The defaults are a chunky hand-knit: ~5 mm stitch pitch, ~0.9 mm yarn radius.
#[derive(Clone, Copy, Debug)]
pub struct Gauge {
    /// Wale pitch — horizontal centre-to-centre spacing of stitches in a course (x).
    pub stitch_w: f32,
    /// Course pitch — vertical spacing between rows (y).
    pub stitch_h: f32,
    /// How far the head arcs above its cell centre; > `stitch_h/2` so a loop overlaps the row above
    /// and can interlock with it.
    pub loop_h: f32,
    /// How far the head is drawn out of the fabric plane toward the technical (knit) face (+z). The
    /// front–back asymmetry this creates is what makes the relaxed patch curl.
    pub head_z: f32,
    /// Yarn radius; two yarns in contact are held `2*radius` apart.
    pub radius: f32,
}

impl Default for Gauge {
    fn default() -> Self {
        // loop_h > stitch_h so a loop's head rises past its cell into the row above and interlocks.
        Gauge {
            stitch_w: 5.0,
            stitch_h: 4.2,
            loop_h: 4.8,
            head_z: 1.6,
            radius: 0.9,
        }
    }
}

/// Nodes per stitch loop traced by [`loop_curve`]. Eight gives the head, two legs and two feet enough
/// resolution to bend without making the node count explode.
pub const SEG: usize = 8;

/// The rest positions of one stitch's `SEG` yarn nodes, centred on `centre`, for a stitch traversed
/// in the `+x` direction when `dir = +1` and `-x` when `dir = -1` (the serpentine of flat knitting).
///
/// Parameter `u \in (0,1)` runs along the yarn through the stitch: it enters low on one side, rises
/// over the head at `u = 1/2`, and exits low on the other. The head is lifted toward `+z`; the feet
/// sink slightly to `-z` so that, row over row, a head threads *between and behind* the feet of the
/// loop above — the interlock, without any runtime collision test.
pub fn loop_curve(centre: Vec3, g: &Gauge, dir: f32) -> [Vec3; SEG] {
    let mut out = [Vec3::ZERO; SEG];
    for (k, slot) in out.iter_mut().enumerate() {
        let u = (k as f32 + 0.5) / SEG as f32;
        // Width: sweep the full stitch pitch, so consecutive stitches meet at the shared feet.
        let x = (u - 0.5) * g.stitch_w * dir;
        // Height: a raised cosine — 0 at the feet, `loop_h` at the head — shifted so the feet sit at
        // the bottom of the cell and the head reaches up into the row above.
        let y = g.loop_h * 0.5 * (1.0 - (core::f32::consts::TAU * u).cos()) - g.stitch_h * 0.5;
        // Out-of-plane: head forward (+z), feet slightly back (-z) — the asymmetry that curls.
        let z = g.head_z * (core::f32::consts::PI * u).sin() - 0.25 * g.head_z;
        *slot = centre + vec3(x, y, z);
    }
    out
}

/// The index within a stitch of the head node (the top of the arc) and the two foot nodes (the low
/// ends that interlock with the row above). Used to place the persistent inter-row contacts.
pub const HEAD_K: usize = SEG / 2; // u ~ 1/2
pub const FOOT_A_K: usize = 0; // u ~ 1/(2 SEG)
pub const FOOT_B_K: usize = SEG - 1; // u ~ 1 - 1/(2 SEG)

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn head_is_the_high_forward_point() {
        let g = Gauge::default();
        let n = loop_curve(Vec3::ZERO, &g, 1.0);
        // The head node is the highest in y and the most forward in z.
        let head = n[HEAD_K];
        for (k, p) in n.iter().enumerate() {
            if k != HEAD_K {
                assert!(head.y >= p.y - 1e-4, "head should be highest");
                assert!(head.z >= p.z - 1e-4, "head should be most forward");
            }
        }
    }

    #[test]
    fn direction_mirrors_x() {
        let g = Gauge::default();
        let fwd = loop_curve(Vec3::ZERO, &g, 1.0);
        let bwd = loop_curve(Vec3::ZERO, &g, -1.0);
        // Reversing direction mirrors the x sweep but keeps the same head height.
        assert!((fwd[0].x + bwd[0].x).abs() < 1e-4);
        assert!((fwd[HEAD_K].y - bwd[HEAD_K].y).abs() < 1e-4);
    }

    #[test]
    fn loop_reaches_into_the_row_above() {
        // For interlock, the head must rise above the cell into where the next row's feet sit.
        let g = Gauge::default();
        let n = loop_curve(Vec3::ZERO, &g, 1.0);
        assert!(
            n[HEAD_K].y > g.stitch_h * 0.5 - 1e-3,
            "head must overlap the row above"
        );
    }
}
