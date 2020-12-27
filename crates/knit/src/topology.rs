//! Stitch-mesh topology — assembling a knit patch from stitch loops into the graph the simulator
//! integrates: one continuous yarn, the along-yarn stretch and bending elements, and the *persistent
//! contacts* where each loop interlocks with the row above.
//!
//! Following the stitch-mesh view of Yuksel et al. (2012), a stockinette fabric is a regular grid of
//! identical stitch cells threaded by a single serpentine yarn. Because that grid is regular, every
//! yarn crossing is known ahead of time: the head of loop `(c, r)` is drawn through the loop `(c,
//! r+1)` above it, so the crossing between them is a *persistent contact* fixed at build time. This
//! is the key to yarn-level speed (Cirio & Otaduy 2014/2017): there is no runtime collision
//! detection at all — contacts are a static list, walked in parallel on the GPU.

use crate::geom::{loop_curve, Gauge, FOOT_A_K, FOOT_B_K, HEAD_K, SEG};
use crate::vec::{vec3, Vec3};

/// An along-yarn stretch element between two consecutive yarn nodes.
#[derive(Clone, Copy, Debug)]
pub struct Stretch {
    pub a: u32,
    pub b: u32,
    pub rest: f32,
}

/// A bending element over three consecutive yarn nodes, penalizing departure from the yarn's rest
/// curvature — this is what holds each loop in its arced shape and, at a free edge, curls the fabric.
#[derive(Clone, Copy, Debug)]
pub struct Bend {
    pub a: u32,
    pub b: u32,
    pub c: u32,
    /// Rest turning angle at `b` (radians), measured from the seeded loop geometry.
    pub rest_angle: f32,
}

/// A persistent yarn–yarn contact: two nodes on different loops that interlock and must stay about a
/// yarn diameter apart, with Coulomb friction along the crossing.
#[derive(Clone, Copy, Debug)]
pub struct Contact {
    pub a: u32,
    pub b: u32,
    /// Tether rest separation — the assembled crossing distance (at least `2 * radius`).
    pub rest: f32,
}

/// The knit pattern. Only stockinette is fully seeded here; rib/garter are variations on the same
/// grid (front/back loop alternation) exposed for the demo.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pattern {
    Stockinette,
    Rib,
    Garter,
}

/// A built knit patch: rest geometry plus the static element and contact lists. Dynamic state
/// (positions, velocities) lives in the solver; this is the unchanging structure.
#[derive(Clone, Debug)]
pub struct Fabric {
    pub gauge: Gauge,
    pub cols: usize,
    pub rows: usize,
    /// Rest node positions, `cols * rows * SEG` of them, in yarn order.
    pub rest: Vec<Vec3>,
    pub stretch: Vec<Stretch>,
    pub bend: Vec<Bend>,
    pub contacts: Vec<Contact>,
    /// True for nodes belonging to a stitch on the outer ring of the patch (free edges).
    pub boundary: Vec<bool>,
    /// Unit directions of the two fabric axes: course (+x, along a row) and wale (+y, up a column).
    pub course_dir: Vec3,
    pub wale_dir: Vec3,
}

impl Fabric {
    pub fn node_count(&self) -> usize {
        self.rest.len()
    }

    /// Global index of the first of a stitch's `SEG` nodes. Accounts for the serpentine yarn order
    /// (even rows run left→right, odd rows right→left), so callers can address stitches by `(col,
    /// row)` without knowing the traversal.
    pub fn stitch_base(&self, col: usize, row: usize) -> usize {
        let within = if row % 2 == 0 {
            col
        } else {
            self.cols - 1 - col
        };
        (row * self.cols + within) * SEG
    }

    /// Nodes on the four edges, for the curl and anisotropy measurements: `(bottom, top, left,
    /// right)` — bottom/top are the course (first/last) rows, left/right the wale (first/last) cols.
    pub fn edges(&self) -> Edges {
        let mut e = Edges::default();
        for col in 0..self.cols {
            push_stitch(&mut e.bottom, self.stitch_base(col, 0));
            push_stitch(&mut e.top, self.stitch_base(col, self.rows - 1));
        }
        for row in 0..self.rows {
            push_stitch(&mut e.left, self.stitch_base(0, row));
            push_stitch(&mut e.right, self.stitch_base(self.cols - 1, row));
        }
        e
    }
}

#[derive(Default, Debug, Clone)]
pub struct Edges {
    pub bottom: Vec<u32>,
    pub top: Vec<u32>,
    pub left: Vec<u32>,
    pub right: Vec<u32>,
}

fn push_stitch(v: &mut Vec<u32>, base: usize) {
    for k in 0..SEG {
        v.push((base + k) as u32);
    }
}

/// Build a `cols × rows` stockinette patch (see module docs). The yarn is seeded in its rest loop
/// shape; the returned fabric is at rest (no dynamics yet).
pub fn stockinette(cols: usize, rows: usize, gauge: Gauge) -> Fabric {
    assert!(
        cols >= 2 && rows >= 2,
        "a patch needs at least 2×2 stitches"
    );
    let n = cols * rows * SEG;
    let mut rest = Vec::with_capacity(n);

    // Emit stitch loops in serpentine order so the yarn is a single continuous polyline.
    for row in 0..rows {
        let dir = if row % 2 == 0 { 1.0 } else { -1.0 };
        let cols_iter: Vec<usize> = if row % 2 == 0 {
            (0..cols).collect()
        } else {
            (0..cols).rev().collect()
        };
        for &col in &cols_iter {
            let centre = vec3(
                col as f32 * gauge.stitch_w,
                row as f32 * gauge.stitch_h,
                0.0,
            );
            rest.extend_from_slice(&loop_curve(centre, &gauge, dir));
        }
    }

    // Stretch along the yarn: consecutive nodes in emission (= yarn) order.
    let mut stretch = Vec::with_capacity(n - 1);
    for a in 0..n - 1 {
        let rest_len = (rest[a + 1] - rest[a]).len();
        stretch.push(Stretch {
            a: a as u32,
            b: (a + 1) as u32,
            rest: rest_len,
        });
    }

    // Bending over consecutive triples, resting at the seeded curvature.
    let mut bend = Vec::with_capacity(n.saturating_sub(2));
    for b in 1..n - 1 {
        let rest_angle = turn_angle(rest[b - 1], rest[b], rest[b + 1]);
        bend.push(Bend {
            a: (b - 1) as u32,
            b: b as u32,
            c: (b + 1) as u32,
            rest_angle,
        });
    }

    // Persistent interlock contacts: each loop's head against the two feet of the loop above it.
    let mut contacts = Vec::new();
    let rest_sep = 2.0 * gauge.radius;
    let mut fab = Fabric {
        gauge,
        cols,
        rows,
        rest,
        stretch,
        bend,
        contacts: Vec::new(),
        boundary: Vec::new(),
        course_dir: vec3(1.0, 0.0, 0.0),
        wale_dir: vec3(0.0, 1.0, 0.0),
    };
    for row in 0..rows - 1 {
        for col in 0..cols {
            let lo = fab.stitch_base(col, row);
            let up = fab.stitch_base(col, row + 1);
            let head = lo + HEAD_K;
            for foot in [FOOT_A_K, FOOT_B_K] {
                let b = up + foot;
                // The tether rest is the *assembled* crossing distance (floored at a yarn diameter),
                // so the interlock starts at equilibrium — no pre-stress to relax violently — and the
                // two-sided contact simply resists the loops drifting from their knitted arrangement.
                let rest = (fab.rest[head] - fab.rest[b]).len().max(rest_sep);
                contacts.push(Contact {
                    a: head as u32,
                    b: b as u32,
                    rest,
                });
            }
        }
    }
    fab.contacts = contacts;

    // Boundary tags: any node of a stitch on the outer ring.
    let mut boundary = vec![false; n];
    for row in 0..rows {
        for col in 0..cols {
            if row == 0 || row == rows - 1 || col == 0 || col == cols - 1 {
                let base = fab.stitch_base(col, row);
                for k in 0..SEG {
                    boundary[base + k] = true;
                }
            }
        }
    }
    fab.boundary = boundary;
    fab
}

/// Turning angle at `b` along the polyline `a → b → c`, in `[0, π]`.
pub fn turn_angle(a: Vec3, b: Vec3, c: Vec3) -> f32 {
    let (u, lu) = (b - a).dir_len();
    let (v, lv) = (c - b).dir_len();
    if lu < 1e-9 || lv < 1e-9 {
        return 0.0;
    }
    u.dot(v).clamp(-1.0, 1.0).acos()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_and_continuity() {
        let g = Gauge::default();
        let f = stockinette(6, 5, g);
        assert_eq!(f.node_count(), 6 * 5 * SEG);
        // One continuous yarn ⇒ exactly node_count-1 stretch elements.
        assert_eq!(f.stretch.len(), f.node_count() - 1);
        assert_eq!(f.bend.len(), f.node_count() - 2);
        // Two interlock contacts per stitch that has a row above it.
        assert_eq!(f.contacts.len(), 2 * 6 * (5 - 1));
    }

    #[test]
    fn stitch_base_addressing_is_serpentine() {
        let g = Gauge::default();
        let f = stockinette(4, 3, g);
        // Row 0 runs left→right: col 0 is the first stitch.
        assert_eq!(f.stitch_base(0, 0), 0);
        assert_eq!(f.stitch_base(3, 0), 3 * SEG);
        // Row 1 runs right→left: col 3 is the first stitch of that row.
        assert_eq!(f.stitch_base(3, 1), 4 * SEG);
        assert_eq!(f.stitch_base(0, 1), (4 + 3) * SEG);
    }

    #[test]
    fn interlock_contacts_are_short() {
        // At rest, the seeded geometry should place interlocking head/foot pairs within a few yarn
        // diameters — otherwise the persistent-contact assumption (no search) would be wrong.
        let g = Gauge::default();
        let f = stockinette(5, 5, g);
        let mut within = 0;
        for c in &f.contacts {
            let d = (f.rest[c.a as usize] - f.rest[c.b as usize]).len();
            if d < 6.0 * g.radius {
                within += 1;
            }
        }
        assert!(
            within as f32 > 0.8 * f.contacts.len() as f32,
            "most interlock pairs should start close: {within}/{}",
            f.contacts.len()
        );
    }

    #[test]
    fn boundary_ring_tagged() {
        let g = Gauge::default();
        let f = stockinette(4, 4, g);
        // Interior stitch (1,1) is not boundary; corner (0,0) is.
        assert!(!f.boundary[f.stitch_base(1, 1)]);
        assert!(f.boundary[f.stitch_base(0, 0)]);
    }
}
