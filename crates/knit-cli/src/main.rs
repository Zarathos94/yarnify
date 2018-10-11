//! The correctness gate.
//!
//! A knit simulator that merely draws tubes is a puppet; the test that it is *knit* is behavioural.
//! `check` relaxes a free stockinette patch and measures the two things a real knit does and a
//! normal-mapped sheet cannot: its free edges **curl** out of plane (course and wale edges rolling
//! opposite ways), and its in-plane stiffness is strongly **anisotropic** between course and wale.
//! It also confirms the relaxation dissipates energy rather than exploding. Green here, or the build
//! is not done — the analogue of the sibling repos' RDS-decode and NEES gates.

use knit::geom::SEG;
use knit::metrics::{anisotropy, curl, energy, Anisotropy, Curl};
use knit::{stockinette, Gauge, Params, Sim};

fn main() {
    let cmd = std::env::args().nth(1).unwrap_or_else(|| "check".into());
    let ok = match cmd.as_str() {
        "check" => check(),
        other => {
            eprintln!("knit — yarn-level knit gate\nusage: knit <check|gpucheck|plotdata>\nunknown: {other}");
            std::process::exit(2);
        }
    };
    if !ok {
        std::process::exit(1);
    }
}

fn check() -> bool {
    let cols = 16;
    let rows = 16;
    let gauge = Gauge::default();
    let p = Params::default();
    let nodes = cols * rows * SEG;
    println!(
        "Relaxing a {cols}×{rows} stockinette patch — {} stitches, {nodes} yarn nodes, {} interlock contacts\n",
        cols * rows,
        2 * cols * (rows - 1)
    );

    let mut sim = Sim::new(stockinette(cols, rows, gauge), p);
    let e0 = energy(&sim).total();
    let steps = 12000;
    let mut peak = 0.0_f32;
    for k in 0..steps {
        sim.step();
        peak = peak.max(energy(&sim).total());
        if k % 2000 == 1999 {
            let e = energy(&sim);
            println!(
                "  step {:>5}   E {:>8.3}  (stretch {:.2} bend {:.2} contact {:.2})   max|v| {:.4}",
                k + 1,
                e.total(),
                e.stretch,
                e.bend,
                e.contact,
                sim.max_speed()
            );
        }
    }
    let e1 = energy(&sim).total();
    let c: Curl = curl(&sim.fab, &sim.x);
    let a: Anisotropy = anisotropy(&sim.fab, &p, 0.1);

    println!(
        "\n  relaxed energy      {e0:.3} → {e1:.3}   (peak {peak:.3})   settled max|v| {:.4}",
        sim.max_speed()
    );
    println!(
        "  edge curl           course {:+.3}   wale {:+.3}   (opposed: {})",
        c.course,
        c.wale,
        c.opposed()
    );
    println!(
        "  in-plane stiffness   course {:.1}   wale {:.1}   anisotropy ×{:.2}",
        a.course, a.wale, a.ratio
    );

    // Gate criteria.
    let dissipative = e1 <= e0 + 1e-2 && e1.is_finite();
    let settled = sim.max_speed() < 1.0;
    let curls = c.magnitude() > 0.15 * gauge.radius; // edges leave the plane appreciably
    let anisotropic = a.ratio > 1.5 && a.course.is_finite() && a.wale.is_finite();

    println!();
    check_line("energy dissipates & patch settles", dissipative && settled);
    check_line("free edges curl out of plane", curls);
    check_line("course/wale stiffness is anisotropic", anisotropic);

    let ok = dissipative && settled && curls && anisotropic;
    println!(
        "\n{}",
        if ok {
            "KNIT — the patch curls and is anisotropic like real stockinette. Gate PASSED."
        } else {
            "NOT KNIT — the patch does not reproduce stockinette mechanics. Gate FAILED."
        }
    );
    ok
}

fn check_line(label: &str, ok: bool) {
    println!("  [{}] {label}", if ok { "ok " } else { "OUT" });
}
