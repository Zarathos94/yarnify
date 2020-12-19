//! The correctness gate.
//!
//! A knit simulator that merely draws tubes is a puppet; the test that it is *knit* is behavioural.
//! `check` relaxes a free stockinette patch and measures the two things a real knit does and a
//! normal-mapped sheet cannot: its free edges **curl** out of plane, and its in-plane stiffness is
//! strongly **anisotropic** between course and wale — plus that the relaxation dissipates energy
//! rather than exploding. `gpucheck` runs the browser's WGSL compute headless through wgpu and
//! checks it against this CPU reference. `plotdata` emits the CSVs behind the paper's figures.
//! Green here, or the build is not done — the analogue of the sibling repos' RDS-decode and NEES
//! gates.

mod gpu;

use knit::geom::SEG;
use knit::metrics::{anisotropy, curl, energy, Anisotropy, Curl};
use knit::{stockinette, Gauge, Params, Sim};
use std::fmt::Write as _;

fn main() {
    let cmd = std::env::args().nth(1).unwrap_or_else(|| "check".into());
    let ok = match cmd.as_str() {
        "check" => check(),
        "gpucheck" => gpu::gpucheck(),
        "plotdata" => plotdata(),
        "render" => {
            let a: Vec<String> = std::env::args().collect();
            let cols = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(18);
            let rows = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(24);
            let out = a.get(4).map(String::as_str).unwrap_or("knit.ppm");
            gpu::render(cols, rows, out)
        }
        other => {
            eprintln!("knit — yarn-level knit gate\nusage: knit <check|gpucheck|plotdata|render [cols rows out.ppm]>\nunknown: {other}");
            std::process::exit(2);
        }
    };
    if !ok {
        std::process::exit(1);
    }
}

fn check() -> bool {
    let (cols, rows) = (16, 16);
    let gauge = Gauge::default();
    let p = Params::default();
    println!(
        "Relaxing a {cols}×{rows} stockinette patch — {} stitches, {} yarn nodes, {} interlock contacts\n",
        cols * rows,
        cols * rows * SEG,
        2 * cols * (rows - 1)
    );

    let mut sim = Sim::new(stockinette(cols, rows, gauge), p);
    let e0 = energy(&sim).total();
    let steps = 12000;
    for k in 0..steps {
        sim.step();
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
        "\n  relaxed energy      {e0:.3} → {e1:.3}   settled max|v| {:.4}",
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

    let dissipative = e1 <= e0 + 1e-2 && e1.is_finite();
    let settled = sim.max_speed() < 1.0;
    let curls = c.magnitude() > 0.15 * gauge.radius;
    let anisotropic = a.ratio > 1.5 && a.course.is_finite() && a.wale.is_finite();

    println!();
    line("energy dissipates & patch settles", dissipative && settled);
    line("free edges curl out of plane", curls);
    line("course/wale stiffness is anisotropic", anisotropic);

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

/// Emit the CSV series behind the paper's figures, all real CPU-reference output.
fn plotdata() -> bool {
    let dir = "paper/figdata";
    if let Err(e) = std::fs::create_dir_all(dir) {
        eprintln!("plotdata: {e}");
        return false;
    }
    let gauge = Gauge::default();
    let p = Params::default();

    // 1. Relaxation: the pre-stress bending energy dissipating as the patch curls into shape.
    let mut sim = Sim::new(stockinette(16, 16, gauge), p);
    let mut s = String::from("step,total,bend,maxv\n");
    for k in 0..12000 {
        sim.step();
        if k % 100 == 0 {
            let e = energy(&sim);
            let _ = writeln!(
                s,
                "{},{:.4},{:.4},{:.5}",
                k,
                e.total(),
                e.bend,
                sim.max_speed()
            );
        }
    }
    let _ = std::fs::write(format!("{dir}/relax.csv"), s);

    // 2. Anisotropy: the settled course/wale directional stiffness. Each direction grips two opposite
    // edges of a fully relaxed patch, pulls them apart by a fixed strain, relaxes to equilibrium, and
    // reads the reaction resisting the pull. The ratio of the two is the knit signature the gate
    // certifies; a strain *sweep* is not reported because at these strains the reaction is dominated
    // by the curl pre-stress, which is common to both directions and cancels in the ratio but swamps
    // any single direction's trend — so the honest, robust datum is the pair at one strain.
    let a = anisotropy(&sim.fab, &p, 0.10);
    let mut s = String::from("direction,stiffness\n");
    let _ = writeln!(s, "course,{:.2}", a.course);
    let _ = writeln!(s, "wale,{:.2}", a.wale);
    let _ = std::fs::write(format!("{dir}/anisotropy.csv"), s);

    // 3. Density scaling: CPU cost per step against stitch count.
    let mut s = String::from("stitches,nodes,contacts,ms_per_step\n");
    for &sz in &[8usize, 16, 24, 32, 48, 64] {
        let fab = stockinette(sz, sz, gauge);
        let (nodes, cont) = (fab.node_count(), fab.contacts.len());
        let mut sim = Sim::new(fab, p);
        sim.relax(20);
        let t0 = std::time::Instant::now();
        let steps = 100;
        sim.relax(steps);
        let ms = t0.elapsed().as_secs_f64() * 1000.0 / steps as f64;
        let _ = writeln!(s, "{},{},{},{:.4}", sz * sz, nodes, cont, ms);
    }
    let _ = std::fs::write(format!("{dir}/scaling.csv"), s);

    println!("wrote relax.csv, anisotropy.csv, scaling.csv to {dir}/");
    true
}

fn line(label: &str, ok: bool) {
    println!("  [{}] {label}", if ok { "ok " } else { "OUT" });
}
