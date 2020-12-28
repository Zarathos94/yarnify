//! wasm-bindgen surface for the browser demo.
//!
//! The simulation itself runs on the GPU in WGSL; this crate's job is to build the *same* knit patch
//! the native gate builds — from the shared [`knit`] core — and hand the browser the flat, GPU-ready
//! byte buffers to upload: node positions, and the static stretch / bending / contact element lists.
//! Because it reuses the core, the fabric the browser simulates is byte-for-byte the one `knit-cli`
//! relaxes and `gpucheck` verifies.

use knit::solve::Sim;
use knit::topology::{stockinette, Fabric as CoreFabric};
use knit::vec::Vec3;
use knit::{Gauge, Params};
use wasm_bindgen::prelude::*;

#[wasm_bindgen(start)]
pub fn start() {
    #[cfg(feature = "console_error_panic_hook")]
    console_error_panic_hook::set_once();
}

/// The GPU-struct byte layouts produced here (little-endian), matching `web/src/shaders/sim.wgsl`:
///   position : vec4<f32>  = x, y, z, pin_flag(0)
///   Stretch  : u32 a, u32 b, f32 rest, f32 _pad
///   Bend     : u32 a, u32 b, u32 c, f32 rest_angle
///   Contact  : u32 a, u32 b, f32 rest, f32 _pad
#[wasm_bindgen]
pub struct Fabric {
    fab: CoreFabric,
    /// Pre-relaxed node positions — the settled, ordered shape, so the browser starts from a stable
    /// knit rather than the raw pre-stressed arches and never shows a startup wobble.
    start: Vec<Vec3>,
}

#[wasm_bindgen]
impl Fabric {
    /// Build a `cols × rows` stockinette patch and relax it to its settled shape on the CPU, so the
    /// GPU sim in the browser begins at equilibrium.
    #[wasm_bindgen(constructor)]
    pub fn new(cols: usize, rows: usize) -> Fabric {
        let fab = stockinette(cols.max(2), rows.max(2), Gauge::default());
        // Relax to equilibrium before handing the fabric to the browser. Fewer steps for bigger
        // patches so "cast on" stays quick; the GPU keeps relaxing from wherever this leaves off.
        let n = fab.node_count().max(1);
        let steps = (5_000_000 / n).clamp(800, 3000);
        let mut sim = Sim::new(fab.clone(), Params::default());
        sim.relax(steps);
        Fabric { fab, start: sim.x }
    }

    pub fn node_count(&self) -> u32 {
        self.fab.node_count() as u32
    }
    pub fn stretch_count(&self) -> u32 {
        self.fab.stretch.len() as u32
    }
    pub fn bend_count(&self) -> u32 {
        self.fab.bend.len() as u32
    }
    pub fn contact_count(&self) -> u32 {
        self.fab.contacts.len() as u32
    }

    /// The two free ends of the continuous yarn — the loose ends you can pull to unknit a row.
    pub fn yarn_end_a(&self) -> u32 {
        0
    }
    pub fn yarn_end_b(&self) -> u32 {
        self.fab.node_count() as u32 - 1
    }

    pub fn radius(&self) -> f32 {
        self.fab.gauge.radius
    }

    /// `vec4<f32>` per node: position (xyz) and a pin flag (0 = free) — the pre-relaxed shape.
    pub fn positions(&self) -> Vec<u8> {
        let mut v = Vec::with_capacity(self.fab.node_count() * 16);
        for p in &self.start {
            push_f32(&mut v, p.x);
            push_f32(&mut v, p.y);
            push_f32(&mut v, p.z);
            push_f32(&mut v, 0.0);
        }
        v
    }

    pub fn stretch(&self) -> Vec<u8> {
        let mut v = Vec::with_capacity(self.fab.stretch.len() * 16);
        for s in &self.fab.stretch {
            push_u32(&mut v, s.a);
            push_u32(&mut v, s.b);
            push_f32(&mut v, s.rest);
            push_f32(&mut v, 0.0);
        }
        v
    }

    pub fn bend(&self) -> Vec<u8> {
        let mut v = Vec::with_capacity(self.fab.bend.len() * 16);
        for e in &self.fab.bend {
            push_u32(&mut v, e.a);
            push_u32(&mut v, e.b);
            push_u32(&mut v, e.c);
            push_f32(&mut v, e.rest_angle);
        }
        v
    }

    pub fn contact(&self) -> Vec<u8> {
        let mut v = Vec::with_capacity(self.fab.contacts.len() * 16);
        for c in &self.fab.contacts {
            push_u32(&mut v, c.a);
            push_u32(&mut v, c.b);
            push_f32(&mut v, c.rest);
            push_f32(&mut v, 1.0); // active (1 = interlocked); the browser releases these to unknit
        }
        v
    }

    /// Axis-aligned bounds `[minx,miny,minz, maxx,maxy,maxz]` of the rest patch, for framing the
    /// camera.
    pub fn extent(&self) -> Vec<f32> {
        let mut lo = self.start[0];
        let mut hi = self.start[0];
        for p in &self.start {
            lo = lo.min(*p);
            hi = hi.max(*p);
        }
        vec![lo.x, lo.y, lo.z, hi.x, hi.y, hi.z]
    }
}

fn push_f32(v: &mut Vec<u8>, x: f32) {
    v.extend_from_slice(&x.to_le_bytes());
}
fn push_u32(v: &mut Vec<u8>, x: u32) {
    v.extend_from_slice(&x.to_le_bytes());
}
