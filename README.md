# yarnify — yarn-level knit simulation, proven not asserted

A knitted fabric is not a sheet. It is one continuous strand of yarn drawn into tens of thousands
of interlocking loops, and everything that makes knitwear recognisable — the curl of a cut edge, the
wildly different stretch along a row versus up a column, the way a snag travels and a dropped stitch
ladders — comes from how those loops press and slide against one another, not from any surface.
yarnify simulates a stockinette patch **at the yarn level**, entirely in **WebGPU compute shaders**:
a serpentine yarn with a *persistent contact* precomputed at every stitch crossing (so there is no
runtime collision detection), axial stretch, discrete elastic-rod bending about a rest curvature,
one-sided contact repulsion, and velocity-filter Coulomb friction. The yarn is drawn as instanced
swept tubes, so the fabric reads as rounded strands rather than lines. Grab a loop to snag the fabric
and watch the tug travel along the yarn; pull the loose end to release interlocks and ladder a run
down a wale, unknitting the row stitch by stitch.

The hard part — contact at knit density — parallelises because many yarn elements write to the same
node, so per-element forces scatter into shared nodes with **fixed-point integer atomics**, the one
trick that makes the whole contact solve data-parallel with no serial fallback. To our knowledge it
is the first yarn-level knit simulation to run in a browser.

The point of the project is that the mechanics are done *right*, and that this is **proven, not
asserted**. The gate is behavioural: a relaxed free patch must reproduce the two signatures real knit
has and a normal-mapped triangle sheet cannot — its free edges **curl** out of plane, and its
in-plane stiffness is strongly **anisotropic** between the course and wale directions — while the
relaxation dissipates energy rather than exploding. A subtly wrong force term or sign is caught here,
and separately by a finite-difference check that the whole force law is the exact gradient of one
potential.

```
$ cargo run -p knit-cli -- check

Relaxing a 16×16 stockinette patch — 256 stitches, 2048 yarn nodes, 480 interlock contacts

  relaxed energy      866.392 → 3.035   settled max|v| 0.6609
  edge curl           course -0.072   wale -0.573
  in-plane stiffness   course 34.3   wale 3.8   anisotropy ×9.06

  [ok ] energy dissipates & patch settles
  [ok ] free edges curl out of plane
  [ok ] course/wale stiffness is anisotropic

KNIT — the patch curls and is anisotropic like real stockinette. Gate PASSED.
```

And because the browser here has no WebGPU adapter, the *exact* WGSL the browser ships is run headless
through a native `wgpu` harness and checked against this CPU reference on a real GPU — so "works on the
GPU" is demonstrated on hardware, not hoped for:

```
$ cargo run -p knit-cli -- gpucheck

gpucheck: adapter = NVIDIA GeForce RTX 5070 Laptop GPU
  [ok ] GPU force field matches the CPU reference       (max err 1.0e-3)
  [ok ] GPU trajectory tracks the CPU reference         (3.7e-3 mm / 120 steps)
  [ok ] yarn.wgsl rasterises the fabric                 (13% of the frame is yarn)
```

A full technical write-up — the stitch-mesh topology, the force law as the gradient of a single
potential, the persistent-contact formulation, the GPU parallelisation and its atomic force scatter,
the validation gate with its measured numbers, and an honest account of what the method does and does
not reproduce — is in **[`paper/yarnify.pdf`](paper/yarnify.pdf)**
([LaTeX source](paper/yarnify.tex)). See [`docs/model.md`](docs/model.md) for the equations mapped to
the code.

## The model

A knit is one yarn, discretised as an ordered list of nodes; the topology generator tiles a grid of
stockinette cells into a single serpentine strand (Yuksel et al., *Stitch Meshes*, 2012) and emits
three structured sets over the node indices:

- **Stretch** — one Hookean spring per yarn segment; stiff, because spun yarn is nearly inextensible
  and the macroscopic stretch comes from loops *unbending*, not yarn elongating.
- **Bending** — a discrete elastic-rod energy quadratic in the turning angle between consecutive
  segments, about a *rest* angle scaled by a pre-stress fraction. That pre-stress is the mechanism of
  curl: the yarn is assembled with more curvature than it wants, so a free edge that cannot balance
  the stored moment rolls out of plane. The force is the analytic angle gradient, finite-difference
  checked.
- **Persistent contacts** — one one-sided repulsion per stitch crossing, enumerated once from the
  topology and never searched for (Cirio & Otaduy, *sliding persistent contacts*, 2017). This is the
  whole of collision handling, and the reason the cost per step depends only on the fixed element
  counts — which is what makes it GPU-friendly.

Coulomb friction is a velocity filter in the integrator (Bridson et al., 2002); a damped symplectic
step advances the state. Each contact carries an `alive` flag — releasing crossings in yarn order from
a pulled loose end is what ladders a run and unknits a row.

On the GPU (`web/src/shaders/sim.wgsl`) it is five compute passes — clear, stretch, bend, contact,
integrate — with forces accumulated in integer fixed point so the many-to-one scatter is race-free and
order-independent. The yarn is rendered (`yarn.wgsl`) as procedurally-extruded swept tubes.

## Layout

```
crates/
  knit/       the core — topology, geometry, the force model, the reference integrator, the metrics.
              No deps, #![forbid(unsafe_code)], 15 native tests (incl. the finite-difference force check)
  knit-cli/   the gate: `check` (curl + anisotropy + energy), `gpucheck` (the browser WGSL headless
              through wgpu, vs the CPU reference + a render smoke-test), `plotdata` (the figure CSVs)
  knit-wasm/  wasm-bindgen surface: builds the fabric buffers the browser uploads to the GPU
web/          Vite + TypeScript + WGSL — the WebGPU app: sim compute, swept-tube render, grab/pull/unknit
paper/        the LaTeX source and compiled PDF, with the committed figure data
```

## Build

```
cargo test --workspace                 # the core, natively (15 tests)
cargo run -p knit-cli -- check         # the mechanics gate: curl + anisotropy + energy
cargo run -p knit-cli -- gpucheck      # the browser WGSL on a real GPU, vs the CPU reference
cargo run -p knit-cli -- plotdata      # regenerate the paper's figure CSVs

./scripts/build-wasm.sh                # regenerate web/src/wasm from the Rust
cd web && npm install && npm run dev    # the WebGPU app (needs a browser with a WebGPU adapter)
```

## Verification

| Layer | How | Criterion |
|---|---|---|
| Topology / geometry | `cargo test -p knit` | node/spring/contact counts; each loop's head reaches the row above |
| Force model | `cargo test -p knit` | the coded force equals the finite-difference gradient of the coded energy |
| **Mechanics** | `cargo run -p knit-cli -- check` | **relaxed patch curls, is course/wale anisotropic, and dissipates energy** |
| **Real GPU** | `cargo run -p knit-cli -- gpucheck` | the browser's WGSL matches the CPU reference; `yarn.wgsl` rasterises |
| Browser | `npm run dev` | the patch renders as yarn; grab-and-pull snags it; pulling the end unknits a row |

## Licence

MIT — see [LICENSE](LICENSE).
