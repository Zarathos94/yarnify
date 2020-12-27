# The yarnify model, worked

This is the code-facing companion to `paper/yarnify.tex`: the equations the `knit` crate implements,
in the order the solver evaluates them, with the parameter values it ships and the tests that keep
them honest. The paper has the derivations, the related work, and the figures; this file is the map
from the maths to the functions.

## State

The fabric is one yarn, discretised as an ordered list of nodes `x[0..N]`, each `x[i] ∈ R³`, joined
consecutively by segments. Each node carries a velocity `v[i]` and a fixed mass `m`. The topology
generator (`topology.rs`) emits three structured sets over the node indices:

- **stretch** — one spring per segment `(i, i+1)`, rest length from the initial geometry;
- **bend** — one triple `(i-1, i, i+1)` per interior node, with a rest turning angle;
- **contacts** — one pair `(a, b)` per stitch crossing, precomputed, never searched for at run time.

A `16×16` stockinette patch has `N = 2048` nodes, `2032` stretch springs, `~2000` bend triples, and
`480` contacts (`2·W·(H-1)`).

## Forces are the gradient of one potential

Every conservative term is coded as both an **energy** and a **force**, and the force is literally the
analytic gradient of the energy:

```
f(x) = -∇U(x),   U = U_stretch + U_bend + U_contact + U_grav
```

`model.rs::forces` accumulates the forces; `model.rs::potential` accumulates the matching energies.
They are checked against each other by `force_matches_negative_energy_gradient`, which finite-
differences the coded energy and asserts it equals the coded force for every degree of freedom. A
wrong sign or a dropped term fails that test immediately. Friction (the one non-conservative effect)
is a velocity filter in the integrator, not a term of `U`.

### Stretch (`add_stretch`)

For a spring with rest length `ℓ₀`, `d = x[b] - x[a]`, `ℓ = |d|`:

```
U_stretch = ½ k_s (ℓ - ℓ₀)²
f_a = k_s (ℓ - ℓ₀) d/ℓ,   f_b = -f_a
```

`k_s = 800`. Stiff because spun yarn is nearly inextensible; the fabric's macroscopic stretch comes
from loops **unbending**, not yarn elongating, so the exact value barely moves the large-scale
response as long as it is large.

### Bending about a rest curvature (`add_bend`)

The shape memory that makes a loop hold its arch. For a triple `(a, b, c)` with segment vectors
`d0 = x[b]-x[a]`, `d1 = x[c]-x[b]`, lengths `ℓ0, ℓ1`, unit tangents `u = d0/ℓ0`, `v = d1/ℓ1`,
`s = clamp(u·v, -1, 1)`, turning angle `θ = acos(s)`:

```
U_bend = ½ k_b (θ - κ θ₀)²
```

with `k_b = 6` and the **pre-stress fraction** `κ = 0.55` (`rest_curl`). The yarn is assembled with
turning angle `θ₀` but only *wants* `κ θ₀`, so it carries a stored bending moment everywhere; where a
free edge cannot balance it, the patch rolls out of plane — that is the curl. `κ = 1` gives a flat,
dead patch.

The force is the analytic gradient (derived in Appendix A of the paper). With `sinθ = √(1-s²)`:

```
ga = (v - s·u) · (-1/ℓ0)
gc = (u - s·v) · ( 1/ℓ1)
gb = -(ga + gc)
coef = k_b (θ - κ θ₀) / sinθ
f_a = -coef·ga·... → in code: f_• = coef · g•   (sign folded into g)
```

The `1/sinθ` is guarded: if `sinθ < 1e-4` (a straight joint, bending direction undefined) the term is
skipped — correct, because the energy is flat there to first order.

### Two-sided contact tether (`add_contact`)

Each precomputed crossing `(a, b)` is held near a rest separation `d_c` by a **two-sided** tether —
it pushes the yarns apart if they press together and pulls them back if they drift apart:

```
ℓ = |x[b] - x[a]|
U_contact = ½ k_c (d_c - ℓ)²
f_a = -k_c (d_c - ℓ) d/ℓ,   f_b = -f_a
```

`k_c = 250`. `d_c` is set per crossing to its **assembled** distance (floored at `2r`) in
`topology.rs`, so the interlock starts at equilibrium — no pre-stress to relax violently. This is the
change that makes it behave like knit: a purely one-sided repulsion (active only when `ℓ < d_c`) lets
the interlocked loops slide freely once separated, so the pre-stressed patch **drifts into a
disordered tangle** over a few thousand steps; the two-sided tether makes the assembled stockinette a
stable, ordered minimum (the loops can deform and the edges curl, but the weave can't come apart). It
is the penalty analogue of the topological fact that threaded loops can't pass through one another,
which the model doesn't otherwise enforce (no self-collision). Because contacts are enumerated once
from the topology, this is still the *whole* of collision handling — no broad phase, no proximity
query — so cost depends only on the fixed element counts (GPU-friendly).

Each contact carries an `alive` flag. Setting it to 0 removes the crossing from the pass; sweeping it
off from a pulled loose end ladders a run down a wale and unknits the row (`solve.rs`, and the browser
`releaseContact`).

### Gravity

`U_grav = Σ m g y_i`, constant force `-m g ŷ`. Off for the mechanics gate (relaxed shape is the yarn
alone), on for interactive drape.

## Integration (`solve.rs::step`)

Damped semi-implicit (symplectic) Euler, damping applied implicitly so it is unconditionally stable
in the damping term:

```
v[i] ← (v[i] + (h/m)·f[i]) / (1 + β·h)
x[i] ← x[i] + h·v[i]
```

then the velocity-filter friction pass, then pins (a pinned node overwrites `x[i]` with its target and
zeros its velocity). `β = 10`, `m = 5e-3`, `h = 1/1500` (a little more damping than a pure-repulsion
model needs, to settle the stiffer bending/tether balance). The stiffest element (`k_s = 800`) gives
`ω = √(k_s/m) ≈ 400`, so `ω·h ≈ 0.27`, comfortably inside the explicit stability region; the implicit
damping widens the margin. The browser takes ~22 sub-steps per displayed frame.

## Coulomb friction (velocity filter)

Applied per compressed contact after the velocity update (Bridson-style). Split the relative velocity
`w = v[b] - v[a]` into normal (`along d`) and tangential parts; scale the tangential part by a
retention factor tied to `μ = 0.3` and the normal impulse, bounded so friction only arrests, never
reverses, the slide. It only ever *reduces* tangential kinetic energy, so it strengthens stability and
does not enter the GPU-vs-CPU discrepancy beyond the fixed-point quantum.

## The gate (`knit-cli`)

`check` (CPU reference) and `gpucheck` (browser shader on real silicon) must both be green:

1. **energy dissipates & settles** — a free `16×16` patch relaxed 12000 steps: total energy
   `866 → 430` (it plateaus — the tethers hold the loops in their arched shape), `max|v|` falls below
   threshold (`0.91`).
2. **free edges curl** — mean out-of-plane deflection of the free edges, against the interior
   mid-surface, exceeds a fraction of the yarn radius (a flat sheet reads 0). Measured: wale `-0.573`,
   course `-0.072` (radius units).
3. **course/wale anisotropy** — grip two opposite edges, pull by a fixed strain, relax, read the
   reaction; the ratio of course to wale stiffness is far above 1. Measured: `178 / 28 = ×6.42`.
4. **GPU == CPU** — `gpucheck` runs the browser's `sim.wgsl` headless through `wgpu`: force field
   matches the CPU reference to `1.1e-3` (the fixed-point quantum `1/4096`), a 120-step trajectory to
   `1.1e-3` mm, and `yarn.wgsl` rasterises the fabric (`16%` of the frame is yarn) on an RTX 5070.

## GPU parallelisation (`sim.wgsl`)

Five compute passes per sub-step over storage buffers: `clear_force`, `stretch_pass`, `bend_pass`,
`contact_pass`, `integrate`. Per-element and per-contact forces scatter into shared nodes through
**fixed-point integer atomics** (`atomicAdd` on `round(f · 4096)`), read back as `int / 4096` in the
integrate pass. Fixed point makes the accumulation order-independent and exact up to the quantum — the
property a float atomic add lacks — so the GPU force field is bitwise-reproducible and matches the CPU
to the quantisation error alone. This is the one trick that lets knit-density contact run data-parallel
with no serial fallback.

## Rendering (`yarn.wgsl`)

Each segment is expanded in the vertex shader into a swept tube: a ring of 7 vertices extruded node to
node with a stable per-segment frame, one instanced draw of `7·6` vertices per segment, so the polyline
reads as rounded yarn with no stored tube geometry. Lambert + ambient + rim shading, two-tone ply.

## What it does and does not reproduce

- **Yes:** edge curl and its dependence on pre-stress; strong course/wale anisotropy (×9); snagging;
  ladder-from-a-loose-end unknit.
- **No:** the *opposed sign* of course vs wale curl (both roll the same way here — the loop geometry is
  front/back symmetric); the physical *direction* of the anisotropy (calibration, not yet fitted to
  measured force-extension data); fully general topological unravelling (contacts destroyed *and*
  recreated anywhere) — the persistent-contact model releases but does not re-form contacts.

See `paper/yarnify.tex` §13 for the full account.
