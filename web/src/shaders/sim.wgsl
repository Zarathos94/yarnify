// Yarn-level knit simulation — the compute half. This is the exact solver the CPU reference in the
// `knit` crate runs, transliterated to WGSL: stretch, discrete-rod bending about a rest curvature,
// one-sided contact repulsion, gravity, and a damped symplectic step with velocity-filter friction.
// The same file is executed headless by the native `knit gpucheck` gate, so what the browser runs is
// what the gate proves.
//
// Forces are accumulated with fixed-point integer atomics (the only atomics WGSL has), so many yarn
// elements can scatter into a shared node without a race — the key to yarn-level contact on the GPU.

struct Params {
  dt: f32,
  damping: f32,
  k_stretch: f32,
  k_bend: f32,
  rest_curl: f32,
  k_contact: f32,
  gravity: f32,
  inv_mass: f32,
  friction: f32,
  fixed_scale: f32,
  inv_fixed: f32,
  floor_y: f32, // ground plane; nodes are clamped above it. A very negative value disables it.
  n_nodes: u32,
  n_stretch: u32,
  n_bend: u32,
  n_contact: u32,
};

struct Stretch { a: u32, b: u32, rest: f32, _pad: f32, };
struct Bend { a: u32, b: u32, c: u32, rest_angle: f32, };
// `alive` (1 = interlocked, 0 = released) lets the host unknit a row: releasing a crossing's contact
// frees the loops that were held through it, so a run ladders down from a pulled loose end.
struct Contact { a: u32, b: u32, rest: f32, alive: f32, };

@group(0) @binding(0) var<uniform> P: Params;
// pos: xyz position, w = pin flag (>0.5 means held at `pin` target).
@group(0) @binding(1) var<storage, read_write> pos: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> vel: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> frc: array<atomic<i32>>; // 3 per node, fixed-point
@group(0) @binding(4) var<storage, read> stretch: array<Stretch>;
@group(0) @binding(5) var<storage, read> bend: array<Bend>;
@group(0) @binding(6) var<storage, read> contact: array<Contact>;
@group(0) @binding(7) var<storage, read> pin: array<vec4<f32>>; // target for pinned nodes
// Per-node render frame: 2 vec4 per node — [2i] = unit tangent, [2i+1] = a rotation-minimizing
// normal. Written by frame_pass, read by the yarn renderer so the swept tube is one continuous,
// untwisted strand across node joints instead of a chain of independently-framed segments.
@group(0) @binding(8) var<storage, read_write> frame: array<vec4<f32>>;

fn add_force(node: u32, f: vec3<f32>) {
  let base = node * 3u;
  atomicAdd(&frc[base + 0u], i32(f.x * P.fixed_scale));
  atomicAdd(&frc[base + 1u], i32(f.y * P.fixed_scale));
  atomicAdd(&frc[base + 2u], i32(f.z * P.fixed_scale));
}

fn read_force(node: u32) -> vec3<f32> {
  let base = node * 3u;
  return vec3<f32>(
    f32(atomicLoad(&frc[base + 0u])),
    f32(atomicLoad(&frc[base + 1u])),
    f32(atomicLoad(&frc[base + 2u])),
  ) * P.inv_fixed;
}

@compute @workgroup_size(64)
fn clear_force(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= P.n_nodes * 3u) { return; }
  atomicStore(&frc[i], 0);
}

@compute @workgroup_size(64)
fn stretch_pass(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= P.n_stretch) { return; }
  let s = stretch[i];
  let d = pos[s.b].xyz - pos[s.a].xyz;
  let len = length(d);
  if (len < 1e-9) { return; }
  let f = (d / len) * (P.k_stretch * (len - s.rest));
  add_force(s.a, f);
  add_force(s.b, -f);
}

@compute @workgroup_size(64)
fn bend_pass(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= P.n_bend) { return; }
  let e = bend[i];
  let d0 = pos[e.b].xyz - pos[e.a].xyz;
  let d1 = pos[e.c].xyz - pos[e.b].xyz;
  let l0 = length(d0);
  let l1 = length(d1);
  if (l0 < 1e-6 || l1 < 1e-6) { return; }
  let u = d0 / l0;
  let v = d1 / l1;
  let s = clamp(dot(u, v), -1.0, 1.0);
  let sinv = sqrt(max(1.0 - s * s, 0.0));
  if (sinv < 1e-4) { return; }
  let theta = acos(s);
  let ga = (v - u * s) * (-1.0 / l0);
  let gc = (u - v * s) * (1.0 / l1);
  let gb = -(ga + gc);
  let coef = P.k_bend * (theta - e.rest_angle * P.rest_curl) / sinv;
  add_force(e.a, ga * coef);
  add_force(e.b, gb * coef);
  add_force(e.c, gc * coef);
}

@compute @workgroup_size(64)
fn contact_pass(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= P.n_contact) { return; }
  let c = contact[i];
  if (c.alive < 0.5) { return; } // released — the loops here are free to slip apart
  let d = pos[c.b].xyz - pos[c.a].xyz;
  let len = length(d);
  if (len < 1e-9) { return; }
  // Two-sided tether: the crossing is held near its rest separation — pushed apart if the yarns
  // press together, pulled back if they drift apart — so the interlock cannot unravel into a tangle.
  // This is what keeps the stockinette an ordered, stable minimum rather than sliding into a mess.
  let f = (d / len) * (P.k_contact * (c.rest - len));
  add_force(c.a, -f);
  add_force(c.b, f);
}

@compute @workgroup_size(64)
fn integrate(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= P.n_nodes) { return; }
  var f = read_force(i);
  f.y = f.y - P.gravity / P.inv_mass; // gravity acts on mass: F = -m g ŷ; inv_mass = 1/m
  let damp = 1.0 / (1.0 + P.damping * P.dt);
  var v = (vel[i].xyz + f * P.inv_mass * P.dt) * damp;
  var x = pos[i].xyz + v * P.dt;
  // Pins live in the pin buffer (w = flag) so the host can grip a node without touching the
  // evolving position buffer — this is how grab-and-pull and unknitting drive the fabric.
  if (pin[i].w > 0.5) {
    x = pin[i].xyz;
    v = vec3<f32>(0.0);
  } else if (x.y < P.floor_y) {
    // One-sided ground contact: keep the node above the floor, kill its downward velocity, and
    // brake the tangential slide so the fabric settles and drapes rather than skating.
    x.y = P.floor_y;
    v.y = max(v.y, 0.0);
    v.x = v.x * 0.55;
    v.z = v.z * 0.55;
  }
  vel[i] = vec4<f32>(v, 0.0);
  pos[i] = vec4<f32>(x, pos[i].w);
}

// Build a per-node rotation-minimizing frame (tangent + normal) for the renderer. This runs as a
// single serial pass along the one continuous yarn so consecutive rings share a frame at each node
// — the fix for visible seams and twist between segments. The normal is parallel-transported node
// to node (double-reflection RMF), so the tube has no arbitrary spin along its length.
@compute @workgroup_size(1)
fn frame_pass() {
  let n = P.n_nodes;
  if (n < 2u) { return; }

  var t_prev = normalize(pos[1].xyz - pos[0].xyz);
  // Seed the normal with a stable axis that is not near-parallel to the tangent.
  var up = vec3<f32>(0.0, 0.0, 1.0);
  if (abs(t_prev.z) > 0.9) { up = vec3<f32>(0.0, 1.0, 0.0); }
  var nrm = normalize(cross(t_prev, up));
  frame[0] = vec4<f32>(t_prev, 0.0);
  frame[1] = vec4<f32>(nrm, 0.0);

  for (var i = 1u; i < n; i = i + 1u) {
    let a = pos[i - 1u].xyz;
    let b = pos[i].xyz;
    var tin = b - a;
    if (length(tin) < 1e-8) { tin = t_prev; } else { tin = normalize(tin); }
    var t = tin;
    if (i + 1u < n) {
      var tout = pos[i + 1u].xyz - b;
      if (length(tout) > 1e-8) { t = normalize(tin + normalize(tout)); }
    }
    if (length(t) < 1e-6) { t = t_prev; } else { t = normalize(t); }

    // Rodrigues rotation of the previous normal from t_prev onto t, then re-orthonormalize.
    let axis = cross(t_prev, t);
    let s = length(axis);
    if (s > 1e-6) {
      let u = axis / s;
      let cth = clamp(dot(t_prev, t), -1.0, 1.0);
      let ang = atan2(s, cth);
      let ca = cos(ang);
      nrm = nrm * ca + cross(u, nrm) * sin(ang) + u * dot(u, nrm) * (1.0 - ca);
    }
    nrm = normalize(nrm - t * dot(nrm, t));
    frame[2u * i] = vec4<f32>(t, 0.0);
    frame[2u * i + 1u] = vec4<f32>(nrm, 0.0);
    t_prev = t;
  }
}
