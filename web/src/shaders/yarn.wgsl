// Yarn rendering. The yarn polyline is drawn as one continuous swept tube: each span between two
// nodes is subdivided (SUB) and interpolated with a Catmull-Rom spline, and the cross-section ring is
// oriented by a per-node rotation-minimizing frame (computed in sim.wgsl's frame_pass), so the tube
// reads as a single smooth strand with no seam or twist at the joints. The surface is shaded as real
// yarn: Kajiya-Kay anisotropic strand highlight along the fibre, a procedural two-ply twist with a
// darkened groove between plies, fine fibre striations, and shadow-mapped contact shadows.

struct Camera {
  view_proj: mat4x4<f32>,
  light_vp: mat4x4<f32>,   // light's view-projection, for shadow lookup
  eye: vec4<f32>,          // xyz eye
  light_dir: vec4<f32>,    // xyz direction toward the light, w = ambient level
  color_a: vec4<f32>,      // ply A
  color_b: vec4<f32>,      // ply B
  params: vec4<f32>,       // x = yarn radius, y = SUB (subdivisions/span), z = twist rate, w = SIDES
  params2: vec4<f32>,      // x = fibre freq, y = shadows on, z = ply freq, w = specular exponent
  floor: vec4<f32>,        // (unused here; kept for layout parity with floor.wgsl)
};

@group(0) @binding(0) var<uniform> cam: Camera;
@group(0) @binding(1) var<storage, read> pos: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> frame: array<vec4<f32>>; // [2i]=tangent, [2i+1]=normal
@group(0) @binding(3) var shadow_map: texture_depth_2d;
@group(0) @binding(4) var shadow_samp: sampler_comparison;

const TAU: f32 = 6.28318530718;

struct VOut {
  @builtin(position) clip: vec4<f32>,
  @location(0) wpos: vec3<f32>,
  @location(1) wnormal: vec3<f32>,   // outward ring normal
  @location(2) tangent: vec3<f32>,   // fibre direction
  @location(3) uv: vec2<f32>,        // u around the tube, v along the yarn
};

fn catmull(p0: vec3<f32>, p1: vec3<f32>, p2: vec3<f32>, p3: vec3<f32>, t: f32) -> vec3<f32> {
  let t2 = t * t;
  let t3 = t2 * t;
  return 0.5 * ((2.0 * p1)
    + (-p0 + p2) * t
    + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
    + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3);
}

@vertex
fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) inst: u32) -> VOut {
  let SUB = max(u32(cam.params.y + 0.5), 1u);
  let SIDES = max(u32(cam.params.w + 0.5), 3u);
  let n = arrayLength(&pos);

  let span = inst / SUB;
  let sub = inst % SUB;

  // Catmull-Rom control points, clamped at the ends of the strand.
  let i1 = span;
  let i2 = min(span + 1u, n - 1u);
  let i0 = select(span - 1u, 0u, span == 0u);
  let i3 = min(span + 2u, n - 1u);

  let face = vi / 6u;
  let corner = vi % 6u;
  // Quad A=(av,ring0) B=(av+1,ring0) C=(av,ring1) D=(av+1,ring1); tris A,B,C and C,B,D.
  var ring: u32 = 0u;
  var av: u32 = face;
  switch corner {
    case 0u: { ring = 0u; av = face; }
    case 1u: { ring = 0u; av = face + 1u; }
    case 2u: { ring = 1u; av = face; }
    case 3u: { ring = 1u; av = face; }
    case 4u: { ring = 0u; av = face + 1u; }
    default: { ring = 1u; av = face + 1u; }
  }

  let ta = (f32(sub) + f32(ring)) / f32(SUB); // 0..1 along this span

  let p = catmull(pos[i0].xyz, pos[i1].xyz, pos[i2].xyz, pos[i3].xyz, ta);

  // Interpolate the rotation-minimizing frame between the two nodes, then re-orthonormalize. Because
  // the shared node's frame is used identically from both adjacent spans, the tube is seamless.
  var tan = mix(frame[2u * i1].xyz, frame[2u * i2].xyz, ta);
  if (length(tan) < 1e-6) { tan = vec3<f32>(0.0, 0.0, 1.0); }
  tan = normalize(tan);
  var nrm = mix(frame[2u * i1 + 1u].xyz, frame[2u * i2 + 1u].xyz, ta);
  nrm = nrm - tan * dot(nrm, tan);
  if (length(nrm) < 1e-6) { nrm = vec3<f32>(0.0, 1.0, 0.0); }
  nrm = normalize(nrm);
  let bin = cross(tan, nrm);

  let ang = f32(av) / f32(SIDES) * TAU;
  let dir = cos(ang) * nrm + sin(ang) * bin;
  let world = p + dir * cam.params.x;

  var o: VOut;
  o.clip = cam.view_proj * vec4<f32>(world, 1.0);
  o.wpos = world;
  o.wnormal = dir;
  o.tangent = tan;
  o.uv = vec2<f32>(f32(av) / f32(SIDES), f32(span) + ta);
  return o;
}

fn shadow_at(wpos: vec3<f32>) -> f32 {
  if (cam.params2.y < 0.5) { return 1.0; }
  let lc = cam.light_vp * vec4<f32>(wpos, 1.0);
  let ndc = lc.xyz / lc.w;
  let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
  let inside = ndc.z <= 1.0 && uv.x >= 0.0 && uv.x <= 1.0 && uv.y >= 0.0 && uv.y <= 1.0;
  let refz = ndc.z - 0.0018;
  let texel = 1.0 / 2048.0;
  var s = 0.0;
  for (var dy = -1; dy <= 1; dy = dy + 1) {
    for (var dx = -1; dx <= 1; dx = dx + 1) {
      let o = vec2<f32>(f32(dx), f32(dy)) * texel;
      s = s + textureSampleCompareLevel(shadow_map, shadow_samp, clamp(uv + o, vec2<f32>(0.0), vec2<f32>(1.0)), refz);
    }
  }
  return select(1.0, s / 9.0, inside);
}

@fragment
fn fs(i: VOut) -> @location(0) vec4<f32> {
  let T = normalize(i.tangent);
  var N = normalize(i.wnormal);
  let B = normalize(cross(T, N));
  let L = normalize(cam.light_dir.xyz);
  let V = normalize(cam.eye.xyz - i.wpos);

  // Two-ply twist: a helical seam winding along the yarn. Two grooves per revolution mark where the
  // plies meet; the ply on either side takes colour A or B.
  let seam = fract(i.uv.x + i.uv.y * cam.params.z);
  let dseam = min(min(abs(seam), abs(seam - 0.5)), abs(seam - 1.0));
  let groove = 1.0 - smoothstep(0.0, 0.11, dseam);        // 1 in the crevice, 0 on the ply crown
  let plySel = step(0.5, seam);
  var col = mix(cam.color_a.rgb, cam.color_b.rgb, plySel);

  // Round each ply: tilt the shading normal across the seam so the two plies read as raised cords.
  let tilt = sin(seam * TAU * 2.0);
  N = normalize(N + B * tilt * 0.55);

  // Fine fibre striations running along the strand, breaking up the highlight.
  let fibre = 0.86 + 0.14 * sin(i.uv.x * TAU * cam.params2.x + i.uv.y * 9.0)
                   * sin(i.uv.y * cam.params2.x * 1.7 + 1.3);

  // Kajiya-Kay anisotropic strand shading: highlight where view and light make equal angle with the
  // fibre, plus a surface-normal diffuse term.
  let tl = dot(T, L);
  let tv = dot(T, V);
  let stl = sqrt(max(1.0 - tl * tl, 0.0));
  let stv = sqrt(max(1.0 - tv * tv, 0.0));
  let strandSpec = pow(max(tl * tv + stl * stv, 0.0), max(cam.params2.w, 1.0));
  let ndl = max(dot(N, L), 0.0);
  let diff = mix(ndl, stl * 0.85, 0.35);

  let sh = shadow_at(i.wpos);
  let amb = cam.light_dir.w;
  let rim = pow(1.0 - clamp(dot(N, V), 0.0, 1.0), 3.0) * 0.14;

  let lit = amb + sh * (diff * 0.95 + strandSpec * 0.55);
  var outc = col * lit * fibre * (1.0 - 0.55 * groove) + rim * sh;
  // Gentle tone curve so the highlights don't clip flat.
  outc = outc / (outc + vec3<f32>(0.55)) * 1.55;
  return vec4<f32>(outc, 1.0);
}
