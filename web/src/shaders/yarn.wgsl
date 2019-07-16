// Yarn rendering. Each segment of the yarn polyline is drawn as an instanced swept tube — a ring of
// SIDES faces extruded from node i to node i+1 — so the fabric reads as actual rounded yarn with
// depth and shading, not flat lines. Lit with a key light, ambient, and a rim term, and shaded with
// a two-tone ply that alternates along the yarn to suggest the twist.

struct Camera {
  view_proj: mat4x4<f32>,
  eye: vec4<f32>,        // xyz eye, w unused
  light_radius: vec4<f32>, // xyz light direction, w yarn radius
  color_a: vec4<f32>,
  color_b: vec4<f32>,
};

@group(0) @binding(0) var<uniform> cam: Camera;
@group(0) @binding(1) var<storage, read> pos: array<vec4<f32>>;

const SIDES: u32 = 7u;
const TAU: f32 = 6.28318530718;

struct VOut {
  @builtin(position) clip: vec4<f32>,
  @location(0) normal: vec3<f32>,
  @location(1) color: vec3<f32>,
  @location(2) wpos: vec3<f32>,
};

@vertex
fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) seg: u32) -> VOut {
  let p0 = pos[seg].xyz;
  let p1 = pos[seg + 1u].xyz;

  let face = vi / 6u;
  let corner = vi % 6u;
  // Quad corners: A=(av=face,ring0) B=(av=face+1,ring0) C=(av=face,ring1) D=(av=face+1,ring1).
  // Two triangles: A,B,C and C,B,D.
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

  var t = p1 - p0;
  let tl = length(t);
  if (tl < 1e-6) { t = vec3<f32>(0.0, 0.0, 1.0); } else { t = t / tl; }
  // A stable frame around the segment.
  var up_ref = vec3<f32>(0.0, 0.0, 1.0);
  if (abs(t.z) > 0.9) { up_ref = vec3<f32>(0.0, 1.0, 0.0); }
  let n1 = normalize(cross(t, up_ref));
  let n2 = cross(t, n1);

  let ang = f32(av) / f32(SIDES) * TAU;
  let dir = cos(ang) * n1 + sin(ang) * n2;
  let base = select(p0, p1, ring == 1u);
  let world = base + dir * cam.light_radius.w;

  var o: VOut;
  o.clip = cam.view_proj * vec4<f32>(world, 1.0);
  o.normal = dir;
  o.wpos = world;
  // Two-tone ply: alternate colour every few segments along the yarn.
  o.color = select(cam.color_a.rgb, cam.color_b.rgb, ((seg / 2u) % 2u) == 0u);
  return o;
}

@fragment
fn fs(i: VOut) -> @location(0) vec4<f32> {
  let N = normalize(i.normal);
  let L = normalize(cam.light_radius.xyz);
  let V = normalize(cam.eye.xyz - i.wpos);
  let diff = max(dot(N, L), 0.0);
  let rim = pow(1.0 - clamp(dot(N, V), 0.0, 1.0), 2.5) * 0.35;
  let amb = 0.30;
  let shade = amb + 0.85 * diff + rim;
  return vec4<f32>(i.color * shade, 1.0);
}
