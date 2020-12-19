// A ground plane for draped fabric: a large quad at the floor height that receives the yarn's
// shadow, so gravity lands the knit on something instead of dropping it into the void. Kept subtle —
// a dark surface with a faint grid and a soft radial fade into the background so it has no hard edge.

struct Camera {
  view_proj: mat4x4<f32>,
  light_vp: mat4x4<f32>,
  eye: vec4<f32>,
  light_dir: vec4<f32>,
  color_a: vec4<f32>,
  color_b: vec4<f32>,
  params: vec4<f32>,
  params2: vec4<f32>,
  floor: vec4<f32>, // xyz = centre, w = half-size
};

@group(0) @binding(0) var<uniform> cam: Camera;
@group(0) @binding(1) var shadow_map: texture_depth_2d;
@group(0) @binding(2) var shadow_samp: sampler_comparison;

struct VOut {
  @builtin(position) clip: vec4<f32>,
  @location(0) wpos: vec3<f32>,
  @location(1) local: vec2<f32>, // -1..1 across the quad
};

@vertex
fn vs(@builtin(vertex_index) vi: u32) -> VOut {
  var c = array<vec2<f32>, 6>(
    vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(-1.0, 1.0),
    vec2<f32>(-1.0, 1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
  );
  let q = c[vi];
  let size = cam.floor.w;
  let world = vec3<f32>(cam.floor.x + q.x * size, cam.floor.y, cam.floor.z + q.y * size);
  var o: VOut;
  o.clip = cam.view_proj * vec4<f32>(world, 1.0);
  o.wpos = world;
  o.local = q;
  return o;
}

fn shadow_at(wpos: vec3<f32>) -> f32 {
  if (cam.params2.y < 0.5) { return 1.0; }
  let lc = cam.light_vp * vec4<f32>(wpos, 1.0);
  let ndc = lc.xyz / lc.w;
  let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
  let inside = ndc.z <= 1.0 && uv.x >= 0.0 && uv.x <= 1.0 && uv.y >= 0.0 && uv.y <= 1.0;
  let refz = ndc.z - 0.0025;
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
  let bg = vec3<f32>(0.043, 0.05, 0.066);
  let base = vec3<f32>(0.075, 0.085, 0.105);
  // Faint grid.
  let size = cam.floor.w;
  let g = abs(fract((i.wpos.xz - cam.floor.xz) / (size * 0.08)) - 0.5);
  let line = smoothstep(0.47, 0.5, max(g.x, g.y)) * 0.10;
  var col = base + vec3<f32>(line);
  // Soft round vignette so the quad fades into the background — no hard rectangle edge.
  let r = length(i.local);
  let fade = 1.0 - smoothstep(0.55, 1.0, r);
  let sh = shadow_at(i.wpos);
  col = col * (0.35 + 0.65 * sh);
  let outc = mix(bg, col, fade);
  return vec4<f32>(outc, 1.0);
}
