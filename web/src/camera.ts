//! A minimal column-major 4×4 matrix and an orbit camera — just enough to frame the knit patch,
//! with a WebGPU-convention perspective (clip-space z in [0, 1]). No matrix library for four
//! functions.

export type Mat4 = Float32Array;
export type Vec3 = [number, number, number];

export function perspective(fovy: number, aspect: number, near: number, far: number): Mat4 {
  const f = 1 / Math.tan(fovy / 2);
  const nf = 1 / (near - far);
  // prettier-ignore
  return new Float32Array([
    f / aspect, 0, 0, 0,
    0, f, 0, 0,
    0, 0, far * nf, -1,
    0, 0, near * far * nf, 0,
  ]);
}

/** Orthographic projection (WebGPU clip-space z in [0, 1]) — used to frame the shadow light. */
export function ortho(half: number, near: number, far: number): Mat4 {
  const nf = 1 / (near - far);
  // prettier-ignore
  return new Float32Array([
    1 / half, 0, 0, 0,
    0, 1 / half, 0, 0,
    0, 0, nf, 0,
    0, 0, near * nf, 1,
  ]);
}

export function lookAt(eye: Vec3, target: Vec3, up: Vec3): Mat4 {
  const z = norm(sub(eye, target));
  const x = norm(cross(up, z));
  const y = cross(z, x);
  // prettier-ignore
  return new Float32Array([
    x[0], y[0], z[0], 0,
    x[1], y[1], z[1], 0,
    x[2], y[2], z[2], 0,
    -dot(x, eye), -dot(y, eye), -dot(z, eye), 1,
  ]);
}

export function mul(a: Mat4, b: Mat4): Mat4 {
  const o = new Float32Array(16);
  for (let c = 0; c < 4; c++) {
    for (let r = 0; r < 4; r++) {
      let s = 0;
      for (let k = 0; k < 4; k++) s += a[k * 4 + r]! * b[c * 4 + k]!;
      o[c * 4 + r] = s;
    }
  }
  return o;
}

/** Orbit camera: yaw/pitch around a target at a distance. */
export class Orbit {
  yaw = 0.6;
  pitch = 0.35;
  distance = 90;
  target: Vec3 = [0, 0, 0];

  eye(): Vec3 {
    const cp = Math.cos(this.pitch);
    return [
      this.target[0] + this.distance * cp * Math.sin(this.yaw),
      this.target[1] + this.distance * Math.sin(this.pitch),
      this.target[2] + this.distance * cp * Math.cos(this.yaw),
    ];
  }

  viewProj(aspect: number): Mat4 {
    const p = perspective((50 * Math.PI) / 180, aspect, 0.5, this.distance * 6 + 200);
    const v = lookAt(this.eye(), this.target, [0, 1, 0]);
    return mul(p, v);
  }

  rotate(dx: number, dy: number) {
    this.yaw -= dx * 0.005;
    this.pitch = clamp(this.pitch + dy * 0.005, -1.4, 1.4);
  }

  zoom(factor: number) {
    this.distance = clamp(this.distance * factor, 4, 1200);
  }

  /** Slide the look-at target in the camera's screen plane (drag-to-pan), scaled by distance so it
   *  tracks the cursor at any zoom. */
  pan(dx: number, dy: number) {
    const cp = Math.cos(this.pitch);
    const sp = Math.sin(this.pitch);
    const sy = Math.sin(this.yaw);
    const cy = Math.cos(this.yaw);
    const fwd: Vec3 = [-cp * sy, -sp, -cp * cy]; // eye → target
    const right = norm([-fwd[2], 0, fwd[0]]);
    const up = cross(right, fwd);
    const k = this.distance * 0.0016;
    this.target = [
      this.target[0] + (-dx * right[0] + dy * up[0]) * k,
      this.target[1] + (-dx * right[1] + dy * up[1]) * k,
      this.target[2] + (-dx * right[2] + dy * up[2]) * k,
    ];
  }
}

const sub = (a: Vec3, b: Vec3): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const dot = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a: Vec3, b: Vec3): Vec3 => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];
function norm(a: Vec3): Vec3 {
  const l = Math.hypot(a[0], a[1], a[2]) || 1;
  return [a[0] / l, a[1] / l, a[2] / l];
}
const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));
