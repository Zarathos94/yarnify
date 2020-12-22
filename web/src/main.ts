//! Entry point: bring up WebGPU and the controls, build a knit patch, and run the fixed loop —
//! step the GPU sim and draw the yarn. Orbit the camera, or in Grab mode drag a loop to snag the
//! fabric; pull the loose end to release interlocks and unknit a row. If WebGPU is unavailable, show
//! a notice rather than a blank canvas (the sim is GPU-only by design).

import "./styles.css";
import { Knit } from "./knit.js";
import { Orbit, type Vec3 } from "./camera.js";
import { Ui } from "./ui.js";

const FOV = (50 * Math.PI) / 180;

async function main() {
  const root = document.getElementById("app");
  if (!root) throw new Error("missing #app mount");
  const ui = new Ui(root);
  const knit = new Knit();
  await knit.init(ui.canvas);

  const orbit = new Orbit();
  const fit = () => {
    const e = knit.extent;
    const cx = (e[0]! + e[3]!) / 2;
    const cy = (e[1]! + e[4]!) / 2;
    const cz = (e[2]! + e[5]!) / 2;
    orbit.target = [cx, cy, cz];
    const span = Math.max(e[3]! - e[0]!, e[4]! - e[1]!, e[5]! - e[2]!);
    orbit.distance = span * 1.6 + 20;
  };
  const rebuild = () => {
    knit.setFabric(ui.cols, ui.rows);
    fit();
  };
  ui.onReset = rebuild;
  rebuild();

  // --- interaction ---
  const canvas = ui.canvas;
  let dragging = false;
  let panning = false;
  let last = { x: 0, y: 0 };
  let grabbed: number | null = null;
  let planePoint: Vec3 = [0, 0, 0];

  const cursorRay = (cx: number, cy: number): { eye: Vec3; dir: Vec3 } => {
    const w = canvas.clientWidth;
    const h = canvas.clientHeight;
    const nx = (cx / w) * 2 - 1;
    const ny = -((cy / h) * 2 - 1);
    const eye = orbit.eye();
    const fwd = normalize(sub(orbit.target, eye));
    const right = normalize(cross(fwd, [0, 1, 0]));
    const up = cross(right, fwd);
    const th = Math.tan(FOV / 2);
    const aspect = w / h;
    const dir = normalize(add(add(fwd, scale(right, nx * th * aspect)), scale(up, ny * th)));
    return { eye, dir };
  };
  const rayToPlane = (cx: number, cy: number, point: Vec3): Vec3 => {
    const { eye, dir } = cursorRay(cx, cy);
    const n = normalize(sub(orbit.target, eye)); // plane normal = view direction
    const denom = dot(dir, n) || 1e-6;
    const t = dot(sub(point, eye), n) / denom;
    return add(eye, scale(dir, t));
  };

  canvas.addEventListener("pointerdown", (e) => {
    canvas.setPointerCapture(e.pointerId);
    last = { x: e.clientX, y: e.clientY };
    if (e.button === 2 || e.shiftKey) {
      panning = true;
    } else if (ui.mode === "grab") {
      const vp = orbit.viewProj(canvas.clientWidth / canvas.clientHeight);
      knit.readPositions().then((pos) => {
        // nearest node to the cursor in screen space
        let best = -1;
        let bestD = 26 * 26;
        for (let i = 0; i < knit.nNodes; i++) {
          const s = project(vp, pos[i * 4]!, pos[i * 4 + 1]!, pos[i * 4 + 2]!, canvas.clientWidth, canvas.clientHeight);
          if (!s) continue;
          const d = (s[0] - e.clientX) ** 2 + (s[1] - e.clientY) ** 2;
          if (d < bestD) {
            bestD = d;
            best = i;
          }
        }
        if (best >= 0) {
          grabbed = best;
          planePoint = [pos[best * 4]!, pos[best * 4 + 1]!, pos[best * 4 + 2]!];
          knit.setPin(best, planePoint);
        }
      });
    } else {
      dragging = true;
    }
  });
  canvas.addEventListener("pointermove", (e) => {
    const dx = e.clientX - last.x;
    const dy = e.clientY - last.y;
    last = { x: e.clientX, y: e.clientY };
    if (panning) {
      orbit.pan(dx, dy);
    } else if (grabbed !== null) {
      const w = rayToPlane(e.clientX, e.clientY, planePoint);
      knit.setPin(grabbed, w);
    } else if (dragging) {
      orbit.rotate(dx, dy);
    }
  });
  const endDrag = () => {
    dragging = false;
    panning = false;
    if (grabbed !== null) {
      knit.setPin(grabbed, null);
      grabbed = null;
    }
  };
  canvas.addEventListener("pointerup", endDrag);
  canvas.addEventListener("pointercancel", endDrag);
  canvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    orbit.zoom(e.deltaY > 0 ? 1.1 : 0.9);
  }, { passive: false });
  canvas.addEventListener("contextmenu", (e) => e.preventDefault());

  // --- unknit: pin the loose end, pull it away, and release interlocks from the top ---
  let unknit: { on: boolean; node: number; target: Vec3; next: number; floor: number } | null = null;
  ui.onPullEnd = () => {
    const node = knit.yarnEnds[1];
    const perRow = knit.nContact / Math.max(1, ui.rows - 1);
    knit.readPositions().then((pos) => {
      unknit = {
        on: true,
        node,
        target: [pos[node * 4]!, pos[node * 4 + 1]!, pos[node * 4 + 2]!],
        next: knit.nContact - 1,
        floor: Math.max(0, knit.nContact - Math.round(perRow * 6)), // unknit the top ~6 rows
      };
      knit.setPin(node, unknit.target);
    });
  };
  ui.onReset = () => {
    unknit = null;
    rebuild();
  };

  // --- resize ---
  const resize = () => {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.max(1, Math.round(canvas.clientWidth * dpr));
    canvas.height = Math.max(1, Math.round(canvas.clientHeight * dpr));
  };
  window.addEventListener("resize", resize);
  resize();

  // --- loop ---
  let prev = performance.now();
  let fpsT = prev;
  let frames = 0;
  const frame = (now: number) => {
    const dt = Math.min((now - prev) / 1000, 0.05);
    prev = now;
    if (unknit?.on) {
      unknit.target = [unknit.target[0] + 70 * dt, unknit.target[1] + 8 * dt, unknit.target[2] + 26 * dt];
      knit.setPin(unknit.node, unknit.target);
      for (let k = 0; k < 4 && unknit.next >= unknit.floor; k++) knit.releaseContact(unknit.next--);
    }
    knit.frame(dt, orbit, ui.params, ui.paused);
    frames++;
    if (now - fpsT > 500) {
      ui.setReadout(knit.nNodes, knit.nContact, (frames * 1000) / (now - fpsT));
      frames = 0;
      fpsT = now;
    }
    requestAnimationFrame(frame);
  };
  requestAnimationFrame(frame);
}

function project(vp: Float32Array, x: number, y: number, z: number, w: number, h: number): [number, number] | null {
  const cx = vp[0]! * x + vp[4]! * y + vp[8]! * z + vp[12]!;
  const cy = vp[1]! * x + vp[5]! * y + vp[9]! * z + vp[13]!;
  const cw = vp[3]! * x + vp[7]! * y + vp[11]! * z + vp[15]!;
  if (cw <= 0) return null;
  return [((cx / cw) * 0.5 + 0.5) * w, (1 - (cy / cw * 0.5 + 0.5)) * h];
}

const add = (a: Vec3, b: Vec3): Vec3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const sub = (a: Vec3, b: Vec3): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const scale = (a: Vec3, s: number): Vec3 => [a[0] * s, a[1] * s, a[2] * s];
const dot = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a: Vec3, b: Vec3): Vec3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
function normalize(a: Vec3): Vec3 {
  const l = Math.hypot(a[0], a[1], a[2]) || 1;
  return [a[0] / l, a[1] / l, a[2] / l];
}

main().catch((err) => {
  const root = document.getElementById("app");
  if (root) {
    root.innerHTML = `<div class="notice"><div><h2>WebGPU required</h2><p>${String(
      err,
    )}<br><br>yarnify runs the yarn-level physics entirely in WebGPU compute shaders — there is no CPU fallback by design. Try a recent Chrome or Edge, or a Chromium-based browser with a working GPU.</p></div></div>`;
  }
  // eslint-disable-next-line no-console
  console.error(err);
});
