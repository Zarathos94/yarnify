//! The control surface: fabric size, yarn material, forces, colour, and the grab/unknit interaction
//! — with a live readout so the physics is legible. Pure DOM, instrument aesthetic (monospace data,
//! hairline sections), matching the sibling showcases.

import type { KnitParams } from "./knit.js";

function el<K extends keyof HTMLElementTagNameMap>(tag: K, cls?: string, text?: string): HTMLElementTagNameMap[K] {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text !== undefined) n.textContent = text;
  return n;
}

export class Ui {
  readonly canvas: HTMLCanvasElement;
  readonly params: KnitParams;
  paused = false;
  mode: "orbit" | "grab" = "orbit";
  cols = 30;
  rows = 34;
  onReset: () => void = () => {};
  onPullEnd: () => void = () => {};

  private readout: { nodes: HTMLElement; contacts: HTMLElement; fps: HTMLElement };

  constructor(root: HTMLElement) {
    root.classList.add("yz-root");
    this.params = {
      kStretch: 800,
      kBend: 6,
      restCurl: 0.55,
      kContact: 250,
      friction: 0.3,
      gravity: 0,
      damping: 10,
      mass: 5e-3,
      sub: 4,
      colorA: [0.86, 0.55, 0.34],
      colorB: [0.73, 0.42, 0.26],
    };

    const stage = el("div", "stage");
    this.canvas = el("canvas", "scene");
    stage.append(this.canvas);
    const metrics = el("div", "metrics");
    const m = (k: string) => {
      const wrap = el("div", "metric");
      wrap.append(el("span", "k", k));
      const v = el("span", "v", "—");
      wrap.append(v);
      metrics.append(wrap);
      return v;
    };
    this.readout = { nodes: m("Yarn nodes"), contacts: m("Contacts"), fps: m("FPS") };
    stage.append(metrics);
    stage.append(el("div", "hint2", "drag to orbit · right-drag (or shift-drag) to pan · scroll to zoom · Grab: drag a loop to snag it"));

    const rail = el("div", "rail");
    const mast = el("div", "mast");
    const mrow = el("div", "mast-row");
    mrow.append(el("span", "mast-logo", "❋"), el("span", "mast-word", "YARNIFY"), el("span", "mast-tag", "knit lab"));
    mast.append(mrow, el("div", "mast-desc", "A sweater as tens of thousands of interlocking yarn loops — persistent contact, friction and stretch, simulated at the yarn level on the GPU."));
    const body = el("div", "rail-body");

    body.append(section("01", "Fabric"));
    body.append(
      slider("Stitches wide", 6, 60, this.cols, 1, "", (v) => (this.cols = Math.round(v))),
      slider("Courses tall", 6, 60, this.rows, 1, "", (v) => (this.rows = Math.round(v))),
    );
    const newBtn = el("button", "btn", "Cast on (rebuild)");
    newBtn.addEventListener("click", () => this.onReset());
    const bwrap = el("div", "buttons");
    bwrap.append(newBtn);
    body.append(bwrap);

    body.append(section("02", "Yarn"));
    body.append(
      slider("Stretch stiffness", 100, 2000, 800, 50, "", (v) => (this.params.kStretch = v)),
      slider("Bending", 0.5, 30, 6, 0.5, "", (v) => (this.params.kBend = v)),
      slider("Contact", 50, 800, 250, 25, "", (v) => (this.params.kContact = v)),
      slider("Friction", 0, 1, 0.3, 0.05, "", (v) => (this.params.friction = v)),
      slider("Yarn set (curl)", 0, 1, 0.55, 0.05, "", (v) => (this.params.restCurl = v)),
      slider("Smoothness (segments)", 1, 8, 4, 1, "", (v) => (this.params.sub = Math.round(v))),
    );

    body.append(section("03", "Forces"));
    body.append(
      slider("Gravity", 0, 4000, 0, 100, "", (v) => (this.params.gravity = v)),
      slider("Damping", 1, 30, 10, 0.5, "", (v) => (this.params.damping = v)),
    );

    body.append(section("04", "Colour"));
    body.append(
      colour("Yarn ply A", "#db8c57", (c) => (this.params.colorA = c)),
      colour("Yarn ply B", "#bb6b43", (c) => (this.params.colorB = c)),
    );

    body.append(section("05", "Interact"));
    const modeWrap = el("div", "buttons");
    const orbitBtn = el("button", "btn active", "Orbit");
    const grabBtn = el("button", "btn", "Grab");
    orbitBtn.addEventListener("click", () => {
      this.mode = "orbit";
      orbitBtn.classList.add("active");
      grabBtn.classList.remove("active");
    });
    grabBtn.addEventListener("click", () => {
      this.mode = "grab";
      grabBtn.classList.add("active");
      orbitBtn.classList.remove("active");
    });
    modeWrap.append(orbitBtn, grabBtn);
    body.append(modeWrap);
    const pullBtn = el("button", "btn wide", "Pull the loose end ↝ unknit");
    pullBtn.addEventListener("click", () => this.onPullEnd());
    body.append(pullBtn);

    body.append(section("06", "Run"));
    const runWrap = el("div", "buttons");
    const pauseBtn = el("button", "btn", "Pause");
    pauseBtn.addEventListener("click", () => {
      this.paused = !this.paused;
      pauseBtn.textContent = this.paused ? "Resume" : "Pause";
      pauseBtn.classList.toggle("active", this.paused);
    });
    runWrap.append(pauseBtn);
    body.append(runWrap);
    body.append(el("p", "hint", "Turn the yarn set to 0 for a flat, stress-free patch; raise it to watch the free edges curl like real stockinette. Add gravity to drape it, then Grab and drag a loop to snag the fabric, or pull the loose end to unknit a row."));

    rail.append(mast, body);
    root.append(stage, rail);
  }

  setReadout(nodes: number, contacts: number, fps: number): void {
    this.readout.nodes.textContent = nodes.toLocaleString();
    this.readout.contacts.textContent = contacts.toLocaleString();
    this.readout.fps.textContent = fps.toFixed(0);
  }
}

function section(n: string, text: string): HTMLElement {
  const s = el("div", "section", text);
  s.dataset.n = n;
  return s;
}

function slider(label: string, min: number, max: number, value: number, step: number, unit: string, onInput: (v: number) => void): HTMLElement {
  const decimals = (String(step).split(".")[1] ?? "").length;
  const clamp = (v: number) => Number(Math.min(max, Math.max(min, v)).toFixed(decimals));
  const wrap = el("div", "ctl");
  const top = el("div", "ctl-top");
  const name = el("span", "ctl-name", label);
  const stepper = el("div", "stepper");
  const minus = el("button", "step", "−");
  minus.type = "button";
  const num = el("input", "stepval");
  num.type = "number";
  num.value = String(value);
  const plus = el("button", "step", "+");
  plus.type = "button";
  stepper.append(minus, num, plus);
  top.append(name, stepper, el("span", "ctl-unit", unit));
  const range = el("input");
  range.type = "range";
  range.min = String(min);
  range.max = String(max);
  range.step = String(step);
  range.value = String(value);
  const apply = (v: number, keepText = false) => {
    const c = clamp(v);
    range.value = String(c);
    if (!keepText) num.value = String(c);
    onInput(c);
  };
  range.addEventListener("input", () => apply(Number(range.value)));
  minus.addEventListener("click", () => apply(Number(range.value) - step));
  plus.addEventListener("click", () => apply(Number(range.value) + step));
  num.addEventListener("input", () => {
    const r = Number(num.value);
    if (!Number.isNaN(r)) apply(r, true);
  });
  num.addEventListener("blur", () => apply(Number(num.value) || min));
  wrap.append(top, range);
  return wrap;
}

function colour(label: string, hex: string, onInput: (c: [number, number, number]) => void): HTMLElement {
  const wrap = el("div", "ctl-row");
  wrap.append(el("span", "ctl-name", label));
  const input = el("input", "swatch");
  input.type = "color";
  input.value = hex;
  input.addEventListener("input", () => onInput(hexRgb(input.value)));
  wrap.append(input);
  onInput(hexRgb(hex));
  return wrap;
}

function hexRgb(hex: string): [number, number, number] {
  const n = parseInt(hex.slice(1), 16);
  return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255];
}
