//! WebGPU orchestration: build the knit patch from the shared Rust core (via wasm), upload it, run
//! the sim.wgsl compute passes each frame, and draw the yarn as one continuous, shaded, shadow-cast
//! swept tube with yarn.wgsl (+ a ground plane with floor.wgsl). One class, mirroring the structure
//! of the sibling MLS-MPM showcase. The heavy contact-at-density physics is all on the GPU.

import init, { Fabric } from "./wasm/knit_wasm.js";
import wasmUrl from "./wasm/knit_wasm_bg.wasm?url";
import simWgsl from "./shaders/sim.wgsl?raw";
import yarnWgsl from "./shaders/yarn.wgsl?raw";
import floorWgsl from "./shaders/floor.wgsl?raw";
import { Orbit, lookAt, mul, ortho, type Vec3 } from "./camera.js";

const FIXED = 4096.0;
const WG = 64;
const SIDES = 12; // cross-section facets — round enough to read as yarn, not a prism
const SHADOW = 2048; // shadow-map resolution
const TWIST = 2.4; // ply twist rate along the yarn
const FIBRE = 34.0; // fibre-striation frequency
const SPEC = 26.0; // strand specular exponent
// The physics keeps the yarn thin (radius 0.9 sets the contact spacing), but real knit packs the
// strands until they touch — so the *rendered* tube is fattened to close the gaps and read as dense
// fabric rather than an open lattice. It is purely visual; the contacts are unchanged.
const RADIUS_RENDER = 2.0;
const LIGHT_DIR: Vec3 = [0.55, 1.0, 0.4];

export interface KnitParams {
  kStretch: number;
  kBend: number;
  restCurl: number;
  kContact: number;
  friction: number;
  gravity: number;
  damping: number;
  mass: number;
  sub: number; // longitudinal subdivisions per node span (yarn smoothness)
  colorA: [number, number, number];
  colorB: [number, number, number];
}

export class Knit {
  device!: GPUDevice;
  private context!: GPUCanvasContext;
  private format!: GPUTextureFormat;
  private canvas!: HTMLCanvasElement;

  private paramsBuf!: GPUBuffer;
  private camBuf!: GPUBuffer;
  private shadowCamBuf!: GPUBuffer;
  private pos!: GPUBuffer;
  private vel!: GPUBuffer;
  private frc!: GPUBuffer;
  private stretch!: GPUBuffer;
  private bend!: GPUBuffer;
  private contact!: GPUBuffer;
  private pin!: GPUBuffer;
  private frameBuf!: GPUBuffer;

  private computeBG!: GPUBindGroup;
  private yarnBG!: GPUBindGroup;
  private shadowBG!: GPUBindGroup;
  private floorBG!: GPUBindGroup;
  private pipelines: Record<string, GPUComputePipeline> = {};
  private yarnPipe!: GPURenderPipeline;
  private shadowPipe!: GPURenderPipeline;
  private floorPipe!: GPURenderPipeline;

  private depth!: GPUTexture;
  private depthSize = { w: 0, h: 0 };
  private shadowTex!: GPUTexture;
  private shadowView!: GPUTextureView;
  private shadowSampler!: GPUSampler;

  nNodes = 0;
  nStretch = 0;
  nBend = 0;
  nContact = 0;
  radius = 0.9;
  extent: Float32Array = new Float32Array(6);
  yarnEnds: [number, number] = [0, 0];
  substeps = 22;

  async init(canvas: HTMLCanvasElement): Promise<void> {
    this.canvas = canvas;
    if (!navigator.gpu) throw new Error("WebGPU is not available in this browser.");
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
    if (!adapter) throw new Error("No WebGPU adapter — the GPU or driver does not support WebGPU here.");
    this.device = await adapter.requestDevice();
    this.context = canvas.getContext("webgpu") as GPUCanvasContext;
    this.format = navigator.gpu.getPreferredCanvasFormat();
    this.context.configure({ device: this.device, format: this.format, alphaMode: "premultiplied" });

    // Shadow map (fabric-independent): a depth target rendered from the light, sampled with a
    // comparison sampler for soft PCF contact shadows.
    this.shadowTex = this.device.createTexture({
      size: { width: SHADOW, height: SHADOW },
      format: "depth32float",
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.shadowView = this.shadowTex.createView();
    this.shadowSampler = this.device.createSampler({ compare: "less", magFilter: "linear", minFilter: "linear" });

    await init(wasmUrl);
  }

  /** (Re)build a cols×rows stockinette patch and all GPU resources for it. */
  setFabric(cols: number, rows: number): void {
    const fab = new Fabric(cols, rows);
    this.nNodes = fab.node_count();
    this.nStretch = fab.stretch_count();
    this.nBend = fab.bend_count();
    this.nContact = fab.contact_count();
    this.radius = fab.radius();
    this.extent = fab.extent();
    this.yarnEnds = [fab.yarn_end_a(), fab.yarn_end_b()];

    const rw = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
    const ro = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
    this.pos = this.buffer(fab.positions(), rw);
    this.vel = this.buffer(new Uint8Array(this.nNodes * 16), rw);
    this.frc = this.buffer(new Uint8Array(this.nNodes * 12), rw);
    this.stretch = this.buffer(fab.stretch(), ro);
    this.bend = this.buffer(fab.bend(), ro);
    this.contact = this.buffer(fab.contact(), ro);
    this.pin = this.buffer(new Uint8Array(this.nNodes * 16), ro);
    this.frameBuf = this.buffer(new Uint8Array(this.nNodes * 32), rw); // 2 vec4 per node
    fab.free();

    const d = this.device;
    this.paramsBuf = d.createBuffer({ size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.camBuf = d.createBuffer({ size: 256, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.shadowCamBuf = d.createBuffer({ size: 256, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });

    this.buildPipelines();
  }

  private buffer(data: Uint8Array, usage: GPUBufferUsageFlags): GPUBuffer {
    const size = Math.max(16, (data.byteLength + 3) & ~3);
    const buf = this.device.createBuffer({ size, usage, mappedAtCreation: true });
    new Uint8Array(buf.getMappedRange()).set(data);
    buf.unmap();
    return buf;
  }

  private buildPipelines(): void {
    const d = this.device;

    // --- compute: 9 bindings (0 uniform, 1-3 storage rw, 4-7 ro, 8 frame rw) ---
    const cEntries: GPUBindGroupLayoutEntry[] = [];
    for (let i = 0; i < 9; i++) {
      cEntries.push({
        binding: i,
        visibility: GPUShaderStage.COMPUTE,
        buffer: { type: i === 0 ? "uniform" : i >= 4 && i <= 7 ? "read-only-storage" : "storage" },
      });
    }
    const cbgl = d.createBindGroupLayout({ entries: cEntries });
    const cpl = d.createPipelineLayout({ bindGroupLayouts: [cbgl] });
    const simMod = d.createShaderModule({ code: simWgsl });
    for (const e of ["clear_force", "stretch_pass", "bend_pass", "contact_pass", "integrate", "frame_pass"]) {
      this.pipelines[e] = d.createComputePipeline({ layout: cpl, compute: { module: simMod, entryPoint: e } });
    }
    this.computeBG = d.createBindGroup({
      layout: cbgl,
      entries: [
        { binding: 0, resource: { buffer: this.paramsBuf } },
        { binding: 1, resource: { buffer: this.pos } },
        { binding: 2, resource: { buffer: this.vel } },
        { binding: 3, resource: { buffer: this.frc } },
        { binding: 4, resource: { buffer: this.stretch } },
        { binding: 5, resource: { buffer: this.bend } },
        { binding: 6, resource: { buffer: this.contact } },
        { binding: 7, resource: { buffer: this.pin } },
        { binding: 8, resource: { buffer: this.frameBuf } },
      ],
    });

    // --- yarn render: camera uniform + pos + frame (VS), shadow map + sampler (FS) ---
    const yarnBgl = d.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } },
        { binding: 1, visibility: GPUShaderStage.VERTEX, buffer: { type: "read-only-storage" } },
        { binding: 2, visibility: GPUShaderStage.VERTEX, buffer: { type: "read-only-storage" } },
        { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "depth" } },
        { binding: 4, visibility: GPUShaderStage.FRAGMENT, sampler: { type: "comparison" } },
      ],
    });
    const yarnMod = d.createShaderModule({ code: yarnWgsl });
    this.yarnPipe = d.createRenderPipeline({
      layout: d.createPipelineLayout({ bindGroupLayouts: [yarnBgl] }),
      vertex: { module: yarnMod, entryPoint: "vs" },
      fragment: { module: yarnMod, entryPoint: "fs", targets: [{ format: this.format }] },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: { format: "depth24plus", depthWriteEnabled: true, depthCompare: "less" },
    });
    this.yarnBG = d.createBindGroup({
      layout: yarnBgl,
      entries: [
        { binding: 0, resource: { buffer: this.camBuf } },
        { binding: 1, resource: { buffer: this.pos } },
        { binding: 2, resource: { buffer: this.frameBuf } },
        { binding: 3, resource: this.shadowView },
        { binding: 4, resource: this.shadowSampler },
      ],
    });

    // --- shadow render: the yarn VS only, into the shadow depth target (no colour) ---
    const shadowBgl = d.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: "uniform" } },
        { binding: 1, visibility: GPUShaderStage.VERTEX, buffer: { type: "read-only-storage" } },
        { binding: 2, visibility: GPUShaderStage.VERTEX, buffer: { type: "read-only-storage" } },
      ],
    });
    this.shadowPipe = d.createRenderPipeline({
      layout: d.createPipelineLayout({ bindGroupLayouts: [shadowBgl] }),
      vertex: { module: yarnMod, entryPoint: "vs" },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: { format: "depth32float", depthWriteEnabled: true, depthCompare: "less" },
    });
    this.shadowBG = d.createBindGroup({
      layout: shadowBgl,
      entries: [
        { binding: 0, resource: { buffer: this.shadowCamBuf } },
        { binding: 1, resource: { buffer: this.pos } },
        { binding: 2, resource: { buffer: this.frameBuf } },
      ],
    });

    // --- floor render: camera uniform + shadow map + sampler ---
    const floorBgl = d.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "depth" } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, sampler: { type: "comparison" } },
      ],
    });
    const floorMod = d.createShaderModule({ code: floorWgsl });
    this.floorPipe = d.createRenderPipeline({
      layout: d.createPipelineLayout({ bindGroupLayouts: [floorBgl] }),
      vertex: { module: floorMod, entryPoint: "vs" },
      fragment: { module: floorMod, entryPoint: "fs", targets: [{ format: this.format }] },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: { format: "depth24plus", depthWriteEnabled: true, depthCompare: "less" },
    });
    this.floorBG = d.createBindGroup({
      layout: floorBgl,
      entries: [
        { binding: 0, resource: { buffer: this.camBuf } },
        { binding: 1, resource: this.shadowView },
        { binding: 2, resource: this.shadowSampler },
      ],
    });
  }

  /** Set (or clear) a pin: `target` null releases the node. */
  setPin(node: number, target: [number, number, number] | null): void {
    const flag = target ? 1 : 0;
    const t = target ?? [0, 0, 0];
    this.device.queue.writeBuffer(this.pin, node * 16, new Float32Array([t[0], t[1], t[2], flag]));
  }

  /** Release the interlock at contact `i` (sets its `alive` flag to 0) — how a row unknits. */
  releaseContact(i: number): void {
    if (i < 0 || i >= this.nContact) return;
    this.device.queue.writeBuffer(this.contact, i * 16 + 12, new Float32Array([0]));
  }

  async readPositions(): Promise<Float32Array> {
    const bytes = this.nNodes * 16;
    const rb = this.device.createBuffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = this.device.createCommandEncoder();
    enc.copyBufferToBuffer(this.pos, 0, rb, 0, bytes);
    this.device.queue.submit([enc.finish()]);
    await rb.mapAsync(GPUMapMode.READ);
    const out = new Float32Array(rb.getMappedRange().slice(0));
    rb.unmap();
    rb.destroy();
    return out;
  }

  private ensureDepth(w: number, h: number): void {
    if (this.depthSize.w === w && this.depthSize.h === h && this.depth) return;
    this.depth?.destroy();
    this.depth = this.device.createTexture({
      size: { width: w, height: h },
      format: "depth24plus",
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
    this.depthSize = { w, h };
  }

  frame(dt: number, orbit: Orbit, p: KnitParams, paused: boolean): void {
    const d = this.device;
    const w = this.canvas.width;
    const h = this.canvas.height;
    this.ensureDepth(w, h);

    // Fabric framing (from the rest bounds) drives the light frustum and the floor height.
    const e = this.extent;
    const cx = (e[0]! + e[3]!) / 2;
    const cy = (e[1]! + e[4]!) / 2;
    const cz = (e[2]! + e[5]!) / 2;
    const R = Math.max(e[3]! - e[0]!, e[4]! - e[1]!, e[5]! - e[2]!) / 2 + 1;
    const floorOn = p.gravity > 0;
    const floorY = floorOn ? cy - R * 1.6 : -1e30;
    const sub = Math.max(1, Math.round(p.sub));

    // sim params (matches sim.wgsl Params)
    const pb = new ArrayBuffer(64);
    const fv = new Float32Array(pb);
    const uv = new Uint32Array(pb);
    fv[0] = Math.min(dt, 1 / 120) / this.substeps;
    fv[1] = p.damping;
    fv[2] = p.kStretch;
    fv[3] = p.kBend;
    fv[4] = p.restCurl;
    fv[5] = p.kContact;
    fv[6] = p.gravity;
    fv[7] = 1 / p.mass;
    fv[8] = p.friction;
    fv[9] = FIXED;
    fv[10] = 1 / FIXED;
    fv[11] = floorY;
    uv[12] = this.nNodes;
    uv[13] = this.nStretch;
    uv[14] = this.nBend;
    uv[15] = this.nContact;
    d.queue.writeBuffer(this.paramsBuf, 0, pb);

    // --- light view-projection for shadows ---
    const ld = norm(LIGHT_DIR);
    const lightEye: Vec3 = [cx + ld[0] * (R * 2.6 + 40), cy + ld[1] * (R * 2.6 + 40), cz + ld[2] * (R * 2.6 + 40)];
    const lightVP = mul(ortho(R * 1.7, 0.1, R * 6 + 300), lookAt(lightEye, [cx, floorOn ? floorY : cy, cz], [0, 1, 0]));

    // --- camera uniforms (main + shadow share everything but view_proj) ---
    const eye = orbit.eye();
    const build = (viewProj: Float32Array): Float32Array => {
      const cb = new Float32Array(64);
      cb.set(viewProj, 0);
      cb.set(lightVP, 16);
      cb.set([eye[0], eye[1], eye[2], 0], 32);
      cb.set([ld[0], ld[1], ld[2], 0.22], 36); // light dir + ambient
      cb.set([...p.colorA, 0], 40);
      cb.set([...p.colorB, 0], 44);
      cb.set([this.radius * RADIUS_RENDER, sub, TWIST, SIDES], 48);
      cb.set([FIBRE, 1, 0, SPEC], 52); // fibre, shadows on, unused, spec exponent
      cb.set([cx, floorY, cz, R * 3.2], 56);
      return cb;
    };
    d.queue.writeBuffer(this.camBuf, 0, build(orbit.viewProj(w / h)));
    d.queue.writeBuffer(this.shadowCamBuf, 0, build(lightVP));

    const inst = Math.max(0, (this.nNodes - 1) * sub);
    const enc = d.createCommandEncoder();

    if (!paused) {
      const cp = enc.beginComputePass();
      cp.setBindGroup(0, this.computeBG);
      const disp = (pipe: string, count: number) => {
        cp.setPipeline(this.pipelines[pipe]!);
        cp.dispatchWorkgroups(Math.ceil(count / WG));
      };
      for (let s = 0; s < this.substeps; s++) {
        disp("clear_force", this.nNodes * 3);
        disp("stretch_pass", this.nStretch);
        disp("bend_pass", this.nBend);
        disp("contact_pass", this.nContact);
        disp("integrate", this.nNodes);
      }
      cp.end();
    }

    // Rebuild the render frame from the current positions (needed even when paused for the first draw).
    {
      const fp = enc.beginComputePass();
      fp.setBindGroup(0, this.computeBG);
      fp.setPipeline(this.pipelines["frame_pass"]!);
      fp.dispatchWorkgroups(Math.ceil(this.nNodes / WG));
      fp.end();
    }

    // --- shadow pass: yarn depth from the light ---
    const sp = enc.beginRenderPass({
      colorAttachments: [],
      depthStencilAttachment: {
        view: this.shadowView,
        depthClearValue: 1.0,
        depthLoadOp: "clear",
        depthStoreOp: "store",
      },
    });
    sp.setPipeline(this.shadowPipe);
    sp.setBindGroup(0, this.shadowBG);
    sp.draw(SIDES * 6, inst);
    sp.end();

    // --- main pass: floor, then yarn ---
    const rp = enc.beginRenderPass({
      colorAttachments: [
        {
          view: this.context.getCurrentTexture().createView(),
          clearValue: { r: 0.043, g: 0.05, b: 0.066, a: 1 },
          loadOp: "clear",
          storeOp: "store",
        },
      ],
      depthStencilAttachment: {
        view: this.depth.createView(),
        depthClearValue: 1.0,
        depthLoadOp: "clear",
        depthStoreOp: "store",
      },
    });
    if (floorOn) {
      rp.setPipeline(this.floorPipe);
      rp.setBindGroup(0, this.floorBG);
      rp.draw(6);
    }
    rp.setPipeline(this.yarnPipe);
    rp.setBindGroup(0, this.yarnBG);
    rp.draw(SIDES * 6, inst);
    rp.end();

    d.queue.submit([enc.finish()]);
  }
}

function norm(a: Vec3): Vec3 {
  const l = Math.hypot(a[0], a[1], a[2]) || 1;
  return [a[0] / l, a[1] / l, a[2] / l];
}
