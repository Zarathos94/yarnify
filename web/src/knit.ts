//! WebGPU orchestration: build the knit patch from the shared Rust core (via wasm), upload it, run
//! the sim.wgsl compute passes each frame, and draw the yarn as swept tubes with yarn.wgsl. One
//! class, mirroring the structure of the sibling MLS-MPM showcase. The heavy contact-at-density
//! physics is all on the GPU; the CPU only packs uniforms and drives the camera.

import init, { Fabric } from "./wasm/knit_wasm.js";
import wasmUrl from "./wasm/knit_wasm_bg.wasm?url";
import simWgsl from "./shaders/sim.wgsl?raw";
import yarnWgsl from "./shaders/yarn.wgsl?raw";
import { Orbit } from "./camera.js";

const FIXED = 4096.0;
const WG = 64;
const SIDES = 7;

export interface KnitParams {
  kStretch: number;
  kBend: number;
  restCurl: number;
  kContact: number;
  friction: number;
  gravity: number;
  damping: number;
  mass: number;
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
  private pos!: GPUBuffer;
  private vel!: GPUBuffer;
  private frc!: GPUBuffer;
  private stretch!: GPUBuffer;
  private bend!: GPUBuffer;
  private contact!: GPUBuffer;
  private pin!: GPUBuffer;

  private computeBG!: GPUBindGroup;
  private renderBG!: GPUBindGroup;
  private pipelines: Record<string, GPUComputePipeline> = {};
  private renderPipe!: GPURenderPipeline;
  private depth!: GPUTexture;
  private depthSize = { w: 0, h: 0 };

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

    const d = this.device;
    const rw = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
    const ro = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
    this.pos = this.buffer(fab.positions(), rw);
    this.vel = this.buffer(new Uint8Array(this.nNodes * 16), rw);
    this.frc = this.buffer(new Uint8Array(this.nNodes * 12), rw);
    this.stretch = this.buffer(fab.stretch(), ro);
    this.bend = this.buffer(fab.bend(), ro);
    this.contact = this.buffer(fab.contact(), ro);
    this.pin = this.buffer(new Uint8Array(this.nNodes * 16), ro);
    fab.free();

    this.paramsBuf = d.createBuffer({ size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.camBuf = d.createBuffer({ size: 128, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });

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
    // Compute bind group layout: 0 uniform, 1-3 storage rw, 4-7 storage ro — matches sim.wgsl.
    const cEntries: GPUBindGroupLayoutEntry[] = [];
    for (let i = 0; i < 8; i++) {
      cEntries.push({
        binding: i,
        visibility: GPUShaderStage.COMPUTE,
        buffer: { type: i === 0 ? "uniform" : i < 4 ? "storage" : "read-only-storage" },
      });
    }
    const cbgl = d.createBindGroupLayout({ entries: cEntries });
    const cpl = d.createPipelineLayout({ bindGroupLayouts: [cbgl] });
    const simMod = d.createShaderModule({ code: simWgsl });
    for (const e of ["clear_force", "stretch_pass", "bend_pass", "contact_pass", "integrate"]) {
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
      ],
    });

    // Render: camera uniform + read-only positions.
    const rbgl = d.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } },
        { binding: 1, visibility: GPUShaderStage.VERTEX, buffer: { type: "read-only-storage" } },
      ],
    });
    this.renderBG = d.createBindGroup({
      layout: rbgl,
      entries: [
        { binding: 0, resource: { buffer: this.camBuf } },
        { binding: 1, resource: { buffer: this.pos } },
      ],
    });
    const yarnMod = d.createShaderModule({ code: yarnWgsl });
    this.renderPipe = d.createRenderPipeline({
      layout: d.createPipelineLayout({ bindGroupLayouts: [rbgl] }),
      vertex: { module: yarnMod, entryPoint: "vs" },
      fragment: { module: yarnMod, entryPoint: "fs", targets: [{ format: this.format }] },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: { format: "depth24plus", depthWriteEnabled: true, depthCompare: "less" },
    });
  }

  /** Set (or clear) a pin: `target` null releases the node. */
  setPin(node: number, target: [number, number, number] | null): void {
    const flag = target ? 1 : 0;
    const t = target ?? [0, 0, 0];
    this.device.queue.writeBuffer(this.pin, node * 16, new Float32Array([t[0], t[1], t[2], flag]));
  }

  /** Release the interlock at contact `i` (sets its `active` flag to 0) — how a row unknits. */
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

    // sim params (matches sim.wgsl Params)
    const pb = new ArrayBuffer(64);
    const fv = new Float32Array(pb);
    const uv = new Uint32Array(pb);
    fv[0] = Math.min(dt, 1 / 120) / this.substeps; // sub-step dt, clamped for a stalled tab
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
    uv[12] = this.nNodes;
    uv[13] = this.nStretch;
    uv[14] = this.nBend;
    uv[15] = this.nContact;
    d.queue.writeBuffer(this.paramsBuf, 0, pb);

    // camera
    const cb = new Float32Array(32);
    cb.set(orbit.viewProj(w / h), 0);
    const eye = orbit.eye();
    cb.set([eye[0], eye[1], eye[2], 0], 16);
    cb.set([0.4, 0.7, 0.5, this.radius], 20);
    cb.set([...p.colorA, 0], 24);
    cb.set([...p.colorB, 0], 28);
    d.queue.writeBuffer(this.camBuf, 0, cb);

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
    rp.setPipeline(this.renderPipe);
    rp.setBindGroup(0, this.renderBG);
    rp.draw(SIDES * 6, Math.max(0, this.nNodes - 1));
    rp.end();

    d.queue.submit([enc.finish()]);
  }
}
