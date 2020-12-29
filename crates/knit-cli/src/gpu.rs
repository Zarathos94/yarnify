//! The real-GPU gate. It runs the browser's compute shader (`web/src/shaders/sim.wgsl`, included
//! verbatim) headless through `wgpu` and checks it against the CPU reference in the `knit` crate —
//! first the force field after one accumulation (the rigorous check: no trajectory divergence, so
//! any wrong term or sign shows up immediately), then a short integration to confirm the stepper.
//! Because the browser has no WebGPU adapter on this machine, this native path is how "works with
//! WebGPU properly" is proven rather than asserted.

use bytemuck::{Pod, Zeroable};
use knit::geom::Gauge;
use knit::model::forces;
use knit::solve::Sim;
use knit::topology::Fabric;
use knit::vec::Vec3;
use knit::{stockinette, Params};
use wgpu::util::DeviceExt;

const SHADER: &str = include_str!("../../../web/src/shaders/sim.wgsl");
const YARN: &str = include_str!("../../../web/src/shaders/yarn.wgsl");
const FLOOR: &str = include_str!("../../../web/src/shaders/floor.wgsl");
const FIXED: f32 = 4096.0; // fixed-point scale for the atomic force accumulator
const WG: u32 = 64;
const SIDES: u32 = 12; // cross-section facets (matches web/src/knit.ts)

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuParams {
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
    floor_y: f32,
    n_nodes: u32,
    n_stretch: u32,
    n_bend: u32,
    n_contact: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuStretch {
    a: u32,
    b: u32,
    rest: f32,
    _pad: f32,
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuBend {
    a: u32,
    b: u32,
    c: u32,
    rest_angle: f32,
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuContact {
    a: u32,
    b: u32,
    rest: f32,
    active: f32,
}

fn params(fab: &Fabric, p: &Params) -> GpuParams {
    GpuParams {
        dt: p.dt,
        damping: p.damping,
        k_stretch: p.k_stretch,
        k_bend: p.k_bend,
        rest_curl: p.rest_curl,
        k_contact: p.k_contact,
        gravity: p.gravity,
        inv_mass: 1.0 / p.mass,
        friction: p.friction,
        fixed_scale: FIXED,
        inv_fixed: 1.0 / FIXED,
        floor_y: -1.0e30, // no floor during the gate (gravity is off anyway)
        n_nodes: fab.node_count() as u32,
        n_stretch: fab.stretch.len() as u32,
        n_bend: fab.bend.len() as u32,
        n_contact: fab.contacts.len() as u32,
    }
}

fn pack_pos(x: &[Vec3]) -> Vec<[f32; 4]> {
    x.iter().map(|v| [v.x, v.y, v.z, 0.0]).collect()
}

/// Entry point for `knit gpucheck`.
pub fn gpucheck() -> bool {
    match pollster::block_on(run()) {
        Some(ok) => ok,
        None => {
            eprintln!("gpucheck: no GPU adapter available — cannot run the real-GPU gate here.");
            false
        }
    }
}

async fn run() -> Option<bool> {
    let fab = stockinette(8, 8, Gauge::default());
    // Force gate is conservative-only: gravity and friction off, so the atomic force buffer equals
    // the CPU elastic force exactly (up to fixed-point rounding).
    let p = Params {
        gravity: 0.0,
        friction: 0.0,
        ..Params::default()
    };
    let n = fab.node_count();

    // A perturbed state so every term (bend, contact) is active and non-degenerate.
    let mut x = fab.rest.clone();
    let mut seed = 0x9e3779b97f4a7c15u64;
    for xi in x.iter_mut() {
        let mut r = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.8
        };
        xi.x += r();
        xi.y += r();
        xi.z += r();
    }
    let mut fcpu = Vec::new();
    forces(&fab, &x, &p, &mut fcpu);

    // --- wgpu init (headless: no surface) ---
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::PRIMARY,
        ..Default::default()
    });
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        })
        .await?;
    println!("gpucheck: adapter = {}", adapter.get_info().name);
    let (device, queue) = adapter
        .request_device(
            &wgpu::DeviceDescriptor {
                label: Some("knit"),
                required_features: wgpu::Features::empty(),
                // The WebGPU baseline (8 storage buffers/stage), so the gate runs under the same
                // limits the browser enforces.
                required_limits: wgpu::Limits::default(),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        )
        .await
        .ok()?;

    // --- buffers ---
    let usage_rw =
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
    let usage_ro = wgpu::BufferUsages::STORAGE;

    let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("params"),
        contents: bytemuck::bytes_of(&params(&fab, &p)),
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
    });
    let pos_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("pos"),
        contents: bytemuck::cast_slice(&pack_pos(&x)),
        usage: usage_rw,
    });
    let vel_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("vel"),
        contents: bytemuck::cast_slice(&vec![[0.0f32; 4]; n]),
        usage: usage_rw,
    });
    let frc_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("frc"),
        contents: bytemuck::cast_slice(&vec![0i32; n * 3]),
        usage: usage_rw,
    });
    let stretch: Vec<GpuStretch> = fab
        .stretch
        .iter()
        .map(|s| GpuStretch {
            a: s.a,
            b: s.b,
            rest: s.rest,
            _pad: 0.0,
        })
        .collect();
    let bend: Vec<GpuBend> = fab
        .bend
        .iter()
        .map(|e| GpuBend {
            a: e.a,
            b: e.b,
            c: e.c,
            rest_angle: e.rest_angle,
        })
        .collect();
    let contact: Vec<GpuContact> = fab
        .contacts
        .iter()
        .map(|c| GpuContact {
            a: c.a,
            b: c.b,
            rest: c.rest,
            active: 1.0,
        })
        .collect();
    let stretch_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("stretch"),
        contents: bytemuck::cast_slice(&stretch),
        usage: usage_ro,
    });
    let bend_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("bend"),
        contents: bytemuck::cast_slice(&bend),
        usage: usage_ro,
    });
    let contact_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("contact"),
        contents: bytemuck::cast_slice(&contact),
        usage: usage_ro,
    });
    let pin_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("pin"),
        contents: bytemuck::cast_slice(&vec![[0.0f32; 4]; n]),
        usage: usage_ro,
    });
    // Per-node render frame (2 vec4 each), written by frame_pass and read by the yarn renderer.
    let frame_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("frame"),
        contents: bytemuck::cast_slice(&vec![[0.0f32; 4]; n * 2]),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
    });
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback"),
        size: (n * 3 * 4) as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    // --- bind group layout / pipelines --- (0 uniform, 1-3 rw, 4-7 ro, 8 frame rw)
    let entries: Vec<wgpu::BindGroupLayoutEntry> = (0..9u32)
        .map(|i| wgpu::BindGroupLayoutEntry {
            binding: i,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: if i == 0 {
                    wgpu::BufferBindingType::Uniform
                } else {
                    wgpu::BufferBindingType::Storage {
                        read_only: (4..=7).contains(&i),
                    }
                },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        })
        .collect();
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("knit"),
        entries: &entries,
    });
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("knit"),
        layout: &bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: params_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: pos_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: vel_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: frc_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: stretch_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: bend_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: contact_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: pin_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 8,
                resource: frame_buf.as_entire_binding(),
            },
        ],
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("knit"),
        bind_group_layouts: &[&bgl],
        push_constant_ranges: &[],
    });
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("sim.wgsl"),
        source: wgpu::ShaderSource::Wgsl(SHADER.into()),
    });
    let make = |entry: &str| {
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: entry,
            compilation_options: Default::default(),
            cache: None,
        })
    };
    let p_clear = make("clear_force");
    let p_stretch = make("stretch_pass");
    let p_bend = make("bend_pass");
    let p_contact = make("contact_pass");
    let p_int = make("integrate");
    let p_frame = make("frame_pass");

    let dispatch = |pass: &mut wgpu::ComputePass, pipe: &wgpu::ComputePipeline, count: u32| {
        pass.set_pipeline(pipe);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(count.div_ceil(WG), 1, 1);
    };

    // --- force accumulation, then read back ---
    let mut enc = device.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        dispatch(&mut pass, &p_clear, (n * 3) as u32);
        dispatch(&mut pass, &p_stretch, fab.stretch.len() as u32);
        dispatch(&mut pass, &p_bend, fab.bend.len() as u32);
        dispatch(&mut pass, &p_contact, fab.contacts.len() as u32);
    }
    enc.copy_buffer_to_buffer(&frc_buf, 0, &readback, 0, (n * 3 * 4) as u64);
    queue.submit([enc.finish()]);

    let fgpu = read_i32(&device, &readback, n * 3);
    let mut max_err = 0.0f32;
    for i in 0..n {
        for a in 0..3 {
            let g = fgpu[i * 3 + a] as f32 / FIXED;
            let c = match a {
                0 => fcpu[i].x,
                1 => fcpu[i].y,
                _ => fcpu[i].z,
            };
            max_err = max_err.max((g - c).abs());
        }
    }

    // --- short integration: GPU vs CPU trajectory ---
    let steps = 120u32;
    let mut enc = device.create_command_encoder(&Default::default());
    for _ in 0..steps {
        let mut pass = enc.begin_compute_pass(&Default::default());
        dispatch(&mut pass, &p_clear, (n * 3) as u32);
        dispatch(&mut pass, &p_stretch, fab.stretch.len() as u32);
        dispatch(&mut pass, &p_bend, fab.bend.len() as u32);
        dispatch(&mut pass, &p_contact, fab.contacts.len() as u32);
        dispatch(&mut pass, &p_int, n as u32);
    }
    let pos_read = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("pos_read"),
        size: (n * 4 * 4) as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    enc.copy_buffer_to_buffer(&pos_buf, 0, &pos_read, 0, (n * 4 * 4) as u64);
    queue.submit([enc.finish()]);
    let gpu_pos = read_f32(&device, &pos_read, n * 4);

    let mut cpu = Sim::new(fab.clone(), p);
    cpu.x = x.clone();
    cpu.relax(steps as usize);
    let mut traj_err = 0.0f32;
    for i in 0..n {
        let g = Vec3 {
            x: gpu_pos[i * 4],
            y: gpu_pos[i * 4 + 1],
            z: gpu_pos[i * 4 + 2],
        };
        traj_err = traj_err.max((g - cpu.x[i]).len());
    }

    // Build the per-node render frame (tangent + RMF normal) from the relaxed positions — the same
    // frame_pass the browser runs before drawing.
    let mut enc = device.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&p_frame);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups((n as u32).div_ceil(WG), 1, 1);
    }
    queue.submit([enc.finish()]);

    // --- render smoke-test: draw the relaxed yarn through yarn.wgsl on the real GPU ---
    // The browser here has no WebGPU adapter, so this native harness is the only place the *render*
    // path runs on real silicon. Rasterise the swept-tube shader (frames, subdivision, strand
    // shading and all) to an offscreen target and confirm it draws yarn — a non-trivial fraction of
    // lit pixels — rather than a blank frame. The same yarn.wgsl the browser ships is proven here.
    let lit = render_smoke(&device, &queue, &pos_buf, &frame_buf, &gpu_pos, n);
    let render_ok = lit > 0.02; // at least 2% of the frame is yarn

    // Tolerances: the force field is one accumulation, so it should match to the fixed-point
    // quantum (a few 1/FIXED) plus f32 slop. The trajectory diverges slowly through atomic-order
    // rounding, so it is checked only to stay close over the window.
    let force_tol = 0.05;
    let traj_tol = 0.15 * Gauge::default().radius;
    println!("gpucheck: force max_err {max_err:.5} (tol {force_tol})   trajectory max_err {traj_err:.5} (tol {traj_tol:.4}) over {steps} steps");
    let force_ok = max_err < force_tol;
    let traj_ok = traj_err < traj_tol;
    println!(
        "  [{}] GPU force field matches the CPU reference",
        ok_tag(force_ok)
    );
    println!(
        "  [{}] GPU trajectory tracks the CPU reference",
        ok_tag(traj_ok)
    );
    println!(
        "  [{}] yarn.wgsl rasterises the fabric ({:.1}% of the frame is yarn)",
        ok_tag(render_ok),
        lit * 100.0
    );
    Some(force_ok && traj_ok && render_ok)
}

fn ok_tag(ok: bool) -> &'static str {
    if ok {
        "ok "
    } else {
        "OUT"
    }
}

fn read_i32(device: &wgpu::Device, buf: &wgpu::Buffer, count: usize) -> Vec<i32> {
    let slice = buf.slice(..);
    slice.map_async(wgpu::MapMode::Read, |_| {});
    device.poll(wgpu::Maintain::Wait);
    let data = slice.get_mapped_range();
    let out = bytemuck::cast_slice::<u8, i32>(&data)[..count].to_vec();
    drop(data);
    buf.unmap();
    out
}

fn read_f32(device: &wgpu::Device, buf: &wgpu::Buffer, count: usize) -> Vec<f32> {
    let slice = buf.slice(..);
    slice.map_async(wgpu::MapMode::Read, |_| {});
    device.poll(wgpu::Maintain::Wait);
    let data = slice.get_mapped_range();
    let out = bytemuck::cast_slice::<u8, f32>(&data)[..count].to_vec();
    drop(data);
    buf.unmap();
    out
}

/// Render the relaxed yarn through `yarn.wgsl` to an offscreen RGBA target and return the fraction of
/// the frame that came out lit (covered by yarn). Frames the camera from the node positions, supplies
/// the per-node frame buffer, and binds a (shadow-disabled) shadow texture so the exact browser shader
/// runs — swept-tube subdivision, RMF frames, strand shading and all. A blank frame returns ~0.
fn render_smoke(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    pos_buf: &wgpu::Buffer,
    frame_buf: &wgpu::Buffer,
    positions: &[f32], // n * 4 (xyzw), used only to frame the camera
    n: usize,
) -> f32 {
    const RES: u32 = 256;
    const SUB: u32 = 2;

    // Frame the camera to the node cloud.
    let mut lo = [f32::MAX; 3];
    let mut hi = [f32::MIN; 3];
    for i in 0..n {
        for a in 0..3 {
            let v = positions[i * 4 + a];
            lo[a] = lo[a].min(v);
            hi[a] = hi[a].max(v);
        }
    }
    let center = [
        (lo[0] + hi[0]) * 0.5,
        (lo[1] + hi[1]) * 0.5,
        (lo[2] + hi[2]) * 0.5,
    ];
    let span = (hi[0] - lo[0])
        .max(hi[1] - lo[1])
        .max(hi[2] - lo[2])
        .max(1.0);
    let dist = span * 1.6 + 20.0;
    // A three-quarter view, matching the app's default orbit framing.
    let eye = [
        center[0] + span * 0.3,
        center[1] + span * 0.2,
        center[2] + dist,
    ];
    let view = look_at(eye, center, [0.0, 1.0, 0.0]);
    let proj = perspective(50.0f32.to_radians(), 1.0, 0.1, dist + span * 4.0);
    let view_proj = mat_mul(proj, view);

    let radius = Gauge::default().radius;
    // 256-byte Camera uniform (64 f32) matching yarn.wgsl's Camera struct.
    let mut cam = [0.0f32; 64];
    cam[..16].copy_from_slice(&view_proj);
    cam[16..32].copy_from_slice(&view_proj); // light_vp (unused; shadows disabled here)
    cam[32] = eye[0];
    cam[33] = eye[1];
    cam[34] = eye[2];
    cam[36] = 0.4; // light direction
    cam[37] = 0.7;
    cam[38] = 0.5;
    cam[39] = 0.25; // ambient
    cam[40] = 0.878; // color_a (wool)
    cam[41] = 0.592;
    cam[42] = 0.373;
    cam[44] = 0.78; // color_b (darker ply)
    cam[45] = 0.5;
    cam[46] = 0.3;
    cam[48] = radius; // params: radius, sub, twist, sides
    cam[49] = SUB as f32;
    cam[50] = 2.4;
    cam[51] = SIDES as f32;
    cam[52] = 34.0; // params2: fibre freq, shadows off, unused, spec exponent
    cam[55] = 26.0;
    let cam_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("cam"),
        contents: bytemuck::cast_slice(&cam),
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
    });

    // A tiny shadow depth texture + comparison sampler so the yarn FS has its bindings even with
    // shadows disabled; the browser renders a real 2048² shadow map into the same slots.
    let shadow_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("shadow"),
        size: wgpu::Extent3d {
            width: 2,
            height: 2,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let shadow_view = shadow_tex.create_view(&Default::default());
    let shadow_samp = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("shadow"),
        compare: Some(wgpu::CompareFunction::Less),
        ..Default::default()
    });

    // Render bind group (matches yarn.wgsl): camera uniform + pos + frame (VS), shadow map + sampler
    // (FS).
    let ro_storage = wgpu::BindingType::Buffer {
        ty: wgpu::BufferBindingType::Storage { read_only: true },
        has_dynamic_offset: false,
        min_binding_size: None,
    };
    let rbgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("yarn"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: ro_storage,
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: ro_storage,
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Depth,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 4,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                count: None,
            },
        ],
    });
    let rbg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("yarn"),
        layout: &rbgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: cam_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: pos_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: frame_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(&shadow_view),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::Sampler(&shadow_samp),
            },
        ],
    });
    let rpl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("yarn"),
        bind_group_layouts: &[&rbgl],
        push_constant_ranges: &[],
    });
    let ymod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("yarn.wgsl"),
        source: wgpu::ShaderSource::Wgsl(YARN.into()),
    });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("yarn"),
        layout: Some(&rpl),
        vertex: wgpu::VertexState {
            module: &ymod,
            entry_point: "vs",
            compilation_options: Default::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: &ymod,
            entry_point: "fs",
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba8Unorm,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth24Plus,
            depth_write_enabled: true,
            depth_compare: wgpu::CompareFunction::Less,
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        multiview: None,
        cache: None,
    });

    let color = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("color"),
        size: wgpu::Extent3d {
            width: RES,
            height: RES,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let depth = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("depth"),
        size: wgpu::Extent3d {
            width: RES,
            height: RES,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth24Plus,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let color_view = color.create_view(&Default::default());
    let depth_view = depth.create_view(&Default::default());

    let rb = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("frame_read"),
        size: (RES * RES * 4) as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let mut enc = device.create_command_encoder(&Default::default());
    {
        let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("yarn"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &color_view,
                resolve_target: None,
                ops: wgpu::Operations {
                    // Clear to black so "not blank" is unambiguous — any yarn pixel is far brighter.
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Discard,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
        });
        rp.set_pipeline(&pipeline);
        rp.set_bind_group(0, &rbg, &[]);
        // One instance per (segment × subdivision); SIDES faces (2 triangles = 6 verts) each.
        rp.draw(0..SIDES * 6, 0..(n as u32).saturating_sub(1) * SUB);
    }
    enc.copy_texture_to_buffer(
        wgpu::ImageCopyTexture {
            texture: &color,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::ImageCopyBuffer {
            buffer: &rb,
            layout: wgpu::ImageDataLayout {
                offset: 0,
                bytes_per_row: Some(RES * 4),
                rows_per_image: Some(RES),
            },
        },
        wgpu::Extent3d {
            width: RES,
            height: RES,
            depth_or_array_layers: 1,
        },
    );
    queue.submit([enc.finish()]);

    let slice = rb.slice(..);
    slice.map_async(wgpu::MapMode::Read, |_| {});
    device.poll(wgpu::Maintain::Wait);
    let data = slice.get_mapped_range();
    let mut lit = 0usize;
    for px in data.chunks_exact(4) {
        if px[0] as u32 + px[1] as u32 + px[2] as u32 > 30 {
            lit += 1;
        }
    }
    let frac = lit as f32 / (RES * RES) as f32;
    drop(data);
    rb.unmap();
    frac
}

// --- small column-major mat4 helpers for the render smoke-test (WebGPU clip space, z in [0,1]) ---

fn perspective(fovy: f32, aspect: f32, near: f32, far: f32) -> [f32; 16] {
    let f = 1.0 / (fovy * 0.5).tan();
    let mut m = [0.0f32; 16];
    m[0] = f / aspect;
    m[5] = f;
    m[10] = far / (near - far);
    m[11] = -1.0;
    m[14] = (far * near) / (near - far);
    m
}

fn ortho(half: f32, near: f32, far: f32) -> [f32; 16] {
    let nf = 1.0 / (near - far);
    let mut m = [0.0f32; 16];
    m[0] = 1.0 / half;
    m[5] = 1.0 / half;
    m[10] = nf;
    m[14] = near * nf;
    m[15] = 1.0;
    m
}

fn look_at(eye: [f32; 3], center: [f32; 3], up: [f32; 3]) -> [f32; 16] {
    let f = norm3(sub3(center, eye));
    let s = norm3(cross3(f, up));
    let u = cross3(s, f);
    [
        s[0],
        u[0],
        -f[0],
        0.0, //
        s[1],
        u[1],
        -f[1],
        0.0, //
        s[2],
        u[2],
        -f[2],
        0.0, //
        -dot3(s, eye),
        -dot3(u, eye),
        dot3(f, eye),
        1.0,
    ]
}

fn mat_mul(a: [f32; 16], b: [f32; 16]) -> [f32; 16] {
    let mut o = [0.0f32; 16];
    for col in 0..4 {
        for row in 0..4 {
            let mut sum = 0.0;
            for k in 0..4 {
                sum += a[k * 4 + row] * b[col * 4 + k];
            }
            o[col * 4 + row] = sum;
        }
    }
    o
}

fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn norm3(a: [f32; 3]) -> [f32; 3] {
    let l = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt().max(1e-9);
    [a[0] / l, a[1] / l, a[2] / l]
}

/// Pack the 256-byte Camera uniform (64 f32) shared by yarn.wgsl and floor.wgsl.
#[allow(clippy::too_many_arguments)]
fn build_cam(
    vp: [f32; 16],
    light_vp: [f32; 16],
    eye: [f32; 3],
    ld: [f32; 3],
    radius: f32,
    sub: u32,
    sides: u32,
    floor: [f32; 4],
    shadow_on: bool,
) -> [f32; 64] {
    let mut c = [0.0f32; 64];
    c[..16].copy_from_slice(&vp);
    c[16..32].copy_from_slice(&light_vp);
    c[32..35].copy_from_slice(&eye);
    c[36..39].copy_from_slice(&ld);
    c[39] = 0.22; // ambient
    c[40] = 0.878; // color_a (wool)
    c[41] = 0.592;
    c[42] = 0.373;
    c[44] = 0.78; // color_b (darker ply)
    c[45] = 0.5;
    c[46] = 0.3;
    c[48] = radius;
    c[49] = sub as f32;
    c[50] = 2.4; // twist
    c[51] = sides as f32;
    c[52] = 34.0; // fibre
    c[53] = if shadow_on { 1.0 } else { 0.0 };
    c[55] = 26.0; // spec
    c[56..60].copy_from_slice(&floor);
    c
}

/// `knit render [cols rows out.ppm]` — relax a free patch into its curled stockinette shape and
/// render the full scene (shadow pass + floor + shaded yarn) natively to a PPM. The browser here has
/// no WebGPU adapter, so this is where the shadow-map and floor paths, and the look of the yarn, are
/// proven on real hardware — the render-side companion to gpucheck's compute proof.
pub fn render(cols: usize, rows: usize, out: &str) -> bool {
    match pollster::block_on(render_run(cols, rows, out)) {
        Some(true) => true,
        _ => {
            eprintln!("render: could not render (no GPU adapter?)");
            false
        }
    }
}

async fn render_run(cols: usize, rows: usize, out: &str) -> Option<bool> {
    const RES: u32 = 1024; // multiple of 64 so the 4-byte rows are 256-aligned for copy-back
    const SHADOW: u32 = 2048;
    const SIDES_R: u32 = 12;
    const SUB_R: u32 = 4;

    let gauge = Gauge::default();
    let fab = stockinette(cols, rows, gauge);
    let n = fab.node_count();

    let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
    for v in &fab.rest {
        for a in 0..3 {
            let c = [v.x, v.y, v.z][a];
            lo[a] = lo[a].min(c);
            hi[a] = hi[a].max(c);
        }
    }
    let span0 = (hi[0] - lo[0])
        .max(hi[1] - lo[1])
        .max(hi[2] - lo[2])
        .max(1.0);
    let floor_y = lo[1] - span0 * 0.7;

    let steps_total = 4000usize;
    let rscale = 2.0f32; // fatten the rendered yarn to read as dense fabric (matches web/knit.ts)
    let elev = 0.35f32; // camera elevation, three-quarter view

    // Relax the free patch (no gravity, no pins) so it settles into its stable stockinette shape —
    // the app's default hero view — hovering above the floor so it casts a soft shadow.
    let p = Params::default();

    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::PRIMARY,
        ..Default::default()
    });
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        })
        .await?;
    println!("render: adapter = {}", adapter.get_info().name);
    let (device, queue) = adapter
        .request_device(
            &wgpu::DeviceDescriptor {
                label: Some("render"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        )
        .await
        .ok()?;

    // --- buffers ---
    let usage_rw =
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
    let usage_ro = wgpu::BufferUsages::STORAGE;
    let mut gp = params(&fab, &p);
    gp.floor_y = floor_y;
    let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("params"),
        contents: bytemuck::bytes_of(&gp),
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
    });
    let pos_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("pos"),
        contents: bytemuck::cast_slice(&pack_pos(&fab.rest)),
        usage: usage_rw,
    });
    let vel_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("vel"),
        contents: bytemuck::cast_slice(&vec![[0.0f32; 4]; n]),
        usage: usage_rw,
    });
    let frc_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("frc"),
        contents: bytemuck::cast_slice(&vec![0i32; n * 3]),
        usage: usage_rw,
    });
    let stretch: Vec<GpuStretch> = fab
        .stretch
        .iter()
        .map(|s| GpuStretch {
            a: s.a,
            b: s.b,
            rest: s.rest,
            _pad: 0.0,
        })
        .collect();
    let bend: Vec<GpuBend> = fab
        .bend
        .iter()
        .map(|e| GpuBend {
            a: e.a,
            b: e.b,
            c: e.c,
            rest_angle: e.rest_angle,
        })
        .collect();
    let contact: Vec<GpuContact> = fab
        .contacts
        .iter()
        .map(|c| GpuContact {
            a: c.a,
            b: c.b,
            rest: c.rest,
            active: 1.0,
        })
        .collect();
    let stretch_buf = buf_init(&device, "stretch", &stretch, usage_ro);
    let bend_buf = buf_init(&device, "bend", &bend, usage_ro);
    let contact_buf = buf_init(&device, "contact", &contact, usage_ro);

    let pin_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("pin"),
        contents: bytemuck::cast_slice(&vec![[0.0f32; 4]; n]),
        usage: usage_ro,
    });
    let frame_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("frame"),
        contents: bytemuck::cast_slice(&vec![[0.0f32; 4]; n * 2]),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
    });

    // --- compute setup (reuse the sim bindings) ---
    let centries: Vec<wgpu::BindGroupLayoutEntry> = (0..9u32)
        .map(|i| wgpu::BindGroupLayoutEntry {
            binding: i,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: if i == 0 {
                    wgpu::BufferBindingType::Uniform
                } else {
                    wgpu::BufferBindingType::Storage {
                        read_only: (4..=7).contains(&i),
                    }
                },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        })
        .collect();
    let cbgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("knit"),
        entries: &centries,
    });
    let cbg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("knit"),
        layout: &cbgl,
        entries: &[
            bge(0, &params_buf),
            bge(1, &pos_buf),
            bge(2, &vel_buf),
            bge(3, &frc_buf),
            bge(4, &stretch_buf),
            bge(5, &bend_buf),
            bge(6, &contact_buf),
            bge(7, &pin_buf),
            bge(8, &frame_buf),
        ],
    });
    let cpl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("knit"),
        bind_group_layouts: &[&cbgl],
        push_constant_ranges: &[],
    });
    let sim_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("sim.wgsl"),
        source: wgpu::ShaderSource::Wgsl(SHADER.into()),
    });
    let cmake = |entry: &str| {
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: Some(&cpl),
            module: &sim_mod,
            entry_point: entry,
            compilation_options: Default::default(),
            cache: None,
        })
    };
    let (p_clear, p_stretch, p_bend, p_contact, p_int, p_frame) = (
        cmake("clear_force"),
        cmake("stretch_pass"),
        cmake("bend_pass"),
        cmake("contact_pass"),
        cmake("integrate"),
        cmake("frame_pass"),
    );

    // Relax so the patch settles (steps_total, in chunks of 250).
    for _ in 0..steps_total.div_ceil(250) {
        let mut enc = device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_bind_group(0, &cbg, &[]);
            for _ in 0..250 {
                for (pipe, count) in [
                    (&p_clear, (n * 3) as u32),
                    (&p_stretch, fab.stretch.len() as u32),
                    (&p_bend, fab.bend.len() as u32),
                    (&p_contact, fab.contacts.len() as u32),
                    (&p_int, n as u32),
                ] {
                    pass.set_pipeline(pipe);
                    pass.dispatch_workgroups(count.div_ceil(WG), 1, 1);
                }
            }
        }
        queue.submit([enc.finish()]);
    }
    {
        let mut enc = device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&p_frame);
            pass.set_bind_group(0, &cbg, &[]);
            pass.dispatch_workgroups((n as u32).div_ceil(WG), 1, 1);
        }
        queue.submit([enc.finish()]);
    }

    // Read back the settled positions to frame the camera on the draped result (plus the floor).
    let pos_read = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("pos_read"),
        size: (n * 4 * 4) as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    {
        let mut enc = device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&pos_buf, 0, &pos_read, 0, (n * 4 * 4) as u64);
        queue.submit([enc.finish()]);
    }
    let gpu_pos = read_f32(&device, &pos_read, n * 4);
    let (mut plo, mut phi) = ([f32::MAX; 3], [f32::MIN; 3]);
    for i in 0..n {
        for a in 0..3 {
            plo[a] = plo[a].min(gpu_pos[i * 4 + a]);
            phi[a] = phi[a].max(gpu_pos[i * 4 + a]);
        }
    }
    plo[1] = plo[1].min(floor_y);
    let center = [
        (plo[0] + phi[0]) * 0.5,
        (plo[1] + phi[1]) * 0.5,
        (plo[2] + phi[2]) * 0.5,
    ];
    let span = (phi[0] - plo[0])
        .max(phi[1] - plo[1])
        .max(phi[2] - plo[2])
        .max(1.0);

    // --- camera + light ---
    let eye = [
        center[0] + span * elev * 1.3,
        center[1] + span * elev,
        center[2] + span * 1.35,
    ];
    let view = look_at(eye, center, [0.0, 1.0, 0.0]);
    let proj = perspective(46.0f32.to_radians(), 1.0, 0.5, span * 8.0 + 400.0);
    let vp = mat_mul(proj, view);

    let ld = norm3([0.55, 1.0, 0.4]);
    let leye = [
        center[0] + ld[0] * span * 2.2,
        center[1] + ld[1] * span * 2.2,
        center[2] + ld[2] * span * 2.2,
    ];
    let light_vp = mat_mul(
        ortho(span * 0.95, 0.1, span * 6.0 + 300.0),
        look_at(leye, [center[0], floor_y, center[2]], [0.0, 1.0, 0.0]),
    );

    // Fatten the rendered yarn to match the browser (RADIUS_RENDER in web/src/knit.ts) so the knit
    // reads as dense fabric rather than an open lattice.
    let rr = gauge.radius * rscale;
    let floor = [center[0], floor_y, center[2], span * 1.7];
    let cam_main = build_cam(vp, light_vp, eye, ld, rr, SUB_R, SIDES_R, floor, true);
    let cam_shadow = build_cam(light_vp, light_vp, eye, ld, rr, SUB_R, SIDES_R, floor, true);
    let cam_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("cam"),
        contents: bytemuck::cast_slice(&cam_main),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let scam_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("scam"),
        contents: bytemuck::cast_slice(&cam_shadow),
        usage: wgpu::BufferUsages::UNIFORM,
    });

    // --- shadow map + sampler ---
    let shadow_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("shadow"),
        size: wgpu::Extent3d {
            width: SHADOW,
            height: SHADOW,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let shadow_view = shadow_tex.create_view(&Default::default());
    let shadow_samp = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("shadow"),
        compare: Some(wgpu::CompareFunction::Less),
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });

    let ro = wgpu::BindingType::Buffer {
        ty: wgpu::BufferBindingType::Storage { read_only: true },
        has_dynamic_offset: false,
        min_binding_size: None,
    };
    let uni = |vis| wgpu::BindGroupLayoutEntry {
        binding: 0,
        visibility: vis,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    let yarn_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("yarn.wgsl"),
        source: wgpu::ShaderSource::Wgsl(YARN.into()),
    });
    let floor_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("floor.wgsl"),
        source: wgpu::ShaderSource::Wgsl(FLOOR.into()),
    });

    // Shadow pipeline: the yarn VS only, into the depth target.
    let sbgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("shadow"),
        entries: &[
            uni(wgpu::ShaderStages::VERTEX),
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: ro,
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: ro,
                count: None,
            },
        ],
    });
    let sbg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("shadow"),
        layout: &sbgl,
        entries: &[bge(0, &scam_buf), bge(1, &pos_buf), bge(2, &frame_buf)],
    });
    let shadow_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("shadow"),
        layout: Some(
            &device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("shadow"),
                bind_group_layouts: &[&sbgl],
                push_constant_ranges: &[],
            }),
        ),
        vertex: wgpu::VertexState {
            module: &yarn_mod,
            entry_point: "vs",
            compilation_options: Default::default(),
            buffers: &[],
        },
        fragment: None,
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: true,
            depth_compare: wgpu::CompareFunction::Less,
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        multiview: None,
        cache: None,
    });

    // Yarn main pipeline (5 bindings).
    let ybgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("yarn"),
        entries: &[
            uni(wgpu::ShaderStages::VERTEX_FRAGMENT),
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: ro,
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: ro,
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Depth,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 4,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                count: None,
            },
        ],
    });
    let ybg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("yarn"),
        layout: &ybgl,
        entries: &[
            bge(0, &cam_buf),
            bge(1, &pos_buf),
            bge(2, &frame_buf),
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(&shadow_view),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::Sampler(&shadow_samp),
            },
        ],
    });
    let yarn_pipe = mk_render(&device, &yarn_mod, &ybgl, "yarn");

    // Floor pipeline (3 bindings).
    let fbgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("floor"),
        entries: &[
            uni(wgpu::ShaderStages::VERTEX_FRAGMENT),
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Depth,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                count: None,
            },
        ],
    });
    let fbg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("floor"),
        layout: &fbgl,
        entries: &[
            bge(0, &cam_buf),
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&shadow_view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(&shadow_samp),
            },
        ],
    });
    let floor_pipe = mk_render(&device, &floor_mod, &fbgl, "floor");

    // --- targets ---
    let color = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("color"),
        size: wgpu::Extent3d {
            width: RES,
            height: RES,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let cdepth = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("cdepth"),
        size: wgpu::Extent3d {
            width: RES,
            height: RES,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth24Plus,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let color_view = color.create_view(&Default::default());
    let cdepth_view = cdepth.create_view(&Default::default());
    let rb = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("read"),
        size: (RES * RES * 4) as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let inst = (n as u32).saturating_sub(1) * SUB_R;
    let mut enc = device.create_command_encoder(&Default::default());
    // Shadow pass.
    {
        let mut sp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("shadow"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &shadow_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
        });
        sp.set_pipeline(&shadow_pipe);
        sp.set_bind_group(0, &sbg, &[]);
        sp.draw(0..SIDES_R * 6, 0..inst);
    }
    // Main pass: floor then yarn.
    {
        let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("main"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &color_view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: 0.043,
                        g: 0.05,
                        b: 0.066,
                        a: 1.0,
                    }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &cdepth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Discard,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
        });
        rp.set_pipeline(&floor_pipe);
        rp.set_bind_group(0, &fbg, &[]);
        rp.draw(0..6, 0..1);
        rp.set_pipeline(&yarn_pipe);
        rp.set_bind_group(0, &ybg, &[]);
        rp.draw(0..SIDES_R * 6, 0..inst);
    }
    enc.copy_texture_to_buffer(
        wgpu::ImageCopyTexture {
            texture: &color,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::ImageCopyBuffer {
            buffer: &rb,
            layout: wgpu::ImageDataLayout {
                offset: 0,
                bytes_per_row: Some(RES * 4),
                rows_per_image: Some(RES),
            },
        },
        wgpu::Extent3d {
            width: RES,
            height: RES,
            depth_or_array_layers: 1,
        },
    );
    queue.submit([enc.finish()]);

    let slice = rb.slice(..);
    slice.map_async(wgpu::MapMode::Read, |_| {});
    device.poll(wgpu::Maintain::Wait);
    let data = slice.get_mapped_range();
    let mut ppm = format!("P6\n{RES} {RES}\n255\n").into_bytes();
    for px in data.chunks_exact(4) {
        ppm.extend_from_slice(&px[0..3]);
    }
    drop(data);
    rb.unmap();
    if let Err(e) = std::fs::write(out, ppm) {
        eprintln!("render: {e}");
        return Some(false);
    }
    println!("render: wrote {out} ({RES}×{RES}) — {cols}×{rows} patch relaxed above the floor");
    Some(true)
}

fn bge(binding: u32, buf: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buf.as_entire_binding(),
    }
}

fn buf_init<T: bytemuck::Pod>(
    device: &wgpu::Device,
    label: &str,
    data: &[T],
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::cast_slice(data),
        usage,
    })
}

fn mk_render(
    device: &wgpu::Device,
    module: &wgpu::ShaderModule,
    bgl: &wgpu::BindGroupLayout,
    label: &str,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(
            &device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[bgl],
                push_constant_ranges: &[],
            }),
        ),
        vertex: wgpu::VertexState {
            module,
            entry_point: "vs",
            compilation_options: Default::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: "fs",
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba8Unorm,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth24Plus,
            depth_write_enabled: true,
            depth_compare: wgpu::CompareFunction::Less,
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        multiview: None,
        cache: None,
    })
}
