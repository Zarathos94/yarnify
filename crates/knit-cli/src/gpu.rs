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
const FIXED: f32 = 4096.0; // fixed-point scale for the atomic force accumulator
const WG: u32 = 64;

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
    _pad0: f32,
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
    _pad: f32,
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
        _pad0: 0.0,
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
            _pad: 0.0,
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
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback"),
        size: (n * 3 * 4) as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    // --- bind group layout / pipelines ---
    let entries: Vec<wgpu::BindGroupLayoutEntry> = (0..8u32)
        .map(|i| wgpu::BindGroupLayoutEntry {
            binding: i,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: if i == 0 {
                    wgpu::BufferBindingType::Uniform
                } else {
                    wgpu::BufferBindingType::Storage { read_only: i >= 4 }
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
    Some(force_ok && traj_ok)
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
