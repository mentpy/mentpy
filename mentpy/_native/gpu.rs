// Copyright 2026 Luis Mantilla
// Licensed under the Apache License, Version 2.0.
//! Complex matrix products for the native contraction and its adjoints.

use candle_core::{Error, Result};
use num_complex::Complex64;
use pollster::block_on;
use std::sync::atomic::{AtomicUsize, Ordering};
use wgpu::{util::DeviceExt, *};

pub struct Gpu {
    device: Device,
    queue: Queue,
    pipeline: ComputePipeline,
    products: AtomicUsize,
}

fn error(e: impl std::fmt::Display) -> Error {
    Error::Msg(format!("GPU contraction failed: {e}"))
}

impl Gpu {
    pub fn new(name: &str) -> Result<Self> {
        let (backend, index) = name.split_once(':').unwrap_or((name, "0"));
        let index = index
            .parse::<usize>()
            .map_err(|_| error("invalid device index"))?;
        let backends = match backend {
            "metal" if cfg!(target_os = "macos") => Backends::METAL,
            "vulkan" if cfg!(target_os = "linux") => Backends::VULKAN,
            _ => candle_core::bail!("Unsupported tensor device: {name}"),
        };
        let instance = Instance::new(InstanceDescriptor {
            backends,
            ..InstanceDescriptor::new_without_display_handle()
        });
        let adapter = block_on(instance.enumerate_adapters(backends))
            .into_iter()
            .filter(|a| a.get_info().device_type != DeviceType::Cpu)
            .nth(index)
            .ok_or_else(|| error(format!("no GPU for device {name}")))?;
        let (device, queue) =
            block_on(adapter.request_device(&DeviceDescriptor::default())).map_err(error)?;
        let scope = device.push_error_scope(ErrorFilter::Validation);
        let module = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("MentPy complex matmul"),
            source: ShaderSource::Wgsl(include_str!("matmul.wgsl").into()),
        });
        let pipeline = device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &module,
            entry_point: Some("multiply"),
            compilation_options: Default::default(),
            cache: None,
        });
        if let Some(e) = block_on(scope.pop()) {
            return Err(error(e));
        }
        Ok(Self {
            device,
            queue,
            pipeline,
            products: AtomicUsize::new(0),
        })
    }

    pub fn count(&self) -> usize {
        self.products.load(Ordering::Relaxed)
    }

    pub fn multiply(
        &self,
        a: &[Complex64],
        b: &[Complex64],
        shape: [usize; 4],
        adjoints: [bool; 2],
    ) -> Result<Vec<Complex64>> {
        let [batch, m, k, n] = shape;
        let [ah, bh] = adjoints;
        let limits = self.device.limits();
        let max_groups = limits.max_compute_workgroups_per_dimension as usize;
        let elements = batch * m * n;
        if [m.div_ceil(8), n.div_ceil(8), batch]
            .into_iter()
            .any(|x| x > max_groups)
            || a.len().max(b.len()).max(elements)
                > limits.max_storage_buffer_binding_size as usize / 8
        {
            candle_core::bail!(
                "Contraction exceeds GPU device limits. Use device='cpu' or a smaller pattern."
            );
        }
        let memory = self.device.push_error_scope(ErrorFilter::OutOfMemory);
        let validation = self.device.push_error_scope(ErrorFilter::Validation);
        let upload = |data: &[Complex64]| {
            let pairs: Vec<[f32; 2]> = data.iter().map(|z| [z.re as f32, z.im as f32]).collect();
            self.device.create_buffer_init(&util::BufferInitDescriptor {
                label: None,
                contents: bytemuck::cast_slice(&pairs),
                usage: BufferUsages::STORAGE,
            })
        };
        let a = upload(a);
        let b = upload(b);
        let size = (elements * 8) as u64;
        let buffer = |usage| {
            self.device.create_buffer(&BufferDescriptor {
                label: None,
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let out = buffer(BufferUsages::STORAGE | BufferUsages::COPY_SRC);
        let read = buffer(BufferUsages::MAP_READ | BufferUsages::COPY_DST);
        let dims = [
            m as u32,
            k as u32,
            n as u32,
            u32::from(ah) | (u32::from(bh) << 1),
        ];
        let params = self.device.create_buffer_init(&util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&dims),
            usage: BufferUsages::UNIFORM,
        });
        let entries: Vec<_> = [&a, &b, &out, &params]
            .into_iter()
            .enumerate()
            .map(|(i, buf)| BindGroupEntry {
                binding: i as u32,
                resource: buf.as_entire_binding(),
            })
            .collect();
        let group = self.device.create_bind_group(&BindGroupDescriptor {
            label: None,
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(n.div_ceil(8) as u32, m.div_ceil(8) as u32, batch as u32);
        }
        encoder.copy_buffer_to_buffer(&out, 0, &read, 0, size);
        let commands = encoder.finish();
        if let Some(e) = block_on(validation.pop()).or(block_on(memory.pop())) {
            return Err(error(e));
        }
        let submission = self.queue.submit([commands]);
        let (tx, rx) = std::sync::mpsc::channel();
        read.slice(..).map_async(MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.device
            .poll(PollType::Wait {
                submission_index: Some(submission),
                timeout: None,
            })
            .map_err(error)?;
        rx.recv().map_err(error)?.map_err(error)?;
        let bytes = read.slice(..).get_mapped_range().map_err(error)?;
        let result = bytemuck::cast_slice::<_, [f32; 2]>(&bytes)
            .iter()
            .map(|&[x, y]| Complex64::new(x as f64, y as f64))
            .collect();
        self.products.fetch_add(1, Ordering::Relaxed);
        Ok(result)
    }
}
