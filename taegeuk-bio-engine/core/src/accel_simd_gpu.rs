#![allow(dead_code)]

use crate::codec::{MASK30, TaegeukBlock128, derive_row_key};
use crate::zeromul::decode_base27_digits;
use rayon::prelude::*;
use std::borrow::Cow;
use wgpu::util::DeviceExt;
use wide::u32x4;

/// [백엔드 2] CPU SIMD (4-Lane u32x4 벡터 병렬 무곱셈 커널)
#[inline(always)]
pub fn simd_4way_dot_product(
    blocks: &[TaegeukBlock128; 4],
    row_keys: &[u128; 4],
    activations: &[i8; 72],
) -> [i32; 4] {
    let mut w_arr = [0u32; 4];
    let mut x_arr = [0u32; 4];
    let mut y_arr = [0u32; 4];
    let mut z_arr = [0u32; 4];
    let mut rho_arr = [0u32; 4];

    for lane in 0..4 {
        rho_arr[lane] = ((blocks[lane].word >> 127) & 1) as u32;
        let c_120 = (blocks[lane].word ^ row_keys[lane]) & ((1 << 120) - 1);
        w_arr[lane] = (c_120 & MASK30) as u32;
        x_arr[lane] = ((c_120 >> 30) & MASK30) as u32;
        y_arr[lane] = ((c_120 >> 60) & MASK30) as u32;
        z_arr[lane] = ((c_120 >> 90) & MASK30) as u32;
    }

    let mask30_v = u32x4::splat(MASK30 as u32);
    let w_d = u32x4::from(w_arr);
    let x_d = u32x4::from(x_arr);
    let y_d = u32x4::from(y_arr);
    let z_d = u32x4::from(z_arr);

    let z: u32x4 = z_d ^ ((w_d << 5) & mask30_v) ^ (w_d >> 25);
    let y: u32x4 = y_d ^ ((z << 13) & mask30_v) ^ (z >> 17);
    let x: u32x4 = x_d ^ ((y << 11) & mask30_v) ^ (y >> 19);
    let w: u32x4 = w_d ^ ((x << 7) & mask30_v) ^ (x >> 23);

    let w_plain = w.to_array();
    let x_plain = x.to_array();
    let y_plain = y.to_array();
    let z_plain = z.to_array();

    let mut plain_120s = [0u128; 4];
    for lane in 0..4 {
        plain_120s[lane] = (w_plain[lane] as u128)
            | ((x_plain[lane] as u128) << 30)
            | ((y_plain[lane] as u128) << 60)
            | ((z_plain[lane] as u128) << 90);
    }

    let mut acc = [0i32; 4];
    let mask15_v = u32x4::splat(0x7FFF);

    for blk in 0..8 {
        let shift = blk * 15;
        let sym_v = u32x4::from([
            ((plain_120s[0] >> shift) & 0x7FFF) as u32,
            ((plain_120s[1] >> shift) & 0x7FFF) as u32,
            ((plain_120s[2] >> shift) & 0x7FFF) as u32,
            ((plain_120s[3] >> shift) & 0x7FFF) as u32,
        ]) & mask15_v;

        // 정확 magic 상수(전수 검증): (x*46029)>>25 = x/729, (rem*607)>>14 = rem/27
        let b2: u32x4 = (sym_v * u32x4::splat(46029)) >> 25;
        let rem: u32x4 = sym_v - b2 * u32x4::splat(729);
        let b1: u32x4 = (rem * u32x4::splat(607)) >> 14;
        let b0: u32x4 = rem - b1 * u32x4::splat(27);

        let b0_a = b0.to_array();
        let b1_a = b1.to_array();
        let b2_a = b2.to_array();
        let base = blk * 9;

        for lane in 0..4 {
            let b27_arr = [b0_a[lane], b1_a[lane], b2_a[lane]];
            let rho_bit = rho_arr[lane];
            for i in 0..3 {
                let digits = decode_base27_digits(b27_arr[i]);
                for j in 0..3 {
                    let d = digits[j];
                    let active_mask = if d == 1 { 0i32 } else { -1i32 };
                    let neg_bit = if d == 0 { 1u32 } else { 0u32 };
                    let neg_mask = (0u32.wrapping_sub(neg_bit) ^ 0u32.wrapping_sub(rho_bit)) as i32;
                    let final_neg_bit = (neg_bit ^ rho_bit) as i32;
                    let act_val = activations[base + i * 3 + j] as i32;
                    acc[lane] += ((act_val ^ neg_mask).wrapping_add(final_neg_bit)) & active_mask;
                }
            }
        }
    }
    acc
}

pub fn eval_batch_cpu_simd(
    blocks: &[TaegeukBlock128],
    on_w: &[i8; 72],
    off_w: &[i8; 72],
    admet_w: &[i8; 72],
    master_key: u128,
    base_offset: u64,
) -> Vec<i32> {
    let chunks = blocks.len() / 4;
    let mut fitness_out = vec![0i32; blocks.len()];

    // 1. 4개 단위 SIMD 병렬 청크 처리
    fitness_out
        .par_chunks_mut(4)
        .enumerate()
        .take(chunks)
        .for_each(|(c_idx, out_slice)| {
            let i0 = c_idx * 4;
            let b4 = [blocks[i0], blocks[i0 + 1], blocks[i0 + 2], blocks[i0 + 3]];
            let k4 = [
                derive_row_key(master_key, base_offset + i0 as u64),
                derive_row_key(master_key, base_offset + (i0 + 1) as u64),
                derive_row_key(master_key, base_offset + (i0 + 2) as u64),
                derive_row_key(master_key, base_offset + (i0 + 3) as u64),
            ];
            let on_s = simd_4way_dot_product(&b4, &k4, on_w);
            let off_s = simd_4way_dot_product(&b4, &k4, off_w);
            let admet_s = simd_4way_dot_product(&b4, &k4, admet_w);

            for lane in 0..4 {
                out_slice[lane] = on_s[lane] - off_s[lane] + admet_s[lane];
            }
        });

    // 2. 4로 나누어떨어지지 않는 나머지 꼬리(1~3개) 블록 처리
    let tail_start = chunks * 4;
    for i in tail_start..blocks.len() {
        let rk = derive_row_key(master_key, base_offset + i as u64);
        let b = &blocks[i];
        let on_s = b.zero_mul_dot_product(on_w, rk, false);
        let off_s = b.zero_mul_dot_product(off_w, rk, false);
        let admet_s = b.zero_mul_dot_product(admet_w, rk, false);
        fitness_out[i] = on_s - off_s + admet_s;
    }

    fitness_out
}

/// [백엔드 3] GPU 컴퓨트 셰이더 (wgpu / Apple Metal / Vulkan INT32 Zero-MUL)
const WGSL_ZEROMUL_SHADER: &str = r#"
struct GpuInput {
    w0: u32, w1: u32, w2: u32, w3: u32,
    k0: u32, k1: u32, k2: u32, k3: u32,
};

@group(0) @binding(0) var<storage, read> inputs: array<GpuInput>;
@group(0) @binding(1) var<storage, read> weights: array<i32>;
@group(0) @binding(2) var<storage, read_write> outputs: array<i32>;

fn eval_dot(plain_w: u32, plain_x: u32, plain_y: u32, plain_z: u32, rho_bit: u32, w_offset: u32) -> i32 {
    var acc: i32 = 0;
    for (var blk: u32 = 0u; blk < 8u; blk = blk + 1u) {
        let bit_pos = blk * 15u;
        var x_sym: u32 = 0u;
        if (bit_pos == 0u) { x_sym = plain_w & 0x7FFFu; }
        else if (bit_pos == 15u) { x_sym = (plain_w >> 15u) & 0x7FFFu; }
        else if (bit_pos == 30u) { x_sym = plain_x & 0x7FFFu; }
        else if (bit_pos == 45u) { x_sym = (plain_x >> 15u) & 0x7FFFu; }
        else if (bit_pos == 60u) { x_sym = plain_y & 0x7FFFu; }
        else if (bit_pos == 75u) { x_sym = (plain_y >> 15u) & 0x7FFFu; }
        else if (bit_pos == 90u) { x_sym = plain_z & 0x7FFFu; }
        else { x_sym = (plain_z >> 15u) & 0x7FFFu; }

        // 정확 magic 상수(전수 검증): 이전 근사(23014/2^24, 38836/2^20)는 자릿수 범위를 위반
        let b2 = (x_sym * 46029u) >> 25u;
        let rem = x_sym - 729u * b2;

        let b1 = (rem * 607u) >> 14u;
        let b0 = rem - 27u * b1;

        var b27_arr = array<u32, 3>(b0, b1, b2);
        let base = blk * 9u;

        for (var i: u32 = 0u; i < 3u; i = i + 1u) {
            let sym = b27_arr[i];
            let d3 = (sym * 29u) >> 8u;
            let rem3 = sym - 9u * d3;
            let d2 = (rem3 * 86u) >> 8u;
            let d1 = rem3 - 3u * d2;
            var digits = array<u32, 3>(d1, d2, d3);

            for (var j: u32 = 0u; j < 3u; j = j + 1u) {
                let d = digits[j];
                let act_val = weights[w_offset + base + i * 3u + j];
                if (d != 1u) {
                    let neg_bit = select(0u, 1u, d == 0u) ^ rho_bit;
                    if (neg_bit == 1u) {
                        acc = acc - act_val;
                    } else {
                        acc = acc + act_val;
                    }
                }
            }
        }
    }
    return acc;
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let idx = global_id.x;
    if (idx >= arrayLength(&inputs)) {
        return;
    }

    let item = inputs[idx];
    let rho_bit = (item.w3 >> 31u) & 1u;

    let mask30: u32 = 0x3FFFFFFFu;
    let c0 = item.w0 ^ item.k0;
    let c1 = item.w1 ^ item.k1;
    let c2 = item.w2 ^ item.k2;
    let c3 = item.w3 ^ item.k3;

    let w_d = c0 & mask30;
    let x_d = ((c0 >> 30u) | (c1 << 2u)) & mask30;
    let y_d = ((c1 >> 28u) | (c2 << 4u)) & mask30;
    let z_d = ((c2 >> 26u) | (c3 << 6u)) & mask30;

    let z = z_d ^ ((w_d << 5u) & mask30) ^ (w_d >> 25u);
    let y = y_d ^ ((z << 13u) & mask30) ^ (z >> 17u);
    let x = x_d ^ ((y << 11u) & mask30) ^ (y >> 19u);
    let w = w_d ^ ((x << 7u) & mask30) ^ (x >> 23u);

    let on_s = eval_dot(w, x, y, z, rho_bit, 0u);
    let off_s = eval_dot(w, x, y, z, rho_bit, 72u);
    let admet_s = eval_dot(w, x, y, z, rho_bit, 144u);

    outputs[idx] = on_s - off_s + admet_s;
}
"#;

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuPackedInput {
    w0: u32,
    w1: u32,
    w2: u32,
    w3: u32,
    k0: u32,
    k1: u32,
    k2: u32,
    k3: u32,
}

pub struct GpuZeroMulEngine {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    pub adapter_name: String,
}

impl GpuZeroMulEngine {
    pub fn new() -> Option<Self> {
        pollster::block_on(async {
            let instance = wgpu::Instance::default();
            let adapter = instance
                .request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    ..Default::default()
                })
                .await
                .ok()?;
            let adapter_name = adapter.get_info().name;
            let (device, queue) = adapter
                .request_device(&wgpu::DeviceDescriptor::default())
                .await
                .ok()?;

            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("Taegeuk Zero-MUL Shader"),
                source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(WGSL_ZEROMUL_SHADER)),
            });

            let bind_group_layout =
                device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: None,
                    entries: &[
                        wgpu::BindGroupLayoutEntry {
                            binding: 0,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Buffer {
                                ty: wgpu::BufferBindingType::Storage { read_only: true },
                                has_dynamic_offset: false,
                                min_binding_size: None,
                            },
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 1,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Buffer {
                                ty: wgpu::BufferBindingType::Storage { read_only: true },
                                has_dynamic_offset: false,
                                min_binding_size: None,
                            },
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 2,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Buffer {
                                ty: wgpu::BufferBindingType::Storage { read_only: false },
                                has_dynamic_offset: false,
                                min_binding_size: None,
                            },
                            count: None,
                        },
                    ],
                });

            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[Some(&bind_group_layout)],
                immediate_size: 0,
            });

            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("Zero-MUL Pipeline"),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });

            Some(Self {
                device,
                queue,
                pipeline,
                bind_group_layout,
                adapter_name,
            })
        })
    }

    pub fn eval_batch_gpu(
        &self,
        blocks: &[TaegeukBlock128],
        on_w: &[i8; 72],
        off_w: &[i8; 72],
        admet_w: &[i8; 72],
        master_key: u128,
        base_offset: u64,
    ) -> Vec<i32> {
        let count = blocks.len();
        let gpu_inputs: Vec<GpuPackedInput> = blocks
            .par_iter()
            .enumerate()
            .map(|(i, b)| {
                let k = derive_row_key(master_key, base_offset + i as u64);
                GpuPackedInput {
                    w0: b.word as u32,
                    w1: (b.word >> 32) as u32,
                    w2: (b.word >> 64) as u32,
                    w3: (b.word >> 96) as u32,
                    k0: k as u32,
                    k1: (k >> 32) as u32,
                    k2: (k >> 64) as u32,
                    k3: (k >> 96) as u32,
                }
            })
            .collect();

        let mut packed_weights = Vec::with_capacity(216);
        packed_weights.extend(on_w.iter().map(|&v| v as i32));
        packed_weights.extend(off_w.iter().map(|&v| v as i32));
        packed_weights.extend(admet_w.iter().map(|&v| v as i32));

        let input_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytemuck::cast_slice(&gpu_inputs),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let weight_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytemuck::cast_slice(&packed_weights),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let out_size = (count * std::mem::size_of::<i32>()) as u64;
        let output_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: out_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: out_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: input_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: weight_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: output_buf.as_entire_binding(),
                },
            ],
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            cpass.set_pipeline(&self.pipeline);
            cpass.set_bind_group(0, &bind_group, &[]);
            let workgroups = ((count as u32) + 255) / 256;
            cpass.dispatch_workgroups(workgroups, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&output_buf, 0, &staging_buf, 0, out_size);
        self.queue.submit(Some(encoder.finish()));

        let slice = staging_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        let _ = rx.recv();

        let data = slice.get_mapped_range().expect("GPU 버퍼 매핑 실패");
        let result: Vec<i32> = bytemuck::cast_slice(&data).to_vec();
        drop(data);
        staging_buf.unmap();
        result
    }
}

/// [백엔드 4] CPU SIMD + GPU 하이브리드 이기종 동시 가속 (Heterogeneous Split)
pub fn eval_batch_hybrid_simd_gpu(
    gpu: &GpuZeroMulEngine,
    blocks: &[TaegeukBlock128],
    on_w: &[i8; 72],
    off_w: &[i8; 72],
    admet_w: &[i8; 72],
    master_key: u128,
    gpu_ratio_percent: usize,
) -> Vec<i32> {
    let split_idx = ((blocks.len() * gpu_ratio_percent) / 100) & !3;
    let (gpu_slice, cpu_slice) = blocks.split_at(split_idx);

    let (mut gpu_res, cpu_res) = rayon::join(
        || gpu.eval_batch_gpu(gpu_slice, on_w, off_w, admet_w, master_key, 0),
        || {
            eval_batch_cpu_simd(
                cpu_slice,
                on_w,
                off_w,
                admet_w,
                master_key,
                split_idx as u64,
            )
        },
    );

    gpu_res.extend(cpu_res);
    gpu_res
}
