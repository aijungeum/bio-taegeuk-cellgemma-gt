#![cfg(target_os = "macos")]
#![allow(dead_code)]

use crate::codec::{TaegeukBlock128, derive_row_key};
use metal::*;
use rayon::prelude::*;
use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::ffi::c_void;

const MSL_ZEROCOPY_SHADER: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct MasterKeyParams {
    uint k0;
    uint k1;
    uint k2;
    uint k3;
    ulong base_offset;
};

inline void derive_row_key_msl(constant MasterKeyParams& params, ulong idx, thread uint& rk0, thread uint& rk1, thread uint& rk2, thread uint& rk3) {
    ulong mul_lo = 0xF39CC0605CEDC834ul;
    ulong mul_hi = 0x9E3779B97F4A7C15ul;

    ulong p_lo = idx * mul_lo;
    ulong p_hi = mulhi(idx, mul_lo) + (idx * mul_hi);

    ulong rot_lo = (p_lo << 47ul) | (p_hi >> 17ul);
    ulong rot_hi = (p_hi << 47ul) | (p_lo >> 17ul);

    ulong mk_lo = ulong(params.k0) | (ulong(params.k1) << 32ul);
    ulong mk_hi = ulong(params.k2) | (ulong(params.k3) << 32ul);

    ulong res_lo = mk_lo ^ p_lo ^ rot_lo;
    ulong res_hi = mk_hi ^ p_hi ^ rot_hi;

    rk0 = uint(res_lo & 0xFFFFFFFFul);
    rk1 = uint((res_lo >> 32ul) & 0xFFFFFFFFul);
    rk2 = uint(res_hi & 0xFFFFFFFFul);
    rk3 = uint((res_hi >> 32ul) & 0xFFFFFFFFul);
}

inline int eval_dot_msl(uint plain_w, uint plain_x, uint plain_y, uint plain_z, uint rho_bit, constant int* weights) {
    int acc = 0;
    for (uint blk = 0u; blk < 8u; blk++) {
        uint x_sym = 0u;
        switch (blk) {
            case 0u: x_sym = plain_w & 0x7FFFu; break;
            case 1u: x_sym = (plain_w >> 15u) & 0x7FFFu; break;
            case 2u: x_sym = plain_x & 0x7FFFu; break;
            case 3u: x_sym = (plain_x >> 15u) & 0x7FFFu; break;
            case 4u: x_sym = plain_y & 0x7FFFu; break;
            case 5u: x_sym = (plain_y >> 15u) & 0x7FFFu; break;
            case 6u: x_sym = plain_z & 0x7FFFu; break;
            default: x_sym = (plain_z >> 15u) & 0x7FFFu; break;
        }

        uint b2 = (x_sym * 46029u) >> 25u;
        uint rem = x_sym - 729u * b2;

        uint b1 = (rem * 607u) >> 14u;
        uint b0 = rem - 27u * b1;

        uint b27[3] = { b0, b1, b2 };
        uint base = blk * 9u;

        for (uint i = 0u; i < 3u; i++) {
            uint sym = b27[i];
            uint d3 = (sym * 29u) >> 8u;
            uint rem3 = sym - 9u * d3;
            uint d2 = (rem3 * 86u) >> 8u;
            uint d1 = rem3 - 3u * d2;
            uint digits[3] = { d1, d2, d3 };

            for (uint j = 0u; j < 3u; j++) {
                uint d = digits[j];
                int act_val = weights[base + i * 3u + j];
                if (d != 1u) {
                    uint neg_bit = ((d == 0u) ? 1u : 0u) ^ rho_bit;
                    acc += (neg_bit == 1u) ? -act_val : act_val;
                }
            }
        }
    }
    return acc;
}

kernel void taegeuk_zerocopy_eval(
    device const uint4* blocks [[buffer(0)]],
    constant int* weights [[buffer(1)]],
    constant MasterKeyParams& params [[buffer(2)]],
    device int* outputs [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    uint4 b = blocks[gid];
    uint rho_bit = (b.w >> 31u) & 1u;

    uint rk0, rk1, rk2, rk3;
    derive_row_key_msl(params, params.base_offset + ulong(gid), rk0, rk1, rk2, rk3);

    uint mask30 = 0x3FFFFFFFu;
    uint c0 = b.x ^ rk0;
    uint c1 = b.y ^ rk1;
    uint c2 = b.z ^ rk2;
    uint c3 = b.w ^ rk3;

    uint w_d = c0 & mask30;
    uint x_d = ((c0 >> 30u) | (c1 << 2u)) & mask30;
    uint y_d = ((c1 >> 28u) | (c2 << 4u)) & mask30;
    uint z_d = ((c2 >> 26u) | (c3 << 6u)) & mask30;

    uint z = z_d ^ ((w_d << 5u) & mask30) ^ (w_d >> 25u);
    uint y = y_d ^ ((z << 13u) & mask30) ^ (z >> 17u);
    uint x = x_d ^ ((y << 11u) & mask30) ^ (y >> 19u);
    uint w = w_d ^ ((x << 7u) & mask30) ^ (x >> 23u);

    int on_s = eval_dot_msl(w, x, y, z, rho_bit, weights);
    int off_s = eval_dot_msl(w, x, y, z, rho_bit, weights + 72);
    int admet_s = eval_dot_msl(w, x, y, z, rho_bit, weights + 144);

    outputs[gid] = on_s - off_s + admet_s;
}
"#;

#[repr(C)]
struct MasterKeyParams {
    k0: u32,
    k1: u32,
    k2: u32,
    k3: u32,
    base_offset: u64,
}

pub struct SharedUmaBuffer<T> {
    ptr: *mut T,
    pub len: usize,
    layout: Layout,
    pub mtl_buffer: Buffer,
}

unsafe impl<T: Send> Send for SharedUmaBuffer<T> {}
unsafe impl<T: Sync> Sync for SharedUmaBuffer<T> {}

unsafe extern "C" {
    fn getpagesize() -> i32;
}

impl<T> SharedUmaBuffer<T> {
    pub fn new(device: &Device, len: usize) -> Self {
        let byte_size = len * std::mem::size_of::<T>();
        // 런타임 OS 페이지 크기 조회 (Apple Silicon 표준 16384, 안전 폴백 최소 4096 및 2의 거듭제곱 보장)
        let raw_page = unsafe { getpagesize() };
        let page_align = if raw_page > 0 && (raw_page as usize).is_power_of_two() {
            (raw_page as usize).max(4096)
        } else {
            16384usize
        };

        let aligned_size = (byte_size + page_align - 1) & !(page_align - 1);
        let layout = Layout::from_size_align(aligned_size.max(page_align), page_align).unwrap();

        let ptr = unsafe { alloc_zeroed(layout) as *mut T };
        let mtl_buffer = device.new_buffer_with_bytes_no_copy(
            ptr as *const c_void,
            aligned_size.max(page_align) as u64,
            MTLResourceOptions::StorageModeShared,
            None,
        );

        Self {
            ptr,
            len,
            layout,
            mtl_buffer,
        }
    }

    pub fn as_slice(&self) -> &[T] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [T] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl<T> Drop for SharedUmaBuffer<T> {
    fn drop(&mut self) {
        unsafe {
            std::ptr::write_bytes(self.ptr, 0, self.len);
            dealloc(self.ptr as *mut u8, self.layout);
        }
    }
}

pub struct AppleMetalZeroCopyEngine {
    pub device: Device,
    command_queue: CommandQueue,
    pipeline_state: ComputePipelineState,
    pub gpu_name: String,
}

impl AppleMetalZeroCopyEngine {
    pub fn new() -> Option<Self> {
        let device = Device::system_default()?;
        let gpu_name = device.name().to_string();
        let command_queue = device.new_command_queue();

        let options = CompileOptions::new();
        let library = device
            .new_library_with_source(MSL_ZEROCOPY_SHADER, &options)
            .ok()?;
        let kernel = library.get_function("taegeuk_zerocopy_eval", None).ok()?;
        let pipeline_state = device
            .new_compute_pipeline_state_with_function(&kernel)
            .ok()?;

        Some(Self {
            device,
            command_queue,
            pipeline_state,
            gpu_name,
        })
    }

    pub fn dispatch_uma_hybrid(
        &self,
        in_buf: &SharedUmaBuffer<TaegeukBlock128>,
        weight_buf: &Buffer,
        out_buf: &mut SharedUmaBuffer<i32>,
        on_w: &[i8; 72],
        off_w: &[i8; 72],
        admet_w: &[i8; 72],
        master_key: u128,
        gpu_percent: usize,
    ) {
        let total = in_buf.len;
        let gpu_count = (total * gpu_percent) / 100;
        let in_slice = in_buf.as_slice();
        let out_mtl = &out_buf.mtl_buffer;
        let out_slice = unsafe { std::slice::from_raw_parts_mut(out_buf.ptr, total) };
        let (_out_gpu, out_cpu) = out_slice.split_at_mut(gpu_count);

        rayon::join(
            || {
                if gpu_count > 0 {
                    let params = MasterKeyParams {
                        k0: master_key as u32,
                        k1: (master_key >> 32) as u32,
                        k2: (master_key >> 64) as u32,
                        k3: (master_key >> 96) as u32,
                        base_offset: 0,
                    };
                    let param_buf = self.device.new_buffer_with_data(
                        &params as *const MasterKeyParams as *const c_void,
                        std::mem::size_of::<MasterKeyParams>() as u64,
                        MTLResourceOptions::StorageModeShared,
                    );

                    let cmd_buffer = self.command_queue.new_command_buffer();
                    let encoder = cmd_buffer.new_compute_command_encoder();
                    encoder.set_compute_pipeline_state(&self.pipeline_state);
                    encoder.set_buffer(0, Some(&in_buf.mtl_buffer), 0);
                    encoder.set_buffer(1, Some(weight_buf), 0);
                    encoder.set_buffer(2, Some(&param_buf), 0);
                    encoder.set_buffer(3, Some(out_mtl), 0);

                    let thread_group_size = MTLSize::new(256, 1, 1);
                    let grid_size = MTLSize::new(gpu_count as u64, 1, 1);
                    encoder.dispatch_threads(grid_size, thread_group_size);
                    encoder.end_encoding();

                    cmd_buffer.commit();
                    cmd_buffer.wait_until_completed();
                }
            },
            || {
                out_cpu
                    .par_iter_mut()
                    .enumerate()
                    .for_each(|(offset, res_slot)| {
                        let global_idx = gpu_count + offset;
                        let rk = derive_row_key(master_key, global_idx as u64);
                        let b = &in_slice[global_idx];
                        *res_slot = b.zero_mul_dot_product(on_w, rk, false)
                            - b.zero_mul_dot_product(off_w, rk, false)
                            + b.zero_mul_dot_product(admet_w, rk, false);
                    });
            },
        );
    }
}
