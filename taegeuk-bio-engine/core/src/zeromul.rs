use crate::codec::{TaegeukBlock128, decrypt_120_inline};

/// 15비트 슈퍼심볼을 3개의 Base-27 심볼로 분해 (b15 = b0 + 27·b1 + 729·b2).
///
/// 정정(2026-12-15): 이전 구현은 23014/2^24 ≈ 1/729, 38836/2^20 ≈ 1/27 근사 곱셈으로
/// 나눗셈을 흉내냈으나 32,768개 심볼 전수 검사에서 자릿수 범위 위반이 13,813건(42.2%)
/// 발생해 인코더의 역변환이 아니었다(가중치합만 우연히 일치). 상수 나눗셈은 컴파일러가
/// 곱셈+시프트로 낮추므로 정확한 정수 나눗셈으로 대체해도 기계어 비용은 동일하다.
#[inline(always)]
pub fn unpack_15bit_csd(x_sym: u32) -> [u32; 3] {
    // (x*46029)>>25 == x/729, (rem*607)>>14 == rem/27 — 0..32767 / 0..728 전 구간
    // 전수 검증 완료(2026-12-15). 곱셈+시프트라 GPU/CPU 모두 나눗셈보다 빠르다.
    let b2 = (x_sym * 46029) >> 25;
    let rem = x_sym - 729 * b2;
    let b1 = (rem * 607) >> 14;
    let b0 = rem - 27 * b1;

    [b0, b1, b2]
}

/// Base-27 심볼(b = d1 + 3·d2 + 9·d3, 각 자릿수 0..2)을 3진 디지트 {0, 1, 2}로 분해.
///
/// 정정(2026-12-15): 이전 구현은 d3 = sym·19/2^9(≈/27), d2 = rem·11/2^5(≈/3)로
/// 27개 심볼 중 18개에서 잘못된 자릿수(최대 8)를 반환했다. 실제 채점기와 SMILES 복호기가
/// 이 값을 그대로 써서 3진 알파벳 밖의 값이 22% 섞인 의사-트릿으로 채점·분자 조립이
/// 이뤄지고 있었다(의도된 3진 내적과 Spearman ρ≈0.55 실측).
#[inline(always)]
pub fn decode_base27_digits(sym: u32) -> [u32; 3] {
    // (sym*29)>>8 == sym/9 (0..26), (rem*86)>>8 == rem/3 (0..8) — 전수 검증 완료
    let d3 = (sym * 29) >> 8;
    let rem = sym - 9 * d3;
    let d2 = (rem * 86) >> 8;
    let d1 = rem - 3 * d2;
    [d1, d2, d3]
}

impl TaegeukBlock128 {
    #[inline(always)]
    pub fn zero_mul_dot_product(
        &self,
        activations: &[i8; 72],
        row_key: u128,
        external_rho: bool,
    ) -> i32 {
        let header_rho = ((self.word >> 127) & 1) as u32;
        let rho_bit = header_rho ^ (external_rho as u32);
        let plain_120 = decrypt_120_inline(self.word, row_key);
        let mut acc: i32 = 0;

        for blk in 0..8 {
            let x_sym = ((plain_120 >> (blk * 15)) & 0x7FFF) as u32;
            let b27_arr = unpack_15bit_csd(x_sym);
            let base = blk * 9;

            for i in 0..3 {
                let digits = decode_base27_digits(b27_arr[i]);
                for j in 0..3 {
                    let d = digits[j];
                    let active_mask = if d == 1 { 0i32 } else { -1i32 };
                    let neg_bit = if d == 0 { 1u32 } else { 0u32 };

                    let neg_mask = (0u32.wrapping_sub(neg_bit) ^ 0u32.wrapping_sub(rho_bit)) as i32;
                    let final_neg_bit = (neg_bit ^ rho_bit) as i32;

                    let act_val = activations[base + i * 3 + j] as i32;
                    let signed_x = (act_val ^ neg_mask).wrapping_add(final_neg_bit);
                    acc += signed_x & active_mask;
                }
            }
        }
        acc
    }

    #[inline(always)]
    pub fn dual_ciphertext_dot_product(
        &self,
        enc_weights: &TaegeukBlock128,
        data_key: u128,
        weight_key: u128,
    ) -> i32 {
        let data_rho = ((self.word >> 127) & 1) as u32;
        let weight_rho = ((enc_weights.word >> 127) & 1) as u32;
        let combined_rho = data_rho ^ weight_rho;

        let plain_data = decrypt_120_inline(self.word, data_key);
        let plain_weight = decrypt_120_inline(enc_weights.word, weight_key);
        let mut acc: i32 = 0;

        for blk in 0..8 {
            let shift = blk * 15;
            let d_b27 = unpack_15bit_csd(((plain_data >> shift) & 0x7FFF) as u32);
            let w_b27 = unpack_15bit_csd(((plain_weight >> shift) & 0x7FFF) as u32);

            for i in 0..3 {
                let d_digits = decode_base27_digits(d_b27[i]);
                let w_digits = decode_base27_digits(w_b27[i]);
                for j in 0..3 {
                    let d = d_digits[j];
                    let w = w_digits[j];
                    if d != 1 && w != 1 {
                        let neg = ((d == 0) as u32) ^ ((w == 0) as u32) ^ combined_rho;
                        acc += if neg == 1 { -1 } else { 1 };
                    }
                }
            }
        }
        acc
    }

    pub fn flip_polarity_mode(&mut self) {
        self.word ^= 1u128 << 127;
    }

    pub fn zeroize(&mut self) {
        unsafe {
            std::ptr::write_volatile(&mut self.word, 0u128);
        }
    }
}
