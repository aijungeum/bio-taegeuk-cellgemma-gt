// compat_shim — decode_72trits (codec·zeromul 순수 연산만 사용, MLX/LLM 의존 없음)
use crate::codec::{TaegeukBlock128, decrypt_120_inline};
use crate::zeromul::{decode_base27_digits, unpack_15bit_csd};

pub fn decode_72trits(block: &TaegeukBlock128, row_key: u128) -> [i32; 72] {
    let plain_120 = decrypt_120_inline(block.word, row_key);
    let mut trits = [0i32; 72];

    for blk in 0..8 {
        let x_sym = ((plain_120 >> (blk * 15)) & 0x7FFF) as u32;
        let b27 = unpack_15bit_csd(x_sym);
        let base = blk * 9;
        for i in 0..3 {
            let digits = decode_base27_digits(b27[i]);
            for j in 0..3 {
                trits[base + i * 3 + j] = (digits[j] as i32) - 1;
            }
        }
    }
    trits
}

