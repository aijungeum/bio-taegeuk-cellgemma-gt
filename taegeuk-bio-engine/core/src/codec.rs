pub const MASK30: u128 = (1 << 30) - 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i8)]
pub enum Trit {
    Neg = -1,
    Zero = 0,
    Pos = 1,
}

#[derive(Clone, Copy, Debug)]
pub struct TaegeukBlock128 {
    pub word: u128,
}

#[inline(always)]
pub fn derive_row_key(master_key: u128, block_idx: u64) -> u128 {
    let idx_mix = (block_idx as u128).wrapping_mul(0x9E37_79B9_7F4A_7C15_F39C_C060_5CED_C834);
    let mixed = master_key ^ idx_mix ^ (idx_mix.rotate_left(47));
    mixed & ((1u128 << 120) - 1)
}

#[inline(always)]
pub fn decrypt_120_inline(word: u128, row_key: u128) -> u128 {
    let c_120 = (word ^ row_key) & ((1 << 120) - 1);
    let w_d = c_120 & MASK30;
    let x_d = (c_120 >> 30) & MASK30;
    let y_d = (c_120 >> 60) & MASK30;
    let z_d = (c_120 >> 90) & MASK30;

    let z = z_d ^ ((w_d << 5) & MASK30) ^ (w_d >> 25);
    let y = y_d ^ ((z << 13) & MASK30) ^ (z >> 17);
    let x = x_d ^ ((y << 11) & MASK30) ^ (y >> 19);
    let w = w_d ^ ((x << 7) & MASK30) ^ (x >> 23);
    w | (x << 30) | (y << 60) | (z << 90)
}

#[inline(always)]
pub fn encrypt_120_inline(plain_120: u128, row_key: u128, header_bits: u128) -> u128 {
    let w = plain_120 & MASK30;
    let x = (plain_120 >> 30) & MASK30;
    let y = (plain_120 >> 60) & MASK30;
    let z = (plain_120 >> 90) & MASK30;

    let w_d = w ^ ((x << 7) & MASK30) ^ (x >> 23);
    let x_d = x ^ ((y << 11) & MASK30) ^ (y >> 19);
    let y_d = y ^ ((z << 13) & MASK30) ^ (z >> 17);
    let z_d = z ^ ((w_d << 5) & MASK30) ^ (w_d >> 25);

    let diffused = w_d | (x_d << 30) | (y_d << 60) | (z_d << 90);
    let enc_120 = (diffused ^ row_key) & ((1 << 120) - 1);
    (header_bits & !((1 << 120) - 1)) | enc_120
}

impl TaegeukBlock128 {
    pub fn encode_and_encrypt(
        trits: &[Trit; 72],
        row_key: u128,
        rho_reverse: bool,
        mode_flag: u8,
    ) -> Self {
        let mut payload_120: u128 = 0;

        for blk in 0..8 {
            let base = blk * 9;
            let mut b27 = [0u32; 3];

            for i in 0..3 {
                let d1 = (trits[base + i * 3] as i8 + 1) as u32;
                let d2 = (trits[base + i * 3 + 1] as i8 + 1) as u32;
                let d3 = (trits[base + i * 3 + 2] as i8 + 1) as u32;
                b27[i] = d1 + (d2 << 1) + d2 + (d3 << 3) + d3;
            }

            let b15 = (b27[0] + 27 * b27[1] + 729 * b27[2]) as u128;
            payload_120 |= (b15 & 0x7FFF) << (blk * 15);
        }

        let rho_bit = if rho_reverse { 1u128 } else { 0u128 };
        let header = (rho_bit << 127) | (7u128 << 124) | (((mode_flag & 0x0F) as u128) << 120);

        Self {
            word: encrypt_120_inline(payload_120, row_key, header),
        }
    }
}
