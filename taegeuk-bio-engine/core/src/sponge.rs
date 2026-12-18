// taegeuk dualradix sponge hash
//
use crate::aje_pua::encode_17_char_aje_digest;
use crate::molecule::MoleculeCandidate;

#[inline(always)]
fn gf16_mul(mut a: u8, mut b: u8) -> u8 {
    let mut p: u8 = 0;
    for _ in 0..4 {
        let mask = 0u8.wrapping_sub(b & 1);
        p ^= a & mask;
        let hi = a & 0x08;
        a = (a << 1) & 0x0F;
        let red_mask = 0u8.wrapping_sub((hi >> 3) & 1);
        a ^= 0x03 & red_mask;
        b >>= 1;
    }
    p & 0x0F
}

#[inline(always)]
fn mds_mix_word(word16: u16) -> u16 {
    let n0 = (word16 & 0x0F) as u8;
    let n1 = ((word16 >> 4) & 0x0F) as u8;
    let n2 = ((word16 >> 8) & 0x0F) as u8;
    let n3 = ((word16 >> 12) & 0x0F) as u8;

    let y0 = gf16_mul(1, n0) ^ gf16_mul(2, n1) ^ gf16_mul(4, n2) ^ gf16_mul(9, n3);
    let y1 = gf16_mul(9, n0) ^ gf16_mul(1, n1) ^ gf16_mul(2, n2) ^ gf16_mul(4, n3);
    let y2 = gf16_mul(4, n0) ^ gf16_mul(9, n1) ^ gf16_mul(1, n2) ^ gf16_mul(2, n3);
    let y3 = gf16_mul(2, n0) ^ gf16_mul(4, n1) ^ gf16_mul(9, n2) ^ gf16_mul(1, n3);

    (y0 as u16) | ((y1 as u16) << 4) | ((y2 as u16) << 8) | ((y3 as u16) << 12)
}

pub struct TaegeukSponge512 {
    state: [u64; 8],
}

impl TaegeukSponge512 {
    pub fn new() -> Self {
        Self {
            state: [
                0x243F_6A88_85A3_08D3,
                0x1319_8A2E_0370_7344,
                0xA409_3822_299F_31D0,
                0x082E_FA98_EC4E_6C89,
                0x4528_21E6_38D0_1377,
                0xBE54_66CF_34E9_0C6C,
                0xC0AC_29B7_C97C_50DD,
                0x3F84_D5B5_B547_0917,
            ],
        }
    }

    fn permute_18_rounds(&mut self) {
        const ROTATIONS: [u32; 8] = {
            let r0 = 7;
            let r1 = 11;
            let r2 = 13;
            let r3 = 17;
            let r4 = 19;
            let r5 = 23;
            let r6 = 29;
            let r7 = 31;
            [r0, r1, r2, r3, r4, r5, r6, r7]
        };

        for round in 0..18u64 {
            let polarity_mask = if (round & 3) == 0 {
                0xFFFF_FFFF_FFFF_FFFFu64
            } else {
                0x0000_0000_0000_0000u64
            };

            for i in 0..8 {
                let mut w = self.state[i];
                let c0 = mds_mix_word((w & 0xFFFF) as u16) as u64;
                let c1 = mds_mix_word(((w >> 16) & 0xFFFF) as u16) as u64;
                let c2 = mds_mix_word(((w >> 32) & 0xFFFF) as u16) as u64;
                let c3 = mds_mix_word(((w >> 48) & 0xFFFF) as u16) as u64;
                w = c0 | (c1 << 16) | (c2 << 32) | (c3 << 48);
                self.state[i] =
                    w.rotate_left(ROTATIONS[i]) ^ (round.wrapping_mul(0x9E37_79B9_7F4A_7C15));
            }

            let prev = self.state;
            for i in 0..8 {
                let next1 = prev[(i + 1) & 7];
                let next2 = prev[(i + 2) & 7];
                self.state[i] =
                    prev[i] ^ ((!next1) & next2) ^ (polarity_mask & (1u64 << (round * 3)));
            }
        }
    }

    pub fn absorb_256(&mut self, block: [u64; 4]) {
        for i in 0..4 {
            self.state[i] ^= block[i];
        }
        self.permute_18_rounds();
    }

    pub fn squeeze_17_char_ip_digest(&mut self) -> (String, String, String) {
        self.permute_18_rounds();
        let d0 = self.state[0];
        let d1 = self.state[1];
        let d2 = self.state[2];
        let d3 = self.state[3];

        let hex_digest = format!("{:016X}{:016X}{:016X}{:016X}", d0, d1, d2, d3);
        let (digest_17, codepoints) = encode_17_char_aje_digest([d0, d1, d2, d3]);
        (hex_digest, digest_17, codepoints)
    }
}

pub fn sign_novel_drug_ip(
    cand: &MoleculeCandidate,
    timestamp_unix: u64,
    researcher_id: u64,
) -> (String, String, String) {
    let mut sponge = TaegeukSponge512::new();

    let w_lo = cand.block.word as u64;
    let w_hi = (cand.block.word >> 64) as u64;
    sponge.absorb_256([w_lo, w_hi, timestamp_unix, researcher_id]);

    let score_pack_1 = ((cand.on_score as u32 as u64) << 32) | (cand.off_score as u32 as u64);
    let score_pack_2 = ((cand.admet_score as u32 as u64) << 32) | (cand.fitness as u32 as u64);
    sponge.absorb_256([
        score_pack_1,
        score_pack_2,
        0x8000_0000_0000_0000,
        0x0000_0000_0000_0001,
    ]);

    sponge.squeeze_17_char_ip_digest()
}
