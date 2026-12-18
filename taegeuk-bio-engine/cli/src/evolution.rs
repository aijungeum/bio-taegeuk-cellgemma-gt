use taegeuk_bio_core::codec::{TaegeukBlock128, Trit, decrypt_120_inline, derive_row_key, encrypt_120_inline};
use rayon::prelude::*;

use taegeuk_bio_core::molecule::MoleculeCandidate;

pub use taegeuk_bio_core::molecule::FastRng;

pub fn run_parallel_evolution_benchmark(
    pop_size: usize,
    generations: usize,
    on_target_w: &[i8; 72],
    off_target_w: &[i8; 72],
    admet_sa_w: &[i8; 72],
    master_key: u128,
    rng_salt: u64,
) -> (Vec<MoleculeCandidate>, u64) {
    let mut population: Vec<TaegeukBlock128> = (0..pop_size)
        .into_par_iter()
        .map(|i| {
            let mut rng =
                FastRng(0x2026_1208_9422_5001
                    ^ rng_salt
                    ^ ((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)));
            let mut trits = [Trit::Zero; 72];
            for t in trits.iter_mut() {
                *t = match rng.next_u64() % 3 {
                    0 => Trit::Neg,
                    1 => Trit::Zero,
                    _ => Trit::Pos,
                };
            }
            let row_key = derive_row_key(master_key, i as u64);
            TaegeukBlock128::encode_and_encrypt(&trits, row_key, false, 0b0100)
        })
        .collect();

    let mut total_mac_ops: u64 = 0;

    for generation in 0..generations {
        let mut evaluated: Vec<MoleculeCandidate> = population
            .par_iter()
            .enumerate()
            .map(|(i, blk)| {
                let row_key = derive_row_key(master_key, i as u64);
                let on_s = blk.zero_mul_dot_product(on_target_w, row_key, false);
                let off_s = blk.zero_mul_dot_product(off_target_w, row_key, false);
                let admet_s = blk.zero_mul_dot_product(admet_sa_w, row_key, false);
                MoleculeCandidate {
                    orig_idx: i as u64,
                    block: *blk,
                    on_score: on_s,
                    off_score: off_s,
                    admet_score: admet_s,
                    fitness: on_s - off_s + admet_s,
                }
            })
            .collect();

        total_mac_ops += (pop_size as u64) * 72 * 3;
        evaluated.par_sort_unstable_by(|a, b| b.fitness.cmp(&a.fitness));
        let elite_count = (pop_size / 5).max(2);

        let next_pop: Vec<TaegeukBlock128> = (0..pop_size)
            .into_par_iter()
            .map(|idx| {
                let new_key = derive_row_key(master_key, idx as u64);
                if idx < elite_count {
                    let old_key = derive_row_key(master_key, evaluated[idx].orig_idx);
                    let plain = decrypt_120_inline(evaluated[idx].block.word, old_key);
                    let re_enc = encrypt_120_inline(plain, new_key, evaluated[idx].block.word);
                    TaegeukBlock128 { word: re_enc }
                } else {
                    let mut rng = FastRng(
                        0x9422_5001_2026_1208 ^ rng_salt
                            ^ ((generation as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
                            ^ ((idx as u64).wrapping_mul(0x94D0_49BB_1331_11EB)),
                    );
                    let p1_idx = (rng.next_u64() as usize) % elite_count;
                    let p2_idx = (rng.next_u64() as usize) % elite_count;

                    let p1_key = derive_row_key(master_key, evaluated[p1_idx].orig_idx);
                    let p2_key = derive_row_key(master_key, evaluated[p2_idx].orig_idx);

                    let p1_plain = decrypt_120_inline(evaluated[p1_idx].block.word, p1_key);
                    let p2_plain = decrypt_120_inline(evaluated[p2_idx].block.word, p2_key);

                    let mut child_plain: u128 = 0;
                    for sym_idx in 0..8 {
                        let shift = sym_idx * 15;
                        let mask15 = 0x7FFFu128 << shift;
                        let selected_sym = if (rng.next_u64() & 1) == 0 {
                            (p1_plain & mask15) >> shift
                        } else {
                            (p2_plain & mask15) >> shift
                        } as u32;

                        let final_sym = if (rng.next_u64() & 0b11) == 0 {
                            19_682u32.saturating_sub(selected_sym)
                        } else {
                            selected_sym
                        };
                        child_plain |= ((final_sym as u128) & 0x7FFF) << shift;
                    }

                    let child_word =
                        encrypt_120_inline(child_plain, new_key, evaluated[p1_idx].block.word);
                    TaegeukBlock128 { word: child_word }
                }
            })
            .collect();

        evaluated
            .par_iter_mut()
            .for_each(|cand| cand.block.zeroize());
        population = next_pop;
    }

    let mut final_results: Vec<MoleculeCandidate> = population
        .par_iter()
        .enumerate()
        .map(|(i, blk)| {
            let row_key = derive_row_key(master_key, i as u64);
            let on_s = blk.zero_mul_dot_product(on_target_w, row_key, false);
            let off_s = blk.zero_mul_dot_product(off_target_w, row_key, false);
            let admet_s = blk.zero_mul_dot_product(admet_sa_w, row_key, false);
            MoleculeCandidate {
                orig_idx: i as u64,
                block: *blk,
                on_score: on_s,
                off_score: off_s,
                admet_score: admet_s,
                fitness: on_s - off_s + admet_s,
            }
        })
        .collect();

    total_mac_ops += (pop_size as u64) * 72 * 3;
    final_results.par_sort_unstable_by(|a, b| b.fitness.cmp(&a.fitness));

    (final_results, total_mac_ops)
}
