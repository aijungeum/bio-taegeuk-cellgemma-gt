// src/dude_benchmark.rs
// 신약 발굴 표준 가상 스크리닝 벤치마크(DUD-E / MoleculeNet) AUROC 및 EF1% 정량 평가 모듈

use taegeuk_bio_core::codec::{TaegeukBlock128, derive_row_key};
use taegeuk_bio_core::smiles_mapper::{
    build_binding_mode_separated_models, get_extended_egfr_reference_library, smiles_to_72trits,
};
use rayon::prelude::*;
use std::fs::File;
use std::io::{self, BufRead, BufReader};
use std::path::Path;

/// 벤치마크 평가 결과 지표
#[derive(Clone, Debug)]
pub struct ScreeningMetrics {
    pub total_compounds: usize,
    pub active_count: usize,
    pub decoy_count: usize,
    pub auroc: f64,
    pub ef_1_percent: f64,
    pub ef_5_percent: f64,
    pub elapsed_ms: f64,
}

/// DUD-E 표준 SMILES 파일(`actives_final.ism` / `decoys_final.ism`) 로더
pub fn load_dude_ism_file<P: AsRef<Path>>(path: P) -> io::Result<Vec<String>> {
    let file = File::open(path)?;
    let reader = BufReader::new(file);
    let mut smiles_list = Vec::new();

    for line_res in reader.lines() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if let Some(smi) = trimmed.split_whitespace().next() {
            smiles_list.push(smi.to_string());
        }
    }
    Ok(smiles_list)
}

/// 동점(Tie) 보정이 적용된 정확한 AUROC 및 EF1% / EF5% 산출 함수
pub fn compute_auroc_and_ef(scores: &[(i32, bool)]) -> (f64, f64, f64) {
    let total = scores.len();
    let n_pos = scores.iter().filter(|&&(_, is_act)| is_act).count();
    let n_neg = total.saturating_sub(n_pos);

    if n_pos == 0 || n_neg == 0 {
        return (0.5, 0.0, 0.0);
    }

    let mut sorted = scores.to_vec();
    sorted.sort_by(|a, b| b.0.cmp(&a.0));

    let mut rank_sum_pos = 0.0f64;
    let mut i = 0;
    while i < total {
        let mut j = i + 1;
        while j < total && sorted[j].0 == sorted[i].0 {
            j += 1;
        }
        let avg_desc_rank = ((i + 1) + j) as f64 / 2.0;
        let avg_asc_rank = (total as f64) - avg_desc_rank + 1.0;

        let pos_in_tie = sorted[i..j].iter().filter(|&&(_, act)| act).count();
        rank_sum_pos += (pos_in_tie as f64) * avg_asc_rank;
        i = j;
    }

    let u_stat = rank_sum_pos - (n_pos as f64) * ((n_pos + 1) as f64) / 2.0;
    let auroc = u_stat / ((n_pos as f64) * (n_neg as f64));

    let base_rate = (n_pos as f64) / (total as f64);
    let top_1_n = ((total as f64) * 0.01).ceil().max(1.0) as usize;
    let hits_1 = sorted.iter().take(top_1_n).filter(|&&(_, act)| act).count();
    let ef_1 = ((hits_1 as f64) / (top_1_n as f64)) / base_rate;

    let top_5_n = ((total as f64) * 0.05).ceil().max(1.0) as usize;
    let hits_5 = sorted.iter().take(top_5_n).filter(|&&(_, act)| act).count();
    let ef_5 = ((hits_5 as f64) / (top_5_n as f64)) / base_rate;

    (auroc, ef_1, ef_5)
}

/// 실무형 기전 분리 모델(Multi-Mode) 기반 대규모 가상 스크리닝 벤치마크
pub fn evaluate_virtual_screening_benchmark(
    actives: &[String],
    decoys: &[String],
    master_key: u128,
) -> ScreeningMetrics {
    let (mode_profiles, shared_off, shared_admet) = build_binding_mode_separated_models();

    let mut dataset: Vec<(&str, bool)> = Vec::with_capacity(actives.len() + decoys.len());
    for s in actives {
        dataset.push((s.as_str(), true));
    }
    for s in decoys {
        dataset.push((s.as_str(), false));
    }

    let encrypted_lib: Vec<(TaegeukBlock128, bool)> = dataset
        .par_iter()
        .enumerate()
        .map(|(idx, &(smi, is_act))| {
            let trits = smiles_to_72trits(smi);
            let rk = derive_row_key(master_key, idx as u64);
            let blk = TaegeukBlock128::encode_and_encrypt(&trits, rk, false, 0b0100);
            (blk, is_act)
        })
        .collect();

    // 순수 암호문 상태 인라인 Zero-MUL 가상 스크리닝 (4개 기전별 독립 평가 후 최고 적합 기전 채택)
    let start = std::time::Instant::now();
    let scored: Vec<(i32, bool)> = encrypted_lib
        .par_iter()
        .enumerate()
        .map(|(idx, (blk, is_act))| {
            let rk = derive_row_key(master_key, idx as u64);
            let best_on = mode_profiles
                .iter()
                .map(|p| blk.zero_mul_dot_product(&p.on_target_weights, rk, false))
                .max()
                .unwrap_or(0);
            let off = blk.zero_mul_dot_product(&shared_off, rk, false);
            let admet = blk.zero_mul_dot_product(&shared_admet, rk, false);
            (best_on - off + admet, *is_act)
        })
        .collect();
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;

    let (auroc, ef_1_percent, ef_5_percent) = compute_auroc_and_ef(&scored);

    ScreeningMetrics {
        total_compounds: scored.len(),
        active_count: actives.len(),
        decoy_count: decoys.len(),
        auroc,
        ef_1_percent,
        ef_5_percent,
        elapsed_ms,
    }
}

/// 외부 DUD-E 파일 미존재 시 사용하는 내장 폴백 코호트
pub fn build_builtin_dude_egfr_cohort() -> (Vec<String>, Vec<String>) {
    let (act_refs, dec_refs) = get_extended_egfr_reference_library();
    let actives: Vec<String> = act_refs.iter().map(|&s| s.to_string()).collect();
    let decoys: Vec<String> = dec_refs.iter().map(|&s| s.to_string()).collect();
    (actives, decoys)
}
