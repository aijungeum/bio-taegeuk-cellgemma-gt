#[cfg(target_os = "macos")]
mod bridge;

mod cli;
mod dude_benchmark;
mod evolution;
mod io_container;
mod report_export;

use cli::CliConfig;
use io_container::convert_vcf_to_tgdna;
use std::path::Path;
use taegeuk_bio_core::codec::{derive_row_key, TaegeukBlock128, Trit};

fn main() {
    let cfg = CliConfig::parse();
    // 어휘 로딩(1회) — --vocab 미지정 시 내장 기본값(기존 동작 보존)
    taegeuk_bio_core::vocab::load(cfg.vocab_path.as_deref()).expect("어휘 로딩 실패");
    // --seed 지정 시 master_key를 주입(3시드 반복 실험 재현성). 미지정 시 기존 상수.
    let session_key: u128 = cfg
        .seed
        .unwrap_or(0x9E37_79B9_7F4A_7C15_F39C_C060_5CED_C834);

    // [모드 B2] tar/csv 스트림 SMILES 고속 필터(xz -dc 파이프용)
    if let Some(path) = &cfg.scan_smiles {
        bridge::cellgemma::scan_smiles_stdin(path).expect("SMILES 스캔 실패");
        return;
    }

    // [모드 B3] 평문 CSV(해제본) 병렬 스캔 — mmap + rayon 필터·해시 유니크화
    if let Some(csv) = &cfg.scan_csv {
        let out = cfg
            .scan_csv_out
            .clone()
            .unwrap_or_else(|| "zinc_candidates_parallel.smi".to_string());
        bridge::cellgemma::scan_csv_parallel(csv, &out, cfg.scan_limit)
            .expect("병렬 CSV 스캔 실패");
        return;
    }

    // [모드 B0] 통합 스캔 — 기본: 해제(1회 캐시) 후 병렬; --no-decompress면 스트림 순차
    if let Some(path) = &cfg.scan {
        if cfg.no_decompress {
            // 해제 없이 stdin tar 스트림을 순차 필터(xz -dc … | engine --scan X --no-decompress)
            let out = cfg.scan_out.clone().unwrap_or_else(|| "zinc_candidates.smi".into());
            bridge::cellgemma::scan_smiles_stdin(&out).expect("스트림 스캔 실패");
            return;
        }
        let out = cfg
            .scan_out
            .clone()
            .unwrap_or_else(|| "zinc_candidates_parallel.smi".into());
        // tar.xz면: 해제 캐시(기본 <stem>.csv)를 확인/생성 후 병렬 스캔. csv면 바로.
        let csv = if path.ends_with(".xz") {
            let cache = cfg.cache.clone().unwrap_or_else(|| {
                let p = std::path::Path::new(path);
                let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("data");
                // "zinc20.tar.xz" → "zinc20.csv" (이중 확장자 정리)
                let stem = stem.strip_suffix(".tar").unwrap_or(stem);
                p.with_file_name(format!("{stem}.csv"))
                    .to_string_lossy()
                    .to_string()
            });
            if !Path::new(&cache).exists() {
                bridge::cellgemma::extract_csv_member(path, &cache).expect("해제 캐시 생성 실패");
            }
            cache
        } else {
            path.clone()
        };
        bridge::cellgemma::scan_csv_parallel(&csv, &out, cfg.scan_limit)
            .expect("병렬 스캔 실패");
        return;
    }

    // [모드 C] 연구 계측: 고정 SMILES 목록을 가중치 변형별로 채점(알고리즘 무변경)
    if let Some(path) = &cfg.score_smiles {
        let variant = bridge::cellgemma::WeightVariant::parse(&cfg.weight_variant);
        bridge::cellgemma::score_smiles_file(
            path,
            cfg.pdb_path.as_deref(),
            variant,
            cfg.seeds_file.as_deref(),
            cfg.centroid_smiles.as_deref(),
            cfg.centroid_on_smiles.as_deref(),
            cfg.center_encoding,
            cfg.center_weights,
            cfg.dump_trits,
            cfg.dump_weights.as_deref(),
        )
        .expect("SMILES 채점 실패");
        return;
    }

    // [모드 A] CellGemma MLX-8bit 양방향 폐루프 고속 실행 모드
    if let (Some(cg_in), Some(cg_out)) = (&cfg.cg_in_path, &cfg.cg_out_path) {
        let dump = match (cfg.dump_sample, cfg.dump_path.clone()) {
            (Some(n), Some(path)) => Some(bridge::cellgemma::DumpSpec {
                path,
                n,
                seed: cfg.dump_seed,
            }),
            _ => None,
        };
        bridge::cellgemma::run_cellgemma_closed_loop_step(
            cg_in,
            cg_out,
            cfg.pdb_path.as_deref(),
            cfg.pop_size,
            cfg.generations,
            cfg.top_k,
            cfg.gpu_ratio,
            session_key,
            dump,
            cfg.rng_seed,
            bridge::cellgemma::WeightVariant::parse(&cfg.weight_variant),
        )
        .expect("CellGemma 폐루프 브릿지 실행 실패");
        return;
    }

    // [모드 B] 단독 파이프라인 검증 및 벤치마크 모드
    println!("=== bio-taegeuk-zeromul-cellgemma 단독 검증 모드 ===");
    let mut genome = [Trit::Pos; 72];
    genome[1] = Trit::Zero;
    genome[2] = Trit::Neg;
    let weights = [2i8; 72];

    let mut blk = TaegeukBlock128::encode_and_encrypt(&genome, session_key, false, 0b0001);
    let fwd = blk.zero_mul_dot_product(&weights, session_key, false);
    blk.flip_polarity_mode();
    let inv = blk.zero_mul_dot_product(&weights, session_key, false);
    assert_eq!(fwd + inv, 0);
    blk.zeroize();
    println!(
        "  - Zero-MUL 대칭성 및 Zeroize 검증 완료 (정방향: {}, 반전: {})",
        fwd, inv
    );

    if Path::new(&cfg.vcf_path).exists() {
        let out_tgdna = format!("{}.tgdna", cfg.vcf_path);
        if let Ok(hdr) = convert_vcf_to_tgdna(&cfg.vcf_path, &out_tgdna, session_key) {
            println!(
                "  - VCF 암호화 압축 완료: {} SNP -> {} 블록",
                hdr.total_trits, hdr.total_blocks
            );
        }
    }

    let seed_path = "cg_uma_workspace/default_seeds.tsv";
    let out_path = "cg_uma_workspace/default_out.jsonl";
    let _ = std::fs::create_dir_all("cg_uma_workspace");
    std::fs::write(
        seed_path,
        "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1\t1.65\t-0.75\n\
         O=C(Nc1ccc(N2CCNCC2)cc1)c1cc(Cl)ccc1Oc1ccc(F)cc1\t1.80\t-0.90\n",
    )
    .unwrap();

    let t0 = std::time::Instant::now();
    bridge::cellgemma::run_cellgemma_closed_loop_step(
        seed_path,
        out_path,
        cfg.pdb_path.as_deref(),
        cfg.pop_size,
        cfg.generations,
        cfg.top_k,
        cfg.gpu_ratio,
        session_key,
        None,
        cfg.rng_seed,
        bridge::cellgemma::WeightVariant::parse(&cfg.weight_variant),
    )
    .expect("기본 폐루프 스텝 실패");

    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    let total_evals = cfg.pop_size * (cfg.generations + 1);
    println!(
        "  - UMA Zero-Copy 진화 완료: 총 {}개 분자 / {:.2} ms ({:.2} 만 분자/초)",
        total_evals,
        ms,
        (total_evals as f64 / (ms / 1000.0)) / 10_000.0
    );
    let _ = derive_row_key(session_key, 0);
}
