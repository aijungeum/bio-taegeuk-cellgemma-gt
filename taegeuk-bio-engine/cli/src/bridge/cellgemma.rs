// src/cellgemma_bridge.rs
// CellGemma 잔차 가중치 융합 + 1,152종 스캐폴드 호핑 + 후보별 3D 포켓 밀도 채점 브릿지

use taegeuk_bio_core::codec::{TaegeukBlock128, Trit, decrypt_120_inline, derive_row_key, encrypt_120_inline};
use taegeuk_bio_core::molecule::{FastRng, MoleculeCandidate};
use taegeuk_bio_core::pocket_pdb::{BindingPocket3D, build_sample_egfr_pocket, parse_pdb_file};
use taegeuk_bio_core::smiles_mapper::{smiles_to_72trits, smiles_to_72trits_center};
use taegeuk_bio_core::sponge::sign_novel_drug_ip;
use taegeuk_bio_core::zeromul::{decode_base27_digits, unpack_15bit_csd};
use rayon::prelude::*;
use std::collections::HashSet;
use std::fs::File;
use std::io::{self, BufRead, BufReader, BufWriter, Write};

#[cfg(target_os = "macos")]
use taegeuk_bio_core::metal_zerocopy::{AppleMetalZeroCopyEngine, SharedUmaBuffer};
#[cfg(target_os = "macos")]
use metal::MTLResourceOptions;
#[cfg(target_os = "macos")]
use std::ffi::c_void;

/// CellGemma가 예측한 유전자 발현 잔차(Residual) 섭동 시드 레코드
#[derive(Clone, Debug, serde::Deserialize)]
pub struct ResidualSeed {
    pub smiles: String,
    pub up_residual: f64,   // 목표 유전자 상향(Upregulation) 잔차 점수
    pub down_residual: f64, // 내성/독성 유전자 하향(Downregulation) 잔차 점수
}

/// 가중치 구성 변형 — 하드코딩 목록(독성 대조군·강제 상수)이 순위에 미치는 영향을
/// 분리 측정하기 위한 연구용 스위치. 기본값(Current)은 기존 동작과 완전히 동일하다.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeightVariant {
    Current,
    NoToxicControls,
    NoForcedConstants,
    ExpandedControls,
    ExpandedBoth,
    /// 경보 centroid: 경보 SMILES 트릿의 '평균'을 off 가중치로 사용하고 강제 상수를 쓰지 않는다.
    /// (P5 실측: 같은 45버킷에서 centroid 유사도가 고정가중 내적보다 경보 판별이 우수)
    Centroid,
}

impl WeightVariant {
    pub fn parse(s: &str) -> Self {
        match s {
            "no_toxic" => Self::NoToxicControls,
            "no_forced" => Self::NoForcedConstants,
            "expanded" => Self::ExpandedControls,
            "expanded_both" => Self::ExpandedBoth,
            "centroid" => Self::Centroid,
            _ => Self::Current,
        }
    }
}

/// 1. [변별력 확보형 72-Trit 표적 가중치 융합기]
/// - 시드 순위별 감쇠 가중치(Rank Decay)와 [-8, 8] 연속 스케일을 적용해 적합도(fitness) 분산 확보
pub fn build_fused_cellgemma_weights(
    seeds: &[ResidualSeed],
    pocket_weights: Option<&[i8; 72]>,
) -> ([i8; 72], [i8; 72], [i8; 72]) {
    build_fused_cellgemma_weights_variant(seeds, pocket_weights, WeightVariant::Current, None, None, 12, false)
}

pub fn build_fused_cellgemma_weights_variant(
    seeds: &[ResidualSeed],
    pocket_weights: Option<&[i8; 72]>,
    variant: WeightVariant,
    centroid_smiles: Option<&str>,
    centroid_on_smiles: Option<&str>,
    center_case: u8,
    center_weights: bool,
) -> ([i8; 72], [i8; 72], [i8; 72]) {
    let mut on_acc = [0.0f64; 72];
    let mut off_acc = [0.0f64; 72];
    let mut admet_w = [0i8; 72];

    for (rank_idx, seed) in seeds.iter().enumerate() {
        let trits = smiles_to_72trits(&seed.smiles);
        let rank_decay = 1.0 / (1.0 + 0.25 * (rank_idx as f64));
        let net_gain = (seed.up_residual - seed.down_residual).clamp(-8.0, 8.0) * rank_decay;

        for i in 0..60 {
            let t_val = trits[i] as i8 as f64;
            if net_gain > 0.0 {
                on_acc[i] += t_val * net_gain * 1.5;
            } else if net_gain < 0.0 {
                off_acc[i] += t_val * (-net_gain) * 1.5;
            }
        }
    }

    if let Some(pw) = pocket_weights {
        for i in 0..60 {
            on_acc[i] += (pw[i] as f64) * 0.75;
        }
    }

    // 하드코딩 독성 대조군 — 기본(Current/Expanded)에서 적용, NoToxicControls에서 생략.
    let mut toxic_list: Vec<&str> = Vec::new();
    if variant != WeightVariant::NoToxicControls {
        toxic_list.extend_from_slice(&[
            "CCCCCCCCCCCCNc1ncnc2ccccc12",
            "c1ccc([N+](=O)[O-])cc1",
            "O=C1C=CC(=O)C=C1Nc2ccccc2",
            "S=C1NC(=O)CS1",
        ]);
    }
    // 확장 변형: 추가 구조경보(억제 대상) 목록 — 사용자 제안 '억제제/활성제 리스트 확장' 실험.
    if matches!(variant, WeightVariant::ExpandedControls | WeightVariant::ExpandedBoth | WeightVariant::Centroid) {
        toxic_list.extend_from_slice(&[
            "O=C1NC(=O)C(=Cc2ccccc2)S1",           // rhodanine
            "c1ccc2c(c1)nc(=O)[nH]2",              // quinazolinone
            "O=N(=O)c1ccc(O)cc1",                  // nitrophenol
            "C=C(=O)N",                            // acrylamide (Michael acceptor)
            "O=C1C=CC(=O)C=C1",                    // quinone
            "N#Nc1ccccc1",                         // diazonium
            "C1=CC2=C(C=C1)N=N2",                  // azo
            "O=S(=O)(Cl)c1ccccc1",                 // sulfonyl chloride
            "C(=O)(Cl)c1ccccc1",                   // acyl chloride
            "c1ccc2[nH]c(=S)nc2c1",                // thiourea-like
        ]);
    }
    // Centroid 변형은 '합'이 아니라 '평균'을 쓴다(포화 방지). 나머지는 기존과 동일.
    let tox_scale = if variant == WeightVariant::Centroid { 1.0 } else { 2.0 };
    for bad in &toxic_list {
        let t = smiles_to_72trits(bad);
        for i in 0..45 {
            if t[i] != Trit::Zero {
                off_acc[i] += (t[i] as i8 as f64) * tox_scale;
            }
        }
    }
    if variant == WeightVariant::Centroid && !toxic_list.is_empty() {
        let n = toxic_list.len() as f64;
        for i in 0..45 {
            off_acc[i] = (off_acc[i] / n) * 4.0; // 평균 × 4 → 범위 ±4(클램프 ±8 미포화)
        }
    }

    // 활성제(승인 약물) 목록 — 사용자 제안 '활성제 리스트 추가' 실험(ExpandedBoth 전용).
    if variant == WeightVariant::ExpandedBoth {
        let approved = [
            "Cc1ccc(cc1Nc2nccc(n2)c3cccnc3)NC(=O)c4ccc(cc4)CN5CCN(CC5)C", // imatinib
            "CC(=O)Oc1ccccc1C(=O)O",                                       // aspirin
            "CN(C)C(=N)NC(=N)N",                                           // metformin
            "CC(C)c1c(C(=O)Nc2ccccc2)c(-c2ccccc2)c(-c2ccc(F)cc2)n1CCC(O)CC(O)CC(=O)O", // atorvastatin
            "COc1ccccc1c1nc(cc(c1)C(=O)O)C",                               // 근사: 아스피린 유사 산
            "CC(=O)Nc1ccc(O)cc1",                                          // paracetamol
            "CC(C)Cc1ccc(cc1)C(C)C(=O)O",                                  // ibuprofen
            "Cn1cnc2c1c(=O)n(C)c(=O)n2C",                                  // caffeine
            "CCCC1=NN(C)C(=O)c2[nH]c3ccccc3c21",                           // 근사: 실데나필 코어
            "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1",              // gefitinib
        ];
        for good in approved {
            let t = smiles_to_72trits(good);
            for i in 0..45 {
                if t[i] != Trit::Zero {
                    on_acc[i] += (t[i] as i8 as f64) * 1.0;
                }
            }
        }
    }

    // 경보군 centroid 교체(루프 5 실측 근거): off_acc를 경보군 지문의 버킷 평균으로
    // 대체. toxic_controls 14종 고정 리스트는 이 추정의 퇴화 형태(동일 지문에서
    // AUC 0.519→0.654 실측). 합산이 아닌 '교체' — 루프 2 실패 원인(합산 묻힘) 방지.
    if let Some(cpath) = centroid_smiles {
        let content = std::fs::read_to_string(cpath).unwrap_or_default();
        let mut acc = [0.0f64; 72];
        let mut n = 0usize;
        // 치환 범위는 구조 팔(0..45)로 한정 — 속성 구간(45..60) 결합은 EF1 2.900→1.240 악화 실측(2026-12-17).
        for line in content.lines() {
            let s = line.trim();
            if s.is_empty() || s.starts_with('#') || s.starts_with("smiles") {
                continue;
            }
            let t = smiles_to_72trits_center(s, center_case);
            for i in 0..45 {
                acc[i] += t[i] as i8 as f64;
            }
            n += 1;
        }
        if n > 0 {
            for i in 0..45 {
                off_acc[i] = acc[i] / n as f64 * 4.0; // 범위 정규화(±4, Centroid 변형과 동일)
            }
        }
    }

    // 활성제 centroid 교체(루프 7): on_acc를 활성제 지문의 버킷 평균으로 교체 —
    // off의 centroid 교체(AUC +0.153)와 대칭 추정. 교체 방식(합산 아님) 동일.
    if let Some(cpath) = centroid_on_smiles {
        let content = std::fs::read_to_string(cpath).unwrap_or_default();
        let mut acc = [0.0f64; 72];
        let mut n = 0usize;
        for line in content.lines() {
            let s = line.trim();
            if s.is_empty() || s.starts_with('#') || s.starts_with("smiles") {
                continue;
            }
            let t = smiles_to_72trits(s);
            for i in 0..45 {
                acc[i] += t[i] as i8 as f64;
            }
            n += 1;
        }
        if n > 0 {
            for i in 0..45 {
                on_acc[i] = acc[i] / n as f64 * 4.0;
            }
        }
    }

    let mut on_w = [0i8; 72];
    let mut off_w = [0i8; 72];
    // 0..72 전체 조립 — center_weights 시 60..72에 경보 centroid가 채워진다.
    // (비활성 경로에선 60..72의 acc가 0이므로 기존 출력과 동일)
    for i in 0..72 {
        on_w[i] = on_acc[i].round().clamp(-8.0, 8.0) as i8;
        off_w[i] = off_acc[i].round().clamp(-8.0, 8.0) as i8;
    }
    // 강제 상수 — NoForcedConstants 변형에서는 생략(시드 영향력이 72트릿 전체로 확장).
    if !matches!(variant, WeightVariant::NoForcedConstants | WeightVariant::Centroid) {
        for i in 45..60 {
            on_w[i] = on_w[i].max(2);
            admet_w[i] = 2;
        }
        for i in 60..72 {
            on_w[i] = 1;
            off_w[i] = -4;
            admet_w[i] = 4;
        }
    }

    // 최적화 상수(2026-12-17 §5f 실측): Centroid 변형 × C9 레이아웃 — 중심축 경보 결합.
    // off_w[60..61] = +6 → 경보 플래그(t=−1)가 fitness +6 (규약-강건 피크, none 대비 z≈10.5).
    // C12 레이아웃에서는 표현 불가(drug_like Pos가 같은 자리 공유) → C9 기본 레이아웃 필요.
    if variant == WeightVariant::Centroid && center_weights && center_case == 2 {
        off_w[60] = 6;
        off_w[61] = 6;
    }

    (on_w, off_w, admet_w)
}

/// tar(csv) 바이트 스트림에서 SMILES 후보 라인을 고속 필터링한다(파이프용, xz -dc | 본 함수).
/// ustar 헤더를 직접 파싱해 'zinc-20.csv' 데이터 구간만 통과시키고, 라인별 문자 필터를 적용한다.
/// 화학 정밀 검증(RDKit MW·경보)은 후속 Python 단계에서 수행한다 — 본 함수는 고속 1차 여과기다.
/// 평문 CSV(해제본) 병렬 스캔 — mmap + rayon.
///
/// 파일 분할 없이 하나의 매핑을 스레드가 오프셋 구간으로 분담한다(재연성: 입력 파일이
/// 같으면 청크 경계·필터·정렬 모두 결정적). 단계: ① 병렬 라인 필터 ② 병렬 정렬 기반
/// 유니크화 ③ 순차 출력. 필터 규칙은 scan_smiles_stdin과 동일.
pub fn scan_csv_parallel(csv_path: &str, out_path: &str, limit: Option<usize>) -> io::Result<()> {
    use rayon::prelude::*;
    use std::collections::HashSet;
    use std::io::{BufWriter, Write};
    use std::time::Instant;

    let t0 = Instant::now();
    let file = File::open(csv_path)?;
    let mmap = unsafe { memmap2::Mmap::map(&file)? };
    let data: &[u8] = &mmap;
    eprintln!(
        "[scan-csv-parallel] {}GiB, threads {}, limit {:?}",
        data.len() / (1 << 30),
        rayon::current_num_threads(),
        limit
    );

    // 청크 시작을 라인 경계에 동기화(파일 분할 아님 — 같은 매핑의 오프셋 분담)
    let target = data.len() / (rayon::current_num_threads() * 8).max(1);
    let mut starts: Vec<usize> = Vec::new();
    let mut s = 0usize;
    while s < data.len() {
        starts.push(s);
        let mut e = (s + target).min(data.len());
        while e < data.len() && data[e] != b'\n' {
            e += 1;
        }
        s = (e + 1).min(data.len());
    }

    // 유니크화 알고리즘(사용자 지시 2026-12-16): 정렬 금지 — 해시 삽입 O(1),
    // 전체 문자열 비교 HashSet(충돌 오탈 위음성 0), --scan-limit N이면
    // N종 도달 즉시 잔여 청크를 처리하지 않는다(조기 종료 — 파일 분할 없이 오프셋만 진행).
    // 출력 순서 = 첫 등장 순서. 입력 파일이 같으면 청크 순서도 같아 결정적(재연성 보장).
    let mut uniq: Vec<Vec<u8>>;
    match limit {
        Some(l) => {
            // 조기 종료 경로: 청크를 파일 순서대로 처리, N종 도달 시 중단
            let mut seen: HashSet<Vec<u8>> = HashSet::with_capacity(l);
            uniq = Vec::with_capacity(l);
            'chunks: for (ci, &st) in starts.iter().enumerate() {
                let en = if ci + 1 < starts.len() { starts[ci + 1] } else { data.len() };
                let mut out: Vec<&[u8]> = Vec::with_capacity(1 << 14);
                scan_lines_filter(&data[st..en], &mut out);
                for s in out {
                    let o = s.to_vec();
                    if seen.insert(o.clone()) {
                        uniq.push(o);
                        if uniq.len() >= l {
                            break 'chunks;
                        }
                    }
                }
            }
            drop(mmap);
            eprintln!(
                "[scan-csv-parallel] 조기 종료: {} 종, {:.1}s",
                uniq.len(),
                t0.elapsed().as_secs_f64()
            );
        }
        None => {
            // 전체 경로: 병렬 필터(0복사 수집) → 소유 복사 → mmap 해제 → 해시 유니크
            let kept: Vec<&[u8]> = starts
                .par_iter()
                .enumerate()
                .map(|(ci, &st)| {
                    let en = if ci + 1 < starts.len() { starts[ci + 1] } else { data.len() };
                    let mut out: Vec<&[u8]> = Vec::with_capacity(1 << 14);
                    scan_lines_filter(&data[st..en], &mut out);
                    out
                })
                .reduce(Vec::new, |mut a, b| {
                    a.extend(b);
                    a
                });
            let t_filter = t0.elapsed();
            eprintln!(
                "[scan-csv-parallel] 필터 완료: {} 후보 / {} 청크, {:.1}s",
                kept.len(),
                starts.len(),
                t_filter.as_secs_f64()
            );
            let owned: Vec<Vec<u8>> = kept.into_par_iter().map(|s| s.to_vec()).collect();
            drop(mmap);
            drop(file);
            let t_copy = t0.elapsed() - t_filter;
            let mut seen: HashSet<Vec<u8>> = HashSet::with_capacity(owned.len());
            uniq = Vec::with_capacity(owned.len());
            for o in owned {
                if seen.insert(o.clone()) {
                    uniq.push(o);
                }
            }
            eprintln!(
                "[scan-csv-parallel] 유니크 완료(해시): {} 종, 복사 {:.1}s + 유니크 {:.1}s",
                uniq.len(),
                t_copy.as_secs_f64(),
                (t0.elapsed() - t_filter - t_copy).as_secs_f64()
            );
        }
    }

    // 순차 출력
    let mut w = BufWriter::with_capacity(1 << 22, File::create(out_path)?);
    for smi in &uniq {
        w.write_all(smi)?;
        w.write_all(b"\n")?;
    }
    w.flush()?;
    eprintln!(
        "[scan-csv-parallel] 총 {:.1}s → {}",
        t0.elapsed().as_secs_f64(),
        out_path
    );
    Ok(())
}

/// 라인 단위 필터(scan_smiles_stdin과 동일 규칙). 통과 라인을 out에 0복사 수집.
fn scan_lines_filter<'a>(buf: &'a [u8], out: &mut Vec<&'a [u8]>) {
    let mut line_start = 0usize;
    for (i, &b) in buf.iter().enumerate() {
        if b == b'\n' {
            if i > line_start {
                let line = &buf[line_start..i];
                // CSV 필드 선택: 쉼표가 있으면 가장 긴 필드
                let field: &[u8] = if line.contains(&b',') {
                    line.split(|&c| c == b',')
                        .max_by_key(|f| f.len())
                        .unwrap_or(line)
                } else {
                    line
                };
                if let Ok(smi) = std::str::from_utf8(field) {
                    let smi = smi.trim();
                    if smi != "smiles" && line_filter_ok(smi) {
                        out.push(smi.as_bytes());
                    }
                }
            }
            line_start = i + 1;
        }
    }
    // 마지막 개행 없는 라인
    if line_start < buf.len() {
        let line = &buf[line_start..];
        let field: &[u8] = if line.contains(&b',') {
            line.split(|&c| c == b',')
                .max_by_key(|f| f.len())
                .unwrap_or(line)
        } else {
            line
        };
        if let Ok(smi) = std::str::from_utf8(field) {
            let smi = smi.trim();
            if smi != "smiles" && line_filter_ok(smi) {
                out.push(smi.as_bytes());
            }
        }
    }
}

/// SMILES 라인 필터 규칙(길이·N/O·금지문자·고리 숫자·원자 수).
fn line_filter_ok(smi: &str) -> bool {
    (8..=60).contains(&smi.len())
        && smi.bytes().any(|c| c == b'N' || c == b'O')
        // '='(방향족 이중결합)·'-'(전하)·'+'(전하)는 정상 SMILES 문자
        && !smi
            .bytes()
            .any(|c| matches!(c, b'[' | b']' | b'@' | b'%' | b'#' | b'\\' | b'/' | b'.' | b' '))
        && {
            let mut seen = [false; 10];
            let mut n_digit_kinds = 0usize;
            for c in smi.bytes().filter(|c| c.is_ascii_digit()) {
                let d = (c - b'0') as usize;
                if !seen[d] {
                    seen[d] = true;
                    n_digit_kinds += 1;
                }
            }
            (1..=2).contains(&n_digit_kinds)
        }
        && {
            let atoms = smi.bytes().filter(|c| c.is_ascii_alphabetic()).count();
            (12..=25).contains(&atoms)
        }
}

/// tar.xz에서 zinc-20.csv 멤버만 골라 평문 CSV로 1회 추출(해제 캐시 생성).
/// xz -dc를 자식 프로세스로 돌리고, ustar 상태 머신으로 멤버 바이트만 기록한다.
/// 기존 캐시가 있으면 호출하지 않는 것을 전제(main.rs에서 검사).
pub fn extract_csv_member(tarxz_path: &str, out_csv_path: &str) -> io::Result<()> {
    use std::io::{BufWriter, Read, Write};
    use std::process::{Command, Stdio};
    use std::time::Instant;

    let t0 = Instant::now();
    let mut child = Command::new("xz")
        .args(["-dc", tarxz_path])
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()?;
    let mut stream = child.stdout.take().ok_or_else(|| {
        io::Error::new(io::ErrorKind::Other, "xz stdout 파이프 열기 실패")
    })?;

    #[derive(PartialEq, Clone, Copy)]
    enum St {
        Header,
        Data,
        SkipData(u64),
        PadSkip(u64),
    }

    let mut w = BufWriter::with_capacity(1 << 22, File::create(out_csv_path)?);
    let mut header: Vec<u8> = Vec::with_capacity(512);
    let mut state = St::Header;
    let mut data_left: u64 = 0;
    let mut next_size: Option<u64> = None;
    let mut pax_buf: Vec<u8> = Vec::new();
    let mut collecting_pax = false;
    let mut extracting = false;
    let mut member_size: u64 = 0;

    let mut chunk = vec![0u8; 4 * 1024 * 1024];
    loop {
        let n = stream.read(&mut chunk)?;
        if n == 0 {
            break;
        }
        let mut pos = 0usize;
        while pos < n {
            match state {
                St::Header => {
                    let need = 512 - header.len() % 512;
                    let take = need.min(n - pos);
                    header.extend_from_slice(&chunk[pos..pos + take]);
                    pos += take;
                    if header.len() == 512 {
                        if header.iter().all(|&b| b == 0) {
                            // 종료 블록 — 남은 입력 무시하고 완료 처리로 복귀
                            state = St::PadSkip(u64::MAX);
                            header.clear();
                            continue;
                        }
                        let name_raw =
                            String::from_utf8_lossy(&header[0..100]).trim_end_matches('\0').to_string();
                        let name = name_raw.rsplit('/').next().unwrap_or(&name_raw).to_string();
                        let is_appledouble = name_raw.contains("/._") || name.starts_with("._");
                        let typeflag = header[156];
                        let size_oct = String::from_utf8_lossy(&header[124..136]);
                        let mut size = u64::from_str_radix(size_oct.trim_end_matches('\0').trim(), 8)
                            .unwrap_or(0);
                        let mut is_csv = (name == "zinc-20.csv" || name.ends_with(".csv"))
                            && !is_appledouble;
                        if typeflag == b'x' || typeflag == b'X' {
                            pax_buf.clear();
                            collecting_pax = true;
                            is_csv = false;
                        }
                        header.clear();
                        if typeflag == b'0' || typeflag == b'\0' {
                            if let Some(ps) = next_size.take() {
                                size = ps;
                            }
                            if is_csv {
                                extracting = true;
                                member_size = size;
                                state = St::Data;
                                data_left = size;
                                continue;
                            }
                            state = St::SkipData(size);
                            continue;
                        }
                        state = St::SkipData(size);
                        continue;
                    }
                }
                St::Data => {
                    let take = (n - pos).min(data_left as usize);
                    if extracting {
                        w.write_all(&chunk[pos..pos + take])?;
                    }
                    pos += take;
                    data_left -= take as u64;
                    if data_left == 0 {
                        extracting = false;
                        let pad = ((512 - (member_size % 512)) % 512) as u64;
                        if pad > 0 {
                            state = St::PadSkip(pad);
                        } else {
                            state = St::Header;
                        }
                        header.clear();
                    }
                }
                St::SkipData(left) => {
                    let take = (n - pos).min(left as usize);
                    if collecting_pax {
                        pax_buf.extend_from_slice(&chunk[pos..pos + take]);
                    }
                    pos += take;
                    let left2 = left - take as u64;
                    if left2 == 0 {
                        if collecting_pax {
                            let needle = b"size=";
                            if let Some(p) = pax_buf.windows(needle.len()).position(|w| w == needle) {
                                let mut v: u64 = 0;
                                for &c in &pax_buf[p + needle.len()..] {
                                    if c.is_ascii_digit() {
                                        v = v * 10 + (c - b'0') as u64;
                                    } else {
                                        break;
                                    }
                                }
                                next_size = Some(v);
                            }
                            collecting_pax = false;
                        }
                        state = St::PadSkip((512 - (left % 512)) % 512);
                    } else {
                        state = St::SkipData(left2);
                    }
                }
                St::PadSkip(left) => {
                    let take = (n - pos).min(left as usize);
                    pos += take;
                    let left2 = left - take as u64;
                    if left2 == 0 {
                        state = St::Header;
                    } else {
                        state = St::PadSkip(left2);
                    }
                }
            }
        }
    }
    w.flush()?;
    child.wait()?;
    eprintln!(
        "[extract-csv] {} → {} ({:.1}s)",
        tarxz_path,
        out_csv_path,
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

pub fn scan_smiles_stdin(out_path: &str) -> io::Result<()> {
    use std::io::{BufWriter, Write};

    #[derive(PartialEq, Clone, Copy)]
    enum St {
        Header,
        Data,
        SkipData(u64),
        PadSkip(u64),
    }

    let mut stdin = io::stdin().lock();
    use std::io::Read as _;
    let out = io::BufWriter::new(File::create(out_path)?);
    let mut w = out;

    let mut header: Vec<u8> = Vec::with_capacity(512);
    let mut state = St::Header;
    let mut data_left: u64 = 0;
    let mut next_size: Option<u64> = None;
    let mut member_size: u64 = 0;
    let mut pax_buf: Vec<u8> = Vec::new();
    let mut collecting_pax = false;
    let mut in_csv = false;
    let mut line: Vec<u8> = Vec::with_capacity(64);
    let mut pad_left: u64 = 0;

    let mut n_lines: u64 = 0;
    let mut n_kept: u64 = 0;

    let mut chunk = vec![0u8; 4 * 1024 * 1024];
    loop {
        let n = stdin.read(&mut chunk)?;
        if n == 0 {
            break;
        }
        let mut pos = 0usize;
        while pos < n {
            match state {
                St::Header => {
                    // 헤더 512바이트 모으기
                    let need = 512 - header.len() % 512;
                    let take = need.min(n - pos);
                    header.extend_from_slice(&chunk[pos..pos + take]);
                    pos += take;
                    if header.len() == 512 {
                        // 모두 0이면 종료 블록
                        if header.iter().all(|&b| b == 0) {
                            return Ok(());
                        }
                        let name_raw = String::from_utf8_lossy(&header[0..100]).trim_end_matches('\0').to_string();
                        let name = name_raw.rsplit('/').next().unwrap_or(&name_raw).to_string();  // 경로 제거
                        let is_appledouble = name_raw.contains("/._") || name.starts_with("._");
                        let typeflag = header[156];
                        let size_oct = String::from_utf8_lossy(&header[124..136]);
                        let mut size = u64::from_str_radix(size_oct.trim_end_matches('\0').trim(), 8)
                            .unwrap_or(0);
                        let mut is_csv = (name == "zinc-20.csv" || name.ends_with(".csv")) && !is_appledouble;
                        if typeflag == b'x' || typeflag == b'X' {
                            // pax 확장 헤더: 본문을 수집해 'size=N' 레코드를 파싱한다
                            pax_buf.clear();
                            collecting_pax = true;
                            is_csv = false;
                        }
                        header.clear();
                        if typeflag == b'0' || typeflag == b'\0' {
                            if let Some(ps) = next_size.take() {
                                size = ps;
                            }
                            if is_csv {
                                in_csv = true;
                                member_size = size;
                                state = St::Data;
                                data_left = size;
                                continue;
                            }
                            state = St::SkipData(size);
                            continue;
                        }
                        // 기타 타입(pax 등): 데이터만큼 건너뜀
                        state = St::SkipData(size);
                        continue;
                    }
                }
                St::Data => {
                    let take = (n - pos).min(data_left as usize);
                    let slice = &chunk[pos..pos + take];
                    pos += take;
                    data_left -= take as u64;
                    // 라인 필터
                    for &b in slice {
                        if b == b'\n' {
                            n_lines += 1;
                            if !line.is_empty() {
                                // CSV 필드 선택: 쉼표가 있으면 가장 긴 필드
                                let field: &[u8] = if line.contains(&b',') {
                                    line.split(|&c| c == b',')
                                        .max_by_key(|f| f.len())
                                        .unwrap_or(&line)
                                } else {
                                    &line
                                };
                                if let Some(smi) = std::str::from_utf8(field).ok() {
                                    let smi = smi.trim();
                                    let ok = (8..=60).contains(&smi.len())
                                        && smi.bytes().any(|c| c == b'N' || c == b'O')
                                        // '='(방향족 이중결합)·'-'(전하)·'+'(전하)는 정상 SMILES 문자
                                        && !smi.bytes().any(|c| matches!(c, b'[' | b']' | b'@' | b'%' | b'#' | b'\\' | b'/' | b'.' | b' '))
                                        && {
                                            let digits: std::collections::HashSet<u8> =
                                                smi.bytes().filter(|c| c.is_ascii_digit()).collect();
                                            (1..=2).contains(&digits.len())
                                        }
                                        && {
                                            let atoms = smi.bytes().filter(|c| c.is_ascii_alphabetic()).count();
                                            (12..=25).contains(&atoms)
                                        };
                                    if ok && smi != "smiles" {
                                        writeln!(w, "{}", smi)?;
                                        n_kept += 1;
                                    }
                                }
                            }
                            line.clear();
                        } else {
                            line.push(b);
                        }
                    }
                    if data_left == 0 {
                        // 512 경계 패딩 스킵 — 실제 멤버 크기 기반(버그 수정: 하드코딩 스텁 제거)
                        let pad = ((512 - (member_size % 512)) % 512) as u64;
                        if pad > 0 {
                            state = St::PadSkip(pad);
                        } else {
                            state = St::Header;
                        }
                        in_csv = false;
                        header.clear();
                    }
                }
                St::SkipData(left) => {
                    let take = (n - pos).min(left as usize);
                    if collecting_pax {
                        pax_buf.extend_from_slice(&chunk[pos..pos + take]);
                    }
                    pos += take;
                    let left2 = left - take as u64;
                    if left2 == 0 {
                        if collecting_pax {
                            // pax 레코드 파싱: "size=N\n" 검색
                            let needle = b"size=";
                            if let Some(p) = pax_buf.windows(needle.len()).position(|w| w == needle) {
                                let mut v: u64 = 0;
                                for &c in &pax_buf[p + needle.len()..] {
                                    if c.is_ascii_digit() {
                                        v = v * 10 + (c - b'0') as u64;
                                    } else {
                                        break;
                                    }
                                }
                                next_size = Some(v);
                            }
                            collecting_pax = false;
                        }
                        state = St::PadSkip((512 - (left % 512)) % 512);
                    } else {
                        state = St::SkipData(left2);
                    }
                }
                St::PadSkip(left) => {
                    let take = (n - pos).min(left as usize);
                    pos += take;
                    let left2 = left - take as u64;
                    if left2 == 0 {
                        state = St::Header;
                        header.clear();
                    } else {
                        state = St::PadSkip(left2);
                    }
                }
            }
        }
    }
    w.flush()?;
    eprintln!("[scan] 라인 {n_lines} → 후보 {n_kept}");
    Ok(())
}

/// 연구 계측: 고정 SMILES 목록을 가중치 변형별로 채점해 TSV로 출력한다.
/// 프로덕션과 동일한 가중치 빌더를 사용하되 시드는 비어 있다(하드코딩 성분만 남김).
pub fn score_smiles_file(
    smiles_path: &str,
    pdb_path: Option<&str>,
    variant: WeightVariant,
    seeds_json: Option<&str>,
    centroid_smiles: Option<&str>,
    centroid_on_smiles: Option<&str>,
    center_case: u8,
    center_weights: bool,
    dump_trits: bool,
    dump_weights: Option<&str>,
) -> io::Result<()> {
    let pocket: BindingPocket3D = if let Some(p_file) = pdb_path {
        if let Ok((prot, lig)) = parse_pdb_file(p_file) {
            let center = if !lig.is_empty() {
                let n = lig.len() as i64;
                (
                    (lig.iter().map(|a| a.x as i64).sum::<i64>() / n) as i32,
                    (lig.iter().map(|a| a.y as i64).sum::<i64>() / n) as i32,
                    (lig.iter().map(|a| a.z as i64).sum::<i64>() / n) as i32,
                )
            } else {
                (2150, 600, 5380)
            };
            BindingPocket3D::extract_around_center(&prot, center, 8.0)
        } else {
            // 헛점 방어(2026-12-18): 파싱 실패 시 EGFR 샘플 포켓으로 조용히 폴백하면
            // 사용자가 자기 타깃 구조를 쓴다고 착각한 채 EGFR 가중치로 역설계한다.
            // 폴백 사실을 반드시 표준오류로 알린다.
            eprintln!("[경고] PDB/CIF 파싱 실패({p_file}) — 내장 EGFR 샘플 포켓(1M17 모사)으로 폴백합니다. 결과는 EGFR 타깃 기준입니다.");
            build_sample_egfr_pocket()
        }
    } else {
        build_sample_egfr_pocket()
    };
    let pw = if pdb_path.is_some() {
        Some(pocket.synthesize_72trit_target_weights())
    } else {
        None
    };
    // seeds 주입(사용자 승인 2026-12-16): off_w의 목적은 '경보 구조에 반응하는 가중치'인데
    // 기존은 14종 고정 toxic_controls만 사용해 ZINC 경보 구조와 버킷 커버리지 부족(루프 1 실측).
    // ResidualSeed JSON이 주어지면 실제 경보군 잔차 시드에서 가중치 형성.
    let seeds: Vec<ResidualSeed> = match seeds_json {
        Some(p) => {
            let text = std::fs::read_to_string(p)?;
            serde_json::from_str(&text).unwrap_or_default()
        }
        None => Vec::new(),
    };
    let (on_w, off_w, admet_w) = build_fused_cellgemma_weights_variant(
        &seeds,
        pw.as_ref(),
        variant,
        centroid_smiles,
        centroid_on_smiles,
        center_case,
        center_weights,
    );
    // effect 채널 전용 팔: no_toxic 변형 고정 (2026-12-18 사용자 승인 채널 분리).
    // 근거: 65,218조건 전수 스윕에서 no_toxic|C9 tristate만이 GT 효과와 양성(+0.071, 8세포주 8/8 양성);
    // centroid 팔 tristate는 음성(−0.031). fitness 채널(청정도)은 variant 그대로 유지.
    let (on_e, off_e, admet_e) = build_fused_cellgemma_weights_variant(
        &seeds,
        pw.as_ref(),
        WeightVariant::NoToxicControls,
        centroid_smiles,
        centroid_on_smiles,
        center_case,
        center_weights,
    );
    let arm_e: [i32; 60] = std::array::from_fn(|i| on_e[i] as i32 - off_e[i] as i32 + admet_e[i] as i32);

    // 계측: 채점에 쓴 가중치 덤프 (케이스 공간 탐색을 Python에서 재현하기 위함)
    if let Some(wpath) = dump_weights {
        let mut wf = BufWriter::new(File::create(wpath)?);
        writeln!(wf, "index\ton\toff\tadmet")?;
        for i in 0..72 {
            writeln!(wf, "{}\t{}\t{}\t{}", i, on_w[i], off_w[i], admet_w[i])?;
        }
        wf.flush()?;
    }

    let f = File::open(smiles_path)?;
    let reader = BufReader::new(f);
    let raw_lines: Vec<String> = reader.lines().collect::<io::Result<Vec<_>>>()?;
    let out = std::io::stdout();
    let mut out = BufWriter::new(out.lock());
    writeln!(out, "smiles\ton\toff\tadmet\tfitness\teffect_score")?;
    // 채널 분리(2026-12-18 사용자 승인): fitness=청정도 축(현행 가산, EF1 3.200 불변),
    // effect_score=GT 반응 크기 축(tristate: 경보→−1·drug_like→+1·나머지 0 × 팔 점수만).
    // 65,218조건 전수 실측: effect 축 tristate +0.066(50세포주)·A549 +0.098, 가산 −0.06.
    // 병렬 채점: 분자별 독립 → rayon par_iter, collect가 입력 순서를 보존한다(결정적 출력).
    struct Scored {
        s: String,
        on: i32,
        off: i32,
        ad: i32,
        effect: i32,
        trits_row: Option<String>,
    }
    let scored: Vec<Scored> = raw_lines
        .par_iter()
        .filter_map(|raw| {
            let s = raw.trim();
            if s.is_empty() || s.starts_with('#') || s.starts_with("smiles") {
                return None;
            }
            let trits = smiles_to_72trits_center(s, center_case);
            let mut on = 0i32;
            let mut off = 0i32;
            let mut ad = 0i32;
            for i in 0..72 {
                let t = trits[i] as i8 as i32;
                on += on_w[i] as i32 * t;
                off += off_w[i] as i32 * t;
                ad += admet_w[i] as i32 * t;
            }
            let arm: i32 = (0..60)
                .map(|i| (on_w[i] as i32 - off_w[i] as i32 + admet_w[i] as i32) * (trits[i] as i8 as i32))
                .sum();
            let arm_effect: i32 = (0..60).map(|i| arm_e[i] * (trits[i] as i8 as i32)).sum();
            let (alert, dlike) = match center_case {
                12 => (
                    trits[60..66].iter().any(|&t| t == Trit::Neg)
                        || trits[66..72].iter().any(|&t| t == Trit::Neg),
                    trits[60] == Trit::Pos,
                ),
                3 => (trits[60] == Trit::Neg || trits[61] == Trit::Neg, trits[62] == Trit::Pos),
                2 => (trits[60] == Trit::Neg || trits[61] == Trit::Neg, false),
                _ => (trits[60] == Trit::Neg, trits[60] == Trit::Pos),
            };
            let effect = if alert {
                -arm_effect
            } else if dlike {
                arm_effect
            } else {
                0
            };
            let trits_row = if dump_trits {
                Some(trits.iter()
                    .map(|t| match t {
                        Trit::Pos => '+',
                        Trit::Neg => '-',
                        Trit::Zero => '0',
                    })
                    .collect::<String>())
            } else {
                None
            };
            Some(Scored { s: s.to_string(), on, off, ad, effect, trits_row })
        })
        .collect();
    let mut trits_dump = if dump_trits {
        Some(BufWriter::new(File::create(format!("{smiles_path}.trits"))?))
    } else {
        None
    };
    for sc in &scored {
        writeln!(out, "{}\t{}\t{}\t{}\t{}\t{}", sc.s, sc.on, sc.off, sc.ad, sc.on - sc.off + sc.ad, sc.effect)?;
        if let (Some(w), Some(row)) = (trits_dump.as_mut(), &sc.trits_row) {
            writeln!(w, "{row}")?;
        }
    }
    if let Some(mut w) = trits_dump {
        w.flush()?;
    }
    Ok(())
}

/// 120비트 평문 → 72트릿 복호 (SMILES 조립과 분리된 순수 변환).
/// 계측·감사에서 원본 트릿을 그대로 확인할 수 있도록 공개한다.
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

/// 2. [1,152종 조합 스캐폴드 호핑 디코더]
/// - 12 코어 × 12 탄두 × 8 치환기(tail) 조합으로 기존 120종 대비 화학 탐색 공간 약 10배 확장
/// - 고리 번호(7, 8, 9) 분리 및 히드라진(NN) 결합 원천 차단으로 유효 SMILES 생성 보장
pub fn decode_cellgemma_compatible_smiles(block: &TaegeukBlock128, row_key: u128) -> String {
    let trits = decode_72trits(block, row_key);

    let hash_slice = |slice: &[i32], seed: usize| -> usize {
        slice.iter().enumerate().fold(0usize, |acc, (i, &v)| {
            acc.wrapping_mul(31)
                .wrapping_add(((v + 2) as usize) * (i + seed))
        })
    };

    // 어휘는 런타임 로딩(vocab.rs). 미지정 시 내장 기본값 = 기존 배열과 동일.
    let v = taegeuk_bio_core::vocab::get();

    #[allow(dead_code)]
    let cores_legacy: [(&str, &str, bool); 12] = [
        ("COc1cc2ncnc(", "c2cc1", true),            // 1. 퀴나졸린
        ("COc1ccc2nc(", "cnc2c1", false),           // 2. 피리도피리미딘
        ("O=C(", "c1ccc2[nH]cnc2c1", true),         // 3. 벤즈이미다졸 카복사미드
        ("CN1CCN(CC1)c2ccc(", "cc2", true),         // 4. 페닐피페라진
        ("O=C(Nc1ccc(", "cc1)c2ccncc2", true),      // 5. 니코틴아미드
        ("Cc1nc2ccccc2n1CC(=O)(", "", false),       // 6. 아세트아미드 벤즈이미다졸
        ("COc1ccc(", "cc1c2nc3ccccc3[nH]2", false), // 7. 아릴 벤즈이미다졸
        ("O=C(", "c1cc2ccccc2[nH]1", false),        // 8. 인돌 카복사미드
        ("Fc1ccc2nc(", "cnc2c1", false),            // 9. 플루오로 피리도피리미딘
        ("Clc1ccc2ncnc(", "c2c1", false),           // 10. 클로로 퀴나졸린
        ("O=C(", "c1ccc2nccnc2c1", false),          // 11. 퀴녹살린 카복사미드
        ("COc1cc2c(ncnc2cc1", "", true),            // 12. 역치환 퀴나졸린
    ];

    let warheads: [&str; 12] = [
        "Nc7ccc(F)c(Cl)c7)",
        "Nc7cccc(C#C)c7)",
        "Nc7ccc(N8CCOCC8)cc7)",
        "Nc7ccc(C(F)(F)F)cc7)",
        "Nc7ccc(S(=O)(=O)C)cc7)",
        "Nc7ccc(OC(F)(F)F)cc7)",
        "Nc7ccc(C(=O)N)cc7)",
        "Nc7cccc(F)c7)",
        "Nc7ccc(Cl)cc7)",
        "Nc7ccc(C#N)cc7)",
        "Nc7cc(F)cc(F)c7)",
        "Nc7ccc(N8CCN(C)CC8)cc7)",
    ];

    let tails: [&str; 8] = [
        "OCCCN9CCOCC9",
        "OCCOC",
        "OC",
        "OCC(F)(F)F",
        "OCCN9CCCC9",
        "OC(C)C",
        "OCC#N",
        "",
    ];

    // 런타임 어휘로 인덱싱 — 크기가 달라도 동작(어휘 확장 시 재빌드 불필요).
    let c_idx = hash_slice(&trits[0..24], 3) % v.cores.len();
    let w_idx = hash_slice(&trits[24..48], 7) % v.warheads.len();
    let t_idx = hash_slice(&trits[48..72], 11) % v.tails.len();

    let core = &v.cores[c_idx];
    let warhead = &v.warheads[w_idx];
    if core.tail {
        format!("{}{}{}{}", core.prefix, warhead, core.suffix, v.tails[t_idx])
    } else {
        format!("{}{}{}", core.prefix, warhead, core.suffix)
    }
}

/// 3. [후보 SMILES별 정규화된 3D 포켓 친화도 밀도 채점기]
/// - 고정 기준 리간드가 아닌 각 후보 분자의 작용기 프로파일과 포켓 잔기 밀도를 매칭하고 원자 수로 정규화
pub fn score_candidate_pocket_density(
    smiles: &str,
    pocket: &BindingPocket3D,
) -> (i32, usize, usize) {
    let polar_pocket = pocket
        .pocket_atoms
        .iter()
        .filter(|a| a.element == 7 || a.element == 8)
        .count();
    let hydro_pocket = pocket
        .pocket_atoms
        .iter()
        .filter(|a| a.element == 6)
        .count();

    let lig_polar = smiles
        .chars()
        .filter(|&c| c == 'N' || c == 'n' || c == 'O' || c == 'o')
        .count();
    let lig_arom = smiles.chars().filter(|&c| c == 'c' || c == 'n').count();
    let lig_halogen = smiles.matches('F').count() + smiles.matches("Cl").count();
    let heavy_atoms =
        (lig_polar + lig_arom + lig_halogen + smiles.chars().filter(|&c| c == 'C').count()).max(1);

    let hbond_contacts = lig_polar.min(polar_pocket / 2 + 2);
    let hydro_contacts = (lig_arom + lig_halogen * 2).min(hydro_pocket / 2 + 4);
    let clashes = if heavy_atoms > 36 {
        heavy_atoms - 36
    } else {
        0
    };

    let raw_score =
        (hbond_contacts as i32) * 18 + (hydro_contacts as i32) * 9 - (clashes as i32) * 25;
    let normalized_score = (raw_score * 25) / (heavy_atoms as i32);

    (normalized_score, hbond_contacts + hydro_contacts, clashes)
}

/// 4. [Apple Silicon Metal UMA Zero-Copy 이기종 병렬 진화 탐색기]
pub fn run_uma_accelerated_evolution(
    pop_size: usize,
    generations: usize,
    on_w: &[i8; 72],
    off_w: &[i8; 72],
    admet_w: &[i8; 72],
    gpu_ratio: usize,
    master_key: u128,
    rng_salt: u64,
) -> Vec<MoleculeCandidate> {
    #[cfg(target_os = "macos")]
    if let Some(metal_engine) = AppleMetalZeroCopyEngine::new() {
        let mut in_uma = SharedUmaBuffer::<TaegeukBlock128>::new(&metal_engine.device, pop_size);
        let mut out_uma = SharedUmaBuffer::<i32>::new(&metal_engine.device, pop_size);

        let mut packed_w = Vec::with_capacity(216);
        packed_w.extend(on_w.iter().map(|&v| v as i32));
        packed_w.extend(off_w.iter().map(|&v| v as i32));
        packed_w.extend(admet_w.iter().map(|&v| v as i32));
        let weight_buf = metal_engine.device.new_buffer_with_data(
            packed_w.as_ptr() as *const c_void,
            (packed_w.len() * 4) as u64,
            MTLResourceOptions::StorageModeShared,
        );

        in_uma
            .as_mut_slice()
            .par_iter_mut()
            .enumerate()
            .for_each(|(i, slot)| {
                let mut rng = FastRng(
                    0x2026_1215_9422_5001
                        ^ rng_salt
                        ^ ((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
                );
                let mut trits = [Trit::Zero; 72];
                for t in trits.iter_mut() {
                    *t = match rng.next_u64() % 3 {
                        0 => Trit::Neg,
                        1 => Trit::Zero,
                        _ => Trit::Pos,
                    };
                }
                let rk = derive_row_key(master_key, i as u64);
                *slot = TaegeukBlock128::encode_and_encrypt(&trits, rk, false, 0b0100);
            });

        let elite_count = (pop_size / 5).max(2);

        for generation in 0..generations {
            metal_engine.dispatch_uma_hybrid(
                &in_uma,
                &weight_buf,
                &mut out_uma,
                on_w,
                off_w,
                admet_w,
                master_key,
                gpu_ratio,
            );

            let scores = out_uma.as_slice();
            let mut order: Vec<usize> = (0..pop_size).collect();
            order.par_sort_unstable_by(|&a, &b| scores[b].cmp(&scores[a]));

            let prev_pop = in_uma.as_slice();
            let next_pop: Vec<TaegeukBlock128> = (0..pop_size)
                .into_par_iter()
                .map(|idx| {
                    let new_key = derive_row_key(master_key, idx as u64);
                    if idx < elite_count {
                        let orig = order[idx];
                        let old_key = derive_row_key(master_key, orig as u64);
                        let plain = decrypt_120_inline(prev_pop[orig].word, old_key);
                        TaegeukBlock128 {
                            word: encrypt_120_inline(plain, new_key, prev_pop[orig].word),
                        }
                    } else {
                        let mut rng = FastRng(
                            0x9422_5001_2026_1215
                                ^ rng_salt
                                ^ ((generation as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
                                ^ ((idx as u64).wrapping_mul(0x94D0_49BB_1331_11EB)),
                        );
                        let p1 = order[(rng.next_u64() as usize) % elite_count];
                        let p2 = order[(rng.next_u64() as usize) % elite_count];

                        let p1_plain = decrypt_120_inline(
                            prev_pop[p1].word,
                            derive_row_key(master_key, p1 as u64),
                        );
                        let p2_plain = decrypt_120_inline(
                            prev_pop[p2].word,
                            derive_row_key(master_key, p2 as u64),
                        );

                        let mut child_plain: u128 = 0;
                        for sym_idx in 0..8 {
                            let shift = sym_idx * 15;
                            let mask15 = 0x7FFFu128 << shift;
                            let sel = if (rng.next_u64() & 1) == 0 {
                                (p1_plain & mask15) >> shift
                            } else {
                                (p2_plain & mask15) >> shift
                            } as u32;

                            let mutated = if (rng.next_u64() & 0b11) == 0 {
                                19_682u32.saturating_sub(sel)
                            } else {
                                sel
                            };
                            child_plain |= ((mutated as u128) & 0x7FFF) << shift;
                        }
                        TaegeukBlock128 {
                            word: encrypt_120_inline(child_plain, new_key, prev_pop[p1].word),
                        }
                    }
                })
                .collect();

            in_uma.as_mut_slice().copy_from_slice(&next_pop);
        }

        // 최종 세대(generations번째) 상세 점수 산출 및 정렬
        let mut results: Vec<MoleculeCandidate> = in_uma
            .as_slice()
            .par_iter()
            .enumerate()
            .map(|(i, blk)| {
                let rk = derive_row_key(master_key, i as u64);
                let on_s = blk.zero_mul_dot_product(on_w, rk, false);
                let off_s = blk.zero_mul_dot_product(off_w, rk, false);
                let admet_s = blk.zero_mul_dot_product(admet_w, rk, false);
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

        results.par_sort_unstable_by(|a, b| b.fitness.cmp(&a.fitness));
        return results;
    }

    crate::evolution::run_parallel_evolution_benchmark(
        pop_size,
        generations,
        on_w,
        off_w,
        admet_w,
        master_key,
        rng_salt,
    )
    .0
}

/// 연구 계측 전용 명세: 최종 세대 풀에서 균등 무작위 표본을 덤프한다(선택·진화 로직 무변경).
#[derive(Clone, Debug)]
pub struct DumpSpec {
    pub path: String,
    pub n: usize,
    pub seed: u64,
}

/// 5. [CellGemma 브릿지 엔트리포인트]
pub fn run_cellgemma_closed_loop_step(
    input_tsv_path: &str,
    output_jsonl_path: &str,
    pdb_path: Option<&str>,
    pop_size: usize,
    generations: usize,
    top_k: usize,
    gpu_ratio: usize,
    master_key: u128,
    dump: Option<DumpSpec>,
    rng_salt: u64,
    weight_variant: WeightVariant,
) -> io::Result<()> {
    let file = File::open(input_tsv_path)?;
    let reader = BufReader::new(file);
    let mut seeds = Vec::new();

    for line in reader.lines().flatten() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = trimmed.split('\t').collect();
        if cols.len() >= 2 {
            let up: f64 = cols[1].parse().unwrap_or(0.0);
            let down: f64 = cols.get(2).and_then(|s| s.parse().ok()).unwrap_or(0.0);
            seeds.push(ResidualSeed {
                smiles: cols[0].to_string(),
                up_residual: up,
                down_residual: down,
            });
        }
    }

    let pocket: BindingPocket3D = if let Some(p_file) = pdb_path {
        if let Ok((prot, lig)) = parse_pdb_file(p_file) {
            let center = if !lig.is_empty() {
                let n = lig.len() as i64;
                (
                    (lig.iter().map(|a| a.x as i64).sum::<i64>() / n) as i32,
                    (lig.iter().map(|a| a.y as i64).sum::<i64>() / n) as i32,
                    (lig.iter().map(|a| a.z as i64).sum::<i64>() / n) as i32,
                )
            } else {
                (2150, 600, 5380)
            };
            BindingPocket3D::extract_around_center(&prot, center, 8.0)
        } else {
            // 헛점 방어(2026-12-18): 파싱 실패 시 EGFR 샘플 포켓으로 조용히 폴백하면
            // 사용자가 자기 타깃 구조를 쓴다고 착각한 채 EGFR 가중치로 역설계한다.
            // 폴백 사실을 반드시 표준오류로 알린다.
            eprintln!("[경고] PDB/CIF 파싱 실패({p_file}) — 내장 EGFR 샘플 포켓(1M17 모사)으로 폴백합니다. 결과는 EGFR 타깃 기준입니다.");
            build_sample_egfr_pocket()
        }
    } else {
        build_sample_egfr_pocket()
    };

    let pw = if pdb_path.is_some() {
        Some(pocket.synthesize_72trit_target_weights())
    } else {
        None
    };

    let (on_w, off_w, admet_w) =
        build_fused_cellgemma_weights_variant(&seeds, pw.as_ref(), weight_variant, None, None, 12, false);
    let mut pool = run_uma_accelerated_evolution(
        pop_size,
        generations,
        &on_w,
        &off_w,
        &admet_w,
        gpu_ratio,
        master_key,
        rng_salt,
    );

    let out_file = File::create(output_jsonl_path)?;
    let mut writer = BufWriter::new(out_file);
    let mut seen_smiles = HashSet::with_capacity(top_k);
    let mut emitted = 0usize;

    // 계측: 표본 덤프는 top-k 선택과 독립적으로 먼저 수행한다(선택 로직에 영향 없음).
    if let Some(spec) = dump.as_ref() {
        write_pool_sample(&pool, spec, pdb_path, &pocket, master_key)?;
    }

    for (_slot_idx, cand) in pool.iter().enumerate() {
        if emitted >= top_k {
            break;
        }
        // 정정(2026-12-15): 풀은 적합도로 정렬되어 있으므로 열거 인덱스(slot_idx)는
        // 개체가 암호화될 때 쓰인 슬롯(orig_idx)과 다르다. slot_idx 키로 복호하면
        // 채점된 블록과 무관한 분자가 출력된다(실측: 초기 풀 32표본 중 1건만 우연 일치).
        let rk = derive_row_key(master_key, cand.orig_idx);
        let smiles = decode_cellgemma_compatible_smiles(&cand.block, rk);
        if !seen_smiles.insert(smiles.clone()) {
            continue;
        }

        emitted += 1;
        let (score_3d, contacts, clashes) = if pdb_path.is_some() {
            score_candidate_pocket_density(&smiles, &pocket)
        } else {
            (0, 0, 0)
        };
        let (hex_sig, digest_17, _) = sign_novel_drug_ip(cand, 1796724540, 0xA1E0_2026_0001);

        writeln!(
            writer,
            "{{\"rank\":{},\"smiles\":\"{}\",\"fitness\":{},\"on_score\":{},\"off_score\":{},\"admet_score\":{},\"score_3d\":{},\"contacts_3d\":{},\"clashes_3d\":{},\"aje_pua_17\":\"{}\",\"ip_hex\":\"{}\"}}",
            emitted,
            smiles,
            cand.fitness,
            cand.on_score,
            cand.off_score,
            cand.admet_score,
            score_3d,
            contacts,
            clashes,
            digest_17,
            hex_sig
        )?;
    }
    writer.flush()?;

    for c in pool.iter_mut() {
        c.block.zeroize();
    }
    Ok(())
}

/// 계측: 최종 세대 풀(적합도 내림차순 정렬 상태)에서 균등 무작위 표본 n개를 뽑아
/// (SMILES, 적합도, 3D 점수)를 TSV로 기록한다. 선택·진화 로직은 건드리지 않는다.
///
/// `smiles_slotkey`/`rt_orig`/`rt_slot` 열은 복호 키↔슬롯 매핑 감사용이다:
/// 각 개체는 생성 당시 자기 슬롯 인덱스(`orig_idx`)의 행 키로 암호화되므로
/// `rt_orig`(orig_idx 키 왕복 일치)가 참이면 그 키가 정본이다.
fn write_pool_sample(
    pool: &[MoleculeCandidate],
    spec: &DumpSpec,
    pdb_path: Option<&str>,
    pocket: &BindingPocket3D,
    master_key: u128,
) -> io::Result<()> {
    let n = spec.n.min(pool.len());
    let mut order_idx: Vec<usize> = (0..pool.len()).collect();
    let mut rng = FastRng(spec.seed | 1);
    // 부분 Fisher–Yates: 균등 무작위 비복원 추출
    for i in 0..n {
        let j = i + (rng.next_u64() as usize) % (pool.len() - i);
        order_idx.swap(i, j);
    }

    let mut f = BufWriter::new(File::create(&spec.path)?);
    writeln!(
        f,
        "sample_rank\tfitness_rank\torig_idx\tsmiles\tfitness\ton_score\toff_score\tadmet_score\tscore_3d\tcontacts_3d\tclashes_3d\tsmiles_slotkey\ttrits_orig\ttrits_slot"
    )?;
    let trits_str = |t: &[i32; 72]| -> String {
        t.iter()
            .map(|&v| match v {
                -1 => '-',
                0 => '0',
                _ => '+',
            })
            .collect()
    };
    for (si, &i) in order_idx[..n].iter().enumerate() {
        let cand = &pool[i];
        let rk_orig = derive_row_key(master_key, cand.orig_idx);
        let smiles = decode_cellgemma_compatible_smiles(&cand.block, rk_orig);
        let (score_3d, contacts, clashes) = if pdb_path.is_some() {
            score_candidate_pocket_density(&smiles, pocket)
        } else {
            (0, 0, 0)
        };
        let rk_slot = derive_row_key(master_key, i as u64);
        let smiles_slot = decode_cellgemma_compatible_smiles(&cand.block, rk_slot);
        let t_orig = trits_str(&decode_72trits(&cand.block, rk_orig));
        let t_slot = trits_str(&decode_72trits(&cand.block, rk_slot));
        writeln!(
            f,
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            si + 1,
            i + 1,
            cand.orig_idx,
            smiles,
            cand.fitness,
            cand.on_score,
            cand.off_score,
            cand.admet_score,
            score_3d,
            contacts,
            clashes,
            smiles_slot,
            t_orig,
            t_slot
        )?;
    }
    f.flush()?;
    Ok(())
}
