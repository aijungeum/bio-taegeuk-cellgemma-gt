// src/report_export.rs
// 신약 후보물질 표준 연구 리포트(.csv 및 .sdf) 출력 및 IP 선행성 감사 추적(Audit Trail) 생성기

use taegeuk_bio_core::aje_pua::verify_and_decode_17_char_digest;
use taegeuk_bio_core::codec::derive_row_key;
use taegeuk_bio_core::molecule::MoleculeCandidate;
use taegeuk_bio_core::pocket_pdb::{Atom3D, BindingPocket3D};
use taegeuk_bio_core::smiles_mapper::decode_72trits_to_smiles_scaffold;
use taegeuk_bio_core::sponge::sign_novel_drug_ip;
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::Path;

/// 리포트에 기록될 단일 신약 후보물질 레코드
#[derive(Clone, Debug)]
pub struct DrugCandidateRecord {
    pub rank: usize,
    pub candidate_id: String,
    pub smiles: String,
    pub total_fitness: i32,
    pub on_target_score: i32,
    pub off_target_score: i32,
    pub admet_score: i32,
    pub pocket_3d_score: i32,
    pub pocket_3d_status: String,
    pub ip_digest_17: String,
    pub ip_hex_256: String,
    pub ip_verified: bool,
}

/// 진화 탐색 결과(`MoleculeCandidate`)와 3D 포켓 평가 결과를 결합해 표준 리포트 레코드 생성
pub fn build_candidate_records(
    candidates: &[MoleculeCandidate],
    master_key: u128,
    pocket: &BindingPocket3D,
    reference_pose: &[Atom3D],
    timestamp_unix: u64,
    researcher_id: u64,
    top_k: usize,
) -> Vec<DrugCandidateRecord> {
    let limit = candidates.len().min(top_k);
    let mut records = Vec::with_capacity(limit);

    for (idx, cand) in candidates.iter().take(limit).enumerate() {
        // 1. 엘리트 슬롯 키로 72트릿 복호화 후 유효 SMILES 조립
        let row_key = derive_row_key(master_key, idx as u64);
        let smiles = decode_72trits_to_smiles_scaffold(&cand.block, row_key);

        // 2. Stage 2: 3D 포켓 2.25(9/4) 바닥 경계 입체 충돌 및 유효 접촉 판정
        let (score_3d, clashes, contacts) = pocket.score_ligand_conformer_3d(reference_pose);
        let status_3d = if score_3d > 0 {
            format!("PASS (Contacts:{}, Clashes:{})", contacts, clashes)
        } else {
            format!("REJECT (Contacts:{}, Clashes:{})", contacts, clashes)
        };

        // 3. 512비트 스펀지 해시 기반 AiJungEum PUA 17글자 IP 선행성 서명 발급 및 무손실 검증
        let (hex_sig, digest_17, _codepoints) =
            sign_novel_drug_ip(cand, timestamp_unix, researcher_id);
        let verified = verify_and_decode_17_char_digest(&digest_17)
            .map(|restored| restored == hex_sig)
            .unwrap_or(false);

        records.push(DrugCandidateRecord {
            rank: idx + 1,
            candidate_id: format!("TG-NOVEL-{:04}", idx + 1),
            smiles,
            total_fitness: cand.fitness,
            on_target_score: cand.on_score,
            off_target_score: cand.off_score,
            admet_score: cand.admet_score,
            pocket_3d_score: score_3d,
            pocket_3d_status: status_3d,
            ip_digest_17: digest_17,
            ip_hex_256: hex_sig,
            ip_verified: verified,
        });
    }

    records
}

/// 1. 표준 CSV 감사 추적 리포트 출력 (UTF-8 BOM 포함으로 엑셀/판다스 완벽 호환)
pub fn export_candidates_to_csv<P: AsRef<Path>>(
    path: P,
    records: &[DrugCandidateRecord],
) -> io::Result<()> {
    let file = File::create(path)?;
    let mut writer = BufWriter::new(file);

    // UTF-8 BOM (한글 및 PUA 유니코드 깨짐 방지)
    writer.write_all(&[0xEF, 0xBB, 0xBF])?;
    writeln!(
        writer,
        "Rank,Candidate_ID,SMILES,Total_Fitness,On_Target,Off_Target,ADMET_SA,Score_3D,Pocket_3D_Status,AJE_PUA_17_Signature,SHA3_Taegeuk_256_Hex,IP_Integrity_Verified"
    )?;

    for r in records {
        writeln!(
            writer,
            "{},{},\"{}\",{},{},{},{},{},\"{}\",{},{},{}",
            r.rank,
            r.candidate_id,
            r.smiles,
            r.total_fitness,
            r.on_target_score,
            r.off_target_score,
            r.admet_score,
            r.pocket_3d_score,
            r.pocket_3d_status,
            r.ip_digest_17,
            r.ip_hex_256,
            r.ip_verified
        )?;
    }

    writer.flush()
}

/// 2. 표준 화학 구조 데이터 파일(.sdf, V2000 Molfile + Property Tags) 출력
/// - PyMOL, RDKit, DataWarrior 등에서 즉시 로드 가능한 의약화학 표준 포맷
pub fn export_candidates_to_sdf<P: AsRef<Path>>(
    path: P,
    records: &[DrugCandidateRecord],
    reference_pose: &[Atom3D],
) -> io::Result<()> {
    let file = File::create(path)?;
    let mut writer = BufWriter::new(file);

    let atom_count = reference_pose.len();

    for r in records {
        // V2000 헤더 블록 (3줄)
        writeln!(writer, "{}", r.candidate_id)?;
        writeln!(writer, "  bio-cipher-taegeuk-zeromul 3D/ZeroMUL Engine")?;
        writeln!(
            writer,
            "  AJE-IP-17: {} | Fitness: {}",
            r.ip_digest_17, r.total_fitness
        )?;

        // 카운트 라인 (원자 수, 결합 수, V2000)
        writeln!(
            writer,
            "{:3}{:3}  0     0  0  0  0  0  0999 V2000",
            atom_count, 0
        )?;

        // 원자 좌표 블록 (0.01 Å 고정소수점 -> Å 실수 변환)
        for atom in reference_pose {
            let sym = match atom.element {
                7 => "N  ",
                8 => "O  ",
                9 => "F  ",
                16 => "S  ",
                17 => "Cl ",
                35 => "Br ",
                _ => "C  ",
            };
            writeln!(
                writer,
                "{:10.4}{:10.4}{:10.4} {} 0  0  0  0  0  0  0  0  0  0  0  0",
                (atom.x as f64) / 100.0,
                (atom.y as f64) / 100.0,
                (atom.z as f64) / 100.0,
                sym
            )?;
        }

        writeln!(writer, "M  END")?;

        // SDF 메타데이터 프로퍼티 태그 (> <TAG_NAME>)
        writeln!(writer, ">  <RANK>\n{}\n", r.rank)?;
        writeln!(writer, ">  <SMILES>\n{}\n", r.smiles)?;
        writeln!(writer, ">  <TOTAL_FITNESS>\n{}\n", r.total_fitness)?;
        writeln!(writer, ">  <ON_TARGET_SCORE>\n{}\n", r.on_target_score)?;
        writeln!(writer, ">  <OFF_TARGET_SCORE>\n{}\n", r.off_target_score)?;
        writeln!(writer, ">  <ADMET_SA_SCORE>\n{}\n", r.admet_score)?;
        writeln!(
            writer,
            ">  <POCKET_3D_BOUNDARY_9_4>\n{} ({})\n",
            r.pocket_3d_score, r.pocket_3d_status
        )?;
        writeln!(
            writer,
            ">  <AIJUNGEUM_PUA_17_SIGNATURE>\n{}\n",
            r.ip_digest_17
        )?;
        writeln!(writer, ">  <IP_256BIT_HEX_DIGEST>\n{}\n", r.ip_hex_256)?;
        writeln!(writer, ">  <IP_INTEGRITY_VERIFIED>\n{}\n", r.ip_verified)?;
        writeln!(writer, "$$$$")?;
    }

    writer.flush()
}
