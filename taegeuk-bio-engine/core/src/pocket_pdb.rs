// src/pdb_pocket.rs
// 실제 단백질 PDB 구조 파서 및 2.25(9/4) 바닥 경계 동역학 기반 3D 입체 충돌(Steric Clash) 필터

use std::fs::File;
use std::io::{self, BufRead, BufReader};
use std::path::Path;

/// 0.01 Å 단위 고정소수점 3D 원자 좌표 (부동소수점 및 제곱근 연산 배제)
#[derive(Clone, Copy, Debug)]
pub struct Atom3D {
    pub serial: u32,
    pub atom_name: [u8; 4],
    pub res_name: [u8; 3],
    pub chain_id: u8,
    pub res_seq: i32,
    /// X, Y, Z 좌표 (단위: 0.01 Å, 예: 12.34 Å -> 1234)
    pub x: i32,
    pub y: i32,
    pub z: i32,
    pub element: u8, // 원자번호 (C=6, N=7, O=8, F=9, S=16, Cl=17)
}

/// 2.25(9/4) 바닥 경계 판정 결과
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContactZone {
    /// r < r_floor : 원자 반데르발스 반지름 침범 (심각한 입체 충돌)
    StericClash,
    /// r_floor <= r <= 2.25 * r_floor : 유효 수소결합 및 소수성 접촉 구간 (양자화 붕괴 방어 영역)
    ValidContact,
    /// r > 2.25 * r_floor : 상호작용 반경 밖 (원거리)
    OutOfRange,
}

/// 2.25(9/4) 바닥 경계 동역학 판정기 (논문 2.2절 수식 직접 구현)
/// - `r_floor` 단위: 0.01 Å (예: 일반 C-N/C-O 최소 허용 거리 2.60 Å -> r_floor = 260)
/// - (2.25)^2 = 81 / 16 = 5.0625 = 4 + 1 + 1/16 -> 비트 시프트만으로 정확 산출
#[inline(always)]
pub fn evaluate_boundary_9_4(a: &Atom3D, b: &Atom3D, r_floor: i64) -> ContactZone {
    let dx = (a.x - b.x) as i64;
    let dy = (a.y - b.y) as i64;
    let dz = (a.z - b.z) as i64;
    let dist_sq = dx * dx + dy * dy + dz * dz;

    let r_floor_sq = r_floor * r_floor;
    if dist_sq < r_floor_sq {
        return ContactZone::StericClash;
    }

    // 2.25^2 * r_floor^2 = (4 + 1 + 1/16) * r_floor^2
    let r_limit_sq = (r_floor_sq << 2) + r_floor_sq + (r_floor_sq >> 4);
    if dist_sq <= r_limit_sq {
        ContactZone::ValidContact
    } else {
        ContactZone::OutOfRange
    }
}

/// 표준 PDB(.pdb) 및 PDBx/mmCIF(.cif, .pdbx) 듀얼 포맷 자동 판별 구조 파서
pub fn parse_pdb_file<P: AsRef<Path>>(path: P) -> io::Result<(Vec<Atom3D>, Vec<Atom3D>)> {
    let file = File::open(path)?;
    let reader = BufReader::new(file);
    let mut lines: Vec<String> = Vec::new();
    let mut is_mmcif = false;

    for line_res in reader.lines() {
        let line = line_res?;
        if line.starts_with("data_") || line.starts_with("_atom_site.") {
            is_mmcif = true;
        }
        lines.push(line);
    }

    if is_mmcif {
        parse_mmcif_lines(&lines)
    } else {
        parse_legacy_pdb_lines(&lines)
    }
}

/// 1) 기존 고정폭 PDB(.pdb) 파서
fn parse_legacy_pdb_lines(lines: &[String]) -> io::Result<(Vec<Atom3D>, Vec<Atom3D>)> {
    let mut protein_atoms = Vec::new();
    let mut ligand_atoms = Vec::new();

    for line in lines {
        let is_atom = line.starts_with("ATOM  ");
        let is_het = line.starts_with("HETATM");
        if (!is_atom && !is_het) || line.len() < 54 {
            continue;
        }

        let res_str = line.get(17..20).unwrap_or("UNK").trim();
        if res_str == "HOH" || res_str == "WAT" {
            continue;
        }

        let serial: u32 = line.get(6..11).unwrap_or("0").trim().parse().unwrap_or(0);
        let name_str = line.get(12..16).unwrap_or("    ");
        let chain_id = line.as_bytes().get(21).copied().unwrap_or(b'A');
        let res_seq: i32 = line.get(22..26).unwrap_or("0").trim().parse().unwrap_or(0);

        let xf: f64 = line
            .get(30..38)
            .unwrap_or("0")
            .trim()
            .parse()
            .unwrap_or(0.0);
        let yf: f64 = line
            .get(38..46)
            .unwrap_or("0")
            .trim()
            .parse()
            .unwrap_or(0.0);
        let zf: f64 = line
            .get(46..54)
            .unwrap_or("0")
            .trim()
            .parse()
            .unwrap_or(0.0);

        let elem_str = line
            .get(76..78)
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| name_str.trim());

        let atom = build_atom3d(
            serial, name_str, res_str, chain_id, res_seq, xf, yf, zf, elem_str,
        );
        if is_atom {
            protein_atoms.push(atom);
        } else {
            ligand_atoms.push(atom);
        }
    }
    Ok((protein_atoms, ligand_atoms))
}

/// 2) 최신 PDBx/mmCIF(.cif, .pdbx) _atom_site 루프 동적 컬럼 파서
fn parse_mmcif_lines(lines: &[String]) -> io::Result<(Vec<Atom3D>, Vec<Atom3D>)> {
    let mut protein_atoms = Vec::new();
    let mut ligand_atoms = Vec::new();
    let mut col_names: Vec<String> = Vec::new();
    let mut in_atom_site = false;

    for line in lines {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            if in_atom_site && !col_names.is_empty() && trimmed.starts_with('#') {
                in_atom_site = false;
            }
            continue;
        }

        if trimmed.starts_with("_atom_site.") {
            in_atom_site = true;
            col_names.push(trimmed.to_string());
            continue;
        }

        if in_atom_site && !trimmed.starts_with('_') && !trimmed.starts_with("loop_") {
            let cols: Vec<&str> = trimmed.split_whitespace().collect();
            if cols.len() < col_names.len() {
                continue;
            }

            let get_col = |target: &str| -> Option<&str> {
                col_names
                    .iter()
                    .position(|c| c == target)
                    .and_then(|idx| cols.get(idx).copied())
            };

            let group_pdb = get_col("_atom_site.group_PDB").unwrap_or("ATOM");
            let res_str = get_col("_atom_site.label_comp_id")
                .or_else(|| get_col("_atom_site.auth_comp_id"))
                .unwrap_or("UNK");
            if res_str == "HOH" || res_str == "WAT" {
                continue;
            }

            let serial: u32 = get_col("_atom_site.id").unwrap_or("0").parse().unwrap_or(0);
            let name_str = get_col("_atom_site.label_atom_id").unwrap_or("C");
            let chain_id = get_col("_atom_site.auth_asym_id")
                .or_else(|| get_col("_atom_site.label_asym_id"))
                .and_then(|s| s.as_bytes().first().copied())
                .unwrap_or(b'A');
            let res_seq: i32 = get_col("_atom_site.auth_seq_id")
                .or_else(|| get_col("_atom_site.label_seq_id"))
                .unwrap_or("0")
                .parse()
                .unwrap_or(0);

            let xf: f64 = get_col("_atom_site.Cartn_x")
                .unwrap_or("0")
                .parse()
                .unwrap_or(0.0);
            let yf: f64 = get_col("_atom_site.Cartn_y")
                .unwrap_or("0")
                .parse()
                .unwrap_or(0.0);
            let zf: f64 = get_col("_atom_site.Cartn_z")
                .unwrap_or("0")
                .parse()
                .unwrap_or(0.0);
            let elem_str = get_col("_atom_site.type_symbol").unwrap_or(name_str);

            let atom = build_atom3d(
                serial, name_str, res_str, chain_id, res_seq, xf, yf, zf, elem_str,
            );
            if group_pdb == "ATOM" {
                protein_atoms.push(atom);
            } else {
                ligand_atoms.push(atom);
            }
        }
    }
    Ok((protein_atoms, ligand_atoms))
}

fn build_atom3d(
    serial: u32,
    name_str: &str,
    res_str: &str,
    chain_id: u8,
    res_seq: i32,
    xf: f64,
    yf: f64,
    zf: f64,
    elem_str: &str,
) -> Atom3D {
    let element = match elem_str.chars().next().unwrap_or('C') {
        'N' => 7,
        'O' => 8,
        'F' => 9,
        'S' => 16,
        'P' => 15,
        _ => {
            if elem_str.eq_ignore_ascii_case("CL") {
                17
            } else if elem_str.eq_ignore_ascii_case("BR") {
                35
            } else {
                6
            }
        }
    };

    let mut atom_name = [b' '; 4];
    for (idx, &b) in name_str.as_bytes().iter().take(4).enumerate() {
        atom_name[idx] = b;
    }
    let mut res_name = [b' '; 3];
    for (idx, &b) in res_str.as_bytes().iter().take(3).enumerate() {
        res_name[idx] = b;
    }

    Atom3D {
        serial,
        atom_name,
        res_name,
        chain_id,
        res_seq,
        x: (xf * 100.0).round() as i32,
        y: (yf * 100.0).round() as i32,
        z: (zf * 100.0).round() as i32,
        element,
    }
}

/// 결합 포켓(Binding Pocket) 추출 및 72트릿 표적 가중치 자동 생성기
pub struct BindingPocket3D {
    pub pocket_atoms: Vec<Atom3D>,
    pub center: (i32, i32, i32),
}

impl BindingPocket3D {
    /// 공결정 리간드 중심 또는 지정 좌표 반경 `radius_angstrom` 내 단백질 활성 부위 추출
    pub fn extract_around_center(
        protein_atoms: &[Atom3D],
        center: (i32, i32, i32),
        radius_angstrom: f64,
    ) -> Self {
        let r_scaled = (radius_angstrom * 100.0) as i64;
        let r_sq = r_scaled * r_scaled;

        let pocket_atoms: Vec<Atom3D> = protein_atoms
            .iter()
            .filter(|a| {
                let dx = (a.x - center.0) as i64;
                let dy = (a.y - center.1) as i64;
                let dz = (a.z - center.2) as i64;
                dx * dx + dy * dy + dz * dz <= r_sq
            })
            .copied()
            .collect();

        Self {
            pocket_atoms,
            center,
        }
    }

    /// 포켓 내 아미노산의 화학적 환경(극성/소수성/방향족)을 분석하여 72트릿 표적 가중치 자동 합성
    pub fn synthesize_72trit_target_weights(&self) -> [i8; 72] {
        let mut weights = [0i8; 72];
        let polar_cnt = self
            .pocket_atoms
            .iter()
            .filter(|a| a.element == 7 || a.element == 8)
            .count();
        let hydrophobe_cnt = self.pocket_atoms.iter().filter(|a| a.element == 6).count();

        let polar_boost = if polar_cnt >= 6 { 3i8 } else { 2i8 };
        let lipo_boost = if hydrophobe_cnt >= 10 { 2i8 } else { 1i8 };

        for i in 0..72 {
            weights[i] = match i {
                0..=44 => lipo_boost,   // ECFP4 구조 매칭 가중치
                45..=49 => 3,           // 헤테로방향족 스캐폴드 필수
                50..=54 => polar_boost, // 포켓 극성 잔기(N/O)와의 수소결합 가중치
                55..=59 => 2,           // 소수성 포켓 할로겐 안착 가중치
                _ => 1,                 // ADMET/PAINS 안전성 기본 가중치
            };
        }
        weights
    }

    /// Stage 2: 후보 리간드 3D 배좌(Conformer)에 대한 2.25(9/4) 경계 입체 충돌 및 유효 접촉 채점
    /// - `r_floor = 240` (2.40 Å): 비공유 원자간 최소 허용 반지름 (2.25 * 2.40 = 5.40 Å 유효 접촉 반경)
    pub fn score_ligand_conformer_3d(&self, ligand_conformer: &[Atom3D]) -> (i32, usize, usize) {
        let r_floor: i64 = 240; // 2.40 Å -> 상한 5.40 Å
        let mut clash_count = 0usize;
        let mut valid_contact_count = 0usize;
        let mut steric_score = 0i32;

        for lig in ligand_conformer {
            for prot in &self.pocket_atoms {
                match evaluate_boundary_9_4(lig, prot, r_floor) {
                    ContactZone::StericClash => {
                        clash_count += 1;
                        steric_score -= 15; // 입체 충돌 시 강한 감점
                    }
                    ContactZone::ValidContact => {
                        valid_contact_count += 1;
                        // 극성 원자(N/O) 간 수소결합 유효 접촉 시 보너스 가점
                        let is_hbond_pair = (lig.element == 7 || lig.element == 8)
                            && (prot.element == 7 || prot.element == 8);
                        steric_score += if is_hbond_pair { 4 } else { 2 };
                    }
                    ContactZone::OutOfRange => {}
                }
            }
        }

        (steric_score, clash_count, valid_contact_count)
    }
}

/// EGFR 키나아제 활성 부위(PDB 1M17 기준 핵심 힌지 MET793, LYS745, THR790, ASP855 모사) 내장 샘플 생성기
pub fn build_sample_egfr_pocket() -> BindingPocket3D {
    let sample_atoms = vec![
        Atom3D {
            serial: 1,
            atom_name: *b" N  ",
            res_name: *b"MET",
            chain_id: b'A',
            res_seq: 793,
            x: 2210,
            y: 450,
            z: 5520,
            element: 7,
        },
        Atom3D {
            serial: 2,
            atom_name: *b" O  ",
            res_name: *b"MET",
            chain_id: b'A',
            res_seq: 793,
            x: 2340,
            y: 380,
            z: 5690,
            element: 8,
        },
        Atom3D {
            serial: 3,
            atom_name: *b" NZ ",
            res_name: *b"LYS",
            chain_id: b'A',
            res_seq: 745,
            x: 1890,
            y: 720,
            z: 5210,
            element: 7,
        },
        Atom3D {
            serial: 4,
            atom_name: *b" OG1",
            res_name: *b"THR",
            chain_id: b'A',
            res_seq: 790,
            x: 2010,
            y: 590,
            z: 5340,
            element: 8,
        },
        Atom3D {
            serial: 5,
            atom_name: *b" OD1",
            res_name: *b"ASP",
            chain_id: b'A',
            res_seq: 855,
            x: 1750,
            y: 810,
            z: 5100,
            element: 8,
        },
        Atom3D {
            serial: 6,
            atom_name: *b" CB ",
            res_name: *b"LEU",
            chain_id: b'A',
            res_seq: 718,
            x: 2480,
            y: 620,
            z: 5410,
            element: 6,
        },
        Atom3D {
            serial: 7,
            atom_name: *b" CG ",
            res_name: *b"VAL",
            chain_id: b'A',
            res_seq: 726,
            x: 2390,
            y: 790,
            z: 5280,
            element: 6,
        },
    ];
    BindingPocket3D {
        pocket_atoms: sample_atoms,
        center: (2150, 600, 5380),
    }
}
