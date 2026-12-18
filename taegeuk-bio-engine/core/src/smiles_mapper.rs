use crate::codec::{TaegeukBlock128, Trit};

#[derive(Clone, Debug)]
struct AtomNode {
    atomic_num: u8,
    is_aromatic: bool,
    degree: u8,
    charge: i8,
    neighbors: Vec<usize>,
}

#[inline(always)]
fn fnv1a_mix(mut hash: u64, val: u64) -> u64 {
    hash ^= val;
    hash.wrapping_mul(0x1000_0000_01B3)
}

fn parse_smiles_graph(smiles: &str) -> Vec<AtomNode> {
    let bytes = smiles.as_bytes();
    let mut atoms: Vec<AtomNode> = Vec::with_capacity(bytes.len());
    let mut branch_stack: Vec<usize> = Vec::new();
    let mut ring_closures: [Option<usize>; 10] = [None; 10];
    let mut prev_atom: Option<usize> = None;
    let mut i = 0;

    while i < bytes.len() {
        let b = bytes[i];
        match b {
            b'(' => {
                if let Some(curr) = prev_atom {
                    branch_stack.push(curr);
                }
                i += 1;
            }
            b')' => {
                prev_atom = branch_stack.pop();
                i += 1;
            }
            b'0'..=b'9' => {
                let ring_idx = (b - b'0') as usize;
                if let Some(curr) = prev_atom {
                    if let Some(open_atom) = ring_closures[ring_idx].take() {
                        if open_atom != curr {
                            atoms[open_atom].neighbors.push(curr);
                            atoms[curr].neighbors.push(open_atom);
                            atoms[open_atom].degree += 1;
                            atoms[curr].degree += 1;
                        }
                    } else {
                        ring_closures[ring_idx] = Some(curr);
                    }
                }
                i += 1;
            }
            b'=' | b'#' | b'-' | b'/' | b'\\' | b'@' => {
                i += 1;
            }
            b'[' => {
                let mut end = i + 1;
                while end < bytes.len() && bytes[end] != b']' {
                    end += 1;
                }
                let bracket_str = &smiles[i..=end.min(bytes.len() - 1)];
                let (atomic_num, is_arom) =
                    if bracket_str.contains('N') || bracket_str.contains('n') {
                        (7, bracket_str.contains('n'))
                    } else if bracket_str.contains('O') || bracket_str.contains('o') {
                        (8, bracket_str.contains('o'))
                    } else if bracket_str.contains('S') || bracket_str.contains('s') {
                        (16, bracket_str.contains('s'))
                    } else {
                        (6, false)
                    };
                let charge = if bracket_str.contains('+') {
                    1
                } else if bracket_str.contains('-') {
                    -1
                } else {
                    0
                };

                let new_idx = atoms.len();
                atoms.push(AtomNode {
                    atomic_num,
                    is_aromatic: is_arom,
                    degree: 0,
                    charge,
                    neighbors: Vec::new(),
                });
                if let Some(p) = prev_atom {
                    atoms[p].neighbors.push(new_idx);
                    atoms[new_idx].neighbors.push(p);
                    atoms[p].degree += 1;
                    atoms[new_idx].degree += 1;
                }
                prev_atom = Some(new_idx);
                i = end + 1;
            }
            _ => {
                let (atomic_num, is_aromatic, step) =
                    if b == b'C' && i + 1 < bytes.len() && bytes[i + 1] == b'l' {
                        (17, false, 2)
                    } else if b == b'B' && i + 1 < bytes.len() && bytes[i + 1] == b'r' {
                        (35, false, 2)
                    } else {
                        match b {
                            b'C' => (6, false, 1),
                            b'c' => (6, true, 1),
                            b'N' => (7, false, 1),
                            b'n' => (7, true, 1),
                            b'O' => (8, false, 1),
                            b'o' => (8, true, 1),
                            b'F' => (9, false, 1),
                            b'S' => (16, false, 1),
                            b's' => (16, true, 1),
                            b'P' => (15, false, 1),
                            _ => {
                                i += 1;
                                continue;
                            }
                        }
                    };

                let new_idx = atoms.len();
                atoms.push(AtomNode {
                    atomic_num,
                    is_aromatic,
                    degree: 0,
                    charge: 0,
                    neighbors: Vec::new(),
                });
                if let Some(p) = prev_atom {
                    atoms[p].neighbors.push(new_idx);
                    atoms[new_idx].neighbors.push(p);
                    atoms[p].degree += 1;
                    atoms[new_idx].degree += 1;
                }
                prev_atom = Some(new_idx);
                i += step;
            }
        }
    }
    atoms
}

fn detect_pains_and_toxicity(smiles: &str, atoms: &[AtomNode]) -> (bool, bool, bool) {
    let has_nitro = smiles.contains("[N+](=O)[O-]") || smiles.contains("N(=O)=O");
    let has_quinone = smiles.contains("O=C1C=CC(=O)C=C1") || smiles.contains("O=c1ccc(=O)");
    let has_rhodanine = smiles.contains("S=C1NC(=O)CS1") || smiles.contains("O=C1CSC(=S)N1");
    let has_michael_acceptor = smiles.contains("C=CC=O") && !smiles.contains("c1");
    let long_aliphatic = smiles.contains("CCCCCCCC");

    let heavy_halogens = atoms
        .iter()
        .filter(|a| a.atomic_num == 17 || a.atomic_num == 35)
        .count();

    let is_pains = has_quinone || has_rhodanine || has_michael_acceptor;
    let is_toxic = has_nitro || long_aliphatic || heavy_halogens >= 3;
    let is_drug_like = atoms.len() >= 10 && atoms.len() <= 45 && !is_pains && !is_toxic;

    (is_pains, is_toxic, is_drug_like)
}

pub fn smiles_to_72trits(smiles: &str) -> [Trit; 72] {
    smiles_to_72trits_center(smiles, 12)
}

/// 중심축(60..72) 인코딩 케이스 변형 — 2026-12-17 사용자 지시 실험용.
/// 케이스 12 = 현행(무변경). 1/2/3은 중심 시간축을 균형3진 3¹/3²/3³ 상태로 압축한다.
/// 나선팔 구간(0..60: WL 해시 버킷 + 속성)은 모든 케이스에서 동일하다.
pub fn smiles_to_72trits_center(smiles: &str, center_case: u8) -> [Trit; 72] {
    let mut trits = [Trit::Zero; 72];
    let atoms = parse_smiles_graph(smiles);
    if atoms.is_empty() {
        return trits;
    }

    let n = atoms.len();
    let mut inv_curr: Vec<u64> = atoms
        .iter()
        .map(|a| {
            let mut h = 0xCBF2_9CE4_8422_2325u64;
            h = fnv1a_mix(h, a.atomic_num as u64);
            h = fnv1a_mix(h, a.is_aromatic as u64);
            h = fnv1a_mix(h, a.degree as u64);
            fnv1a_mix(h, (a.charge + 4) as u64)
        })
        .collect();

    let mut bucket_acc = [0i32; 45];
    for radius in 0..=2u64 {
        let mut inv_next = vec![0u64; n];
        for idx in 0..n {
            let mut h = fnv1a_mix(0xCBF2_9CE4_8422_2325, radius);
            h = fnv1a_mix(h, inv_curr[idx]);

            let mut nbr_hashes: Vec<u64> = atoms[idx]
                .neighbors
                .iter()
                .map(|&nb| inv_curr[nb])
                .collect();
            nbr_hashes.sort_unstable();
            for nh in nbr_hashes {
                h = fnv1a_mix(h, nh);
            }
            inv_next[idx] = h;

            let bucket = (h % 45) as usize;
            let sign = if ((h >> 16) & 1) == 0 { 1 } else { -1 };
            bucket_acc[bucket] += sign;
        }
        inv_curr = inv_next;
    }

    for i in 0..45 {
        trits[i] = if bucket_acc[i] > 0 {
            Trit::Pos
        } else if bucket_acc[i] < 0 {
            Trit::Neg
        } else {
            Trit::Zero
        };
    }

    let arom_n = atoms
        .iter()
        .filter(|a| a.atomic_num == 7 && a.is_aromatic)
        .count();
    let h_atoms = atoms
        .iter()
        .filter(|a| a.atomic_num == 7 || a.atomic_num == 8)
        .count();
    let f_cl = atoms
        .iter()
        .filter(|a| a.atomic_num == 9 || a.atomic_num == 17)
        .count();

    for i in 45..50 {
        trits[i] = if (i - 45) < arom_n * 2 {
            Trit::Pos
        } else {
            Trit::Zero
        };
    }
    for i in 50..55 {
        trits[i] = if (i - 50) < h_atoms && h_atoms <= 9 {
            Trit::Pos
        } else if h_atoms > 11 {
            Trit::Neg
        } else {
            Trit::Zero
        };
    }
    for i in 55..60 {
        trits[i] = if (i - 55) < f_cl * 2 && f_cl <= 3 {
            Trit::Pos
        } else {
            Trit::Zero
        };
    }

    let (is_pains, is_toxic, is_drug_like) = detect_pains_and_toxicity(smiles, &atoms);
    match center_case {
        1 => {
            // 3¹ — 경보 통합 1 trit
            trits[60] = if is_pains || is_toxic {
                Trit::Neg
            } else if is_drug_like {
                Trit::Pos
            } else {
                Trit::Zero
            };
        }
        2 => {
            // 3² — pains / toxic 독립 2 trits
            trits[60] = if is_pains { Trit::Neg } else { Trit::Zero };
            trits[61] = if is_toxic { Trit::Neg } else { Trit::Zero };
        }
        3 => {
            // 3³ — pains / toxic / drug_like 3 trits
            trits[60] = if is_pains { Trit::Neg } else { Trit::Zero };
            trits[61] = if is_toxic { Trit::Neg } else { Trit::Zero };
            trits[62] = if is_drug_like { Trit::Pos } else { Trit::Zero };
        }
        _ => {
            // 12 — 현행: pains 6 + toxic 6 + drug_like 전체 Pos
            for i in 60..72 {
                let off = i - 60;
                if (is_pains && off < 6) || (is_toxic && off >= 6) {
                    trits[i] = Trit::Neg;
                } else if is_drug_like {
                    trits[i] = Trit::Pos;
                } else {
                    trits[i] = Trit::Zero;
                }
            }
        }
    }

    trits
}

pub fn decode_72trits_to_smiles_scaffold(block: &TaegeukBlock128, row_key: u128) -> String {
    crate::compat::decode_scaffold_smiles(block, row_key)
}

#[derive(Clone, Debug)]
pub struct PharmacophoreModeProfile {
    pub mode_name: &'static str,
    pub binding_site: &'static str,
    pub on_target_weights: [i8; 72],
}

pub fn get_extended_egfr_reference_library() -> (Vec<&'static str>, Vec<&'static str>) {
    let ref_actives = vec![
        "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1",
        "COCCOc1cc2ncnc(Nc3cccc(C#C)c3)c2cc1OCCOC",
        "COc1cc2ncnc(Nc3ccc(Br)cc3F)c2cc1OCC1CCN(C)CC1",
        "COc1cc2ncnc(Nc3cccc(C#C)c3)c2cc1OCCOCCOC",
        "CS(=O)(=O)CCNCc1ccc(o1)c2ccc3ncnc(Nc4ccc(OCc5cccc(F)c5)c(Cl)c4)c3c2",
        "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OC",
        "CN(C)C/C=C/C(=O)Nc1cc2c(Nc3ccc(F)c(Cl)c3)ncnc2cc1OC1CCOC1",
        "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1NC(=O)/C=C/CN1CCCCC1",
        "CCOc1cc2ncc(C#N)c(Nc3ccc(OCc4ccccn4)c(Cl)c3)c2cc1NC(=O)/C=C/CN(C)C",
        "CN(C)C/C=C/C(=O)Nc1cc2c(Nc3ccc(F)c(Cl)c3)ncnc2cc1OCC1CCN(C)CC1",
        "C=CC(=O)Nc1cccc(Nc2nc(Nc3ccc(N4CCOCC4)cc3OC)ncc2C(F)(F)F)c1",
        "COc1cc(N(C)CCN(C)C)c(NC(=O)C=C)cc1Nc2nccc(n2)c3cn(C)c4ccccc34",
        "COc1cc(N2CCN(C)CC2)ccc1Nc2ncc(Cl)c(Nc3ccccc3P(=O)(C)C)n2",
        "C=CC(=O)Nc1cccc(Nc2nc(Nc3ccc(N4CCN(C)CC4)cc3OC)ncc2C(F)(F)F)c1",
        "COc1cc(N(C)CCN(C)C)c(NC(=O)C=C)cc1Nc2nccc(n2)c3cnc4ccccc4c3",
        "CN1CCN(CC1)c2ccc(Nc3ncc4c(n3)N(C)c5ccccc5C(=O)N4C)cc2",
        "O=C(Nc1ccc(N2CCNCC2)cc1)c1cc(Cl)ccc1Oc1ccc(F)cc1",
        "COc1ccc(Nc2ncnc3cc(OC)c(OC)cc23)cc1C(=O)Nc1cccc(C(F)(F)F)c1",
    ];

    let ref_decoys = vec![
        "CCCCCCCCCCCCNc1ncnc2ccccc12",
        "CCCCCCCCCCN(CC)CCc1ccccc1",
        "Fc1ccc(C(CCCN2CCC(O)(c3ccc(Cl)cc3)CC2)c2ccc(F)cc2)cc1",
        "O=C1C=CC(=O)C=C1Nc2ccccc2",
        "O=C1C=CC(=O)c2ccccc21",
        "S=C1NC(=O)CS1",
        "O=C1CSC(=S)N1c2ccccc2",
        "C1=CC(=O)C(=O)C=C1",
        "O=C(C=Cc1ccccc1)c1ccccc1",
        "N#CC(=Cc1ccc(O)c(O)c1)C(=O)N",
        "c1ccc([N+](=O)[O-])cc1",
        "COc1cc2ncnc(Nc3ccc([N+](=O)[O-])cc3)c2cc1OC",
        "O=NN(CCCl)C(=O)Nc1ccccc1",
        "NNc1ccccc1",
        "O=Cc1ccc(O)cc1",
        "c1ccc2c(c1)ccc1c3ccccc3ccc21",
    ];

    (ref_actives, ref_decoys)
}

pub fn build_binding_mode_separated_models() -> (Vec<PharmacophoreModeProfile>, [i8; 72], [i8; 72])
{
    let mode_groups: [(&str, &str, &[&str]); 4] = [
        (
            "Gen1-Reversible-ATP",
            "Orthosteric ATP Pocket (Reversible)",
            &[
                "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1",
                "COCCOc1cc2ncnc(Nc3cccc(C#C)c3)c2cc1OCCOC",
                "COc1cc2ncnc(Nc3ccc(Br)cc3F)c2cc1OCC1CCN(C)CC1",
                "COc1cc2ncnc(Nc3cccc(C#C)c3)c2cc1OCCOCCOC",
                "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OC",
            ],
        ),
        (
            "Gen2-Covalent-C797",
            "Orthosteric ATP Pocket (C797 Covalent)",
            &[
                "CN(C)C/C=C/C(=O)Nc1cc2c(Nc3ccc(F)c(Cl)c3)ncnc2cc1OC1CCOC1",
                "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1NC(=O)/C=C/CN1CCCCC1",
                "CCOc1cc2ncc(C#N)c(Nc3ccc(OCc4ccccn4)c(Cl)c3)c2cc1NC(=O)/C=C/CN(C)C",
                "CN(C)C/C=C/C(=O)Nc1cc2c(Nc3ccc(F)c(Cl)c3)ncnc2cc1OCC1CCN(C)CC1",
            ],
        ),
        (
            "Gen3-T790M-Selective",
            "Mutant T790M ATP Pocket (Pyrimidine Core)",
            &[
                "COc1cc(N(C)CCN(C)C)c(NC(=O)C=C)cc1Nc2nccc(n2)c3cn(C)c4ccccc34",
                "COc1cc(N2CCN(C)CC2)ccc1Nc2ncc(Cl)c(Nc3ccccc3P(=O)(C)C)n2",
                "C=CC(=O)Nc1cccc(Nc2nc(Nc3ccc(N4CCN(C)CC4)cc3OC)ncc2C(F)(F)F)c1",
                "COc1cc(N(C)CCN(C)C)c(NC(=O)C=C)cc1Nc2nccc(n2)c3cnc4ccccc4c3",
                "CN1CCN(CC1)c2ccc(Nc3ncc4c(n3)N(C)c5ccccc5C(=O)N4C)cc2",
            ],
        ),
        (
            "Gen4-Allosteric-C797S",
            "Allosteric Pocket (Non-ATP Competitive)",
            &[
                "O=C(Nc1ccc(N2CCNCC2)cc1)c1cc(Cl)ccc1Oc1ccc(F)cc1",
                "COc1ccc(Nc2ncnc3cc(OC)c(OC)cc23)cc1C(=O)Nc1cccc(C(F)(F)F)c1",
                "CS(=O)(=O)CCNCc1ccc(o1)c2ccc3ncnc(Nc4ccc(OCc5cccc(F)c5)c(Cl)c4)c3c2",
            ],
        ),
    ];

    let mut profiles = Vec::with_capacity(mode_groups.len());
    for (mode_name, binding_site, smiles_list) in mode_groups {
        let mut w = [0i8; 72];
        let count = smiles_list.len() as i32;
        let mut acc = [0i32; 72];
        for &smi in smiles_list {
            let t = smiles_to_72trits(smi);
            for i in 0..60 {
                acc[i] += (t[i] as i32) * 3;
            }
        }
        for i in 0..60 {
            w[i] = (acc[i] / count.max(1)).clamp(-4, 4) as i8;
        }
        for i in 45..60 {
            w[i] = w[i].max(3);
        }
        for i in 60..72 {
            w[i] = 1;
        }
        profiles.push(PharmacophoreModeProfile {
            mode_name,
            binding_site,
            on_target_weights: w,
        });
    }

    let (_, ref_decoys) = get_extended_egfr_reference_library();
    let mut off_target = [0i8; 72];
    let mut admet_sa = [0i8; 72];
    for &smi in &ref_decoys {
        let t = smiles_to_72trits(smi);
        for i in 0..45 {
            if t[i] != Trit::Zero {
                off_target[i] = off_target[i].saturating_add(t[i] as i8).clamp(-4, 4);
            }
        }
    }
    for i in 45..60 {
        admet_sa[i] = 1;
    }
    for i in 60..72 {
        off_target[i] = -3;
        admet_sa[i] = 3;
    }

    (profiles, off_target, admet_sa)
}

#[allow(dead_code)]
pub fn build_egfr_pharmacophore_weights() -> ([i8; 72], [i8; 72], [i8; 72]) {
    let (profiles, shared_off, shared_admet) = build_binding_mode_separated_models();
    (profiles[0].on_target_weights, shared_off, shared_admet)
}
