// compat — 트릿→SMILES 스캐폴드 디코더 (원래 CG 브리지용, 순수 변환만 포함 — MLX/LLM 의존 없음)
use crate::codec::TaegeukBlock128;
use crate::compat_shim::decode_72trits;
pub fn decode_scaffold_smiles(block: &TaegeukBlock128, row_key: u128) -> String {
    let trits = decode_72trits(block, row_key);

    let hash_slice = |slice: &[i32], seed: usize| -> usize {
        slice.iter().enumerate().fold(0usize, |acc, (i, &v)| {
            acc.wrapping_mul(31)
                .wrapping_add(((v + 2) as usize) * (i + seed))
        })
    };

    // 어휘는 런타임 로딩(vocab.rs). 미지정 시 내장 기본값 = 기존 배열과 동일.
    let v = crate::vocab::get();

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
