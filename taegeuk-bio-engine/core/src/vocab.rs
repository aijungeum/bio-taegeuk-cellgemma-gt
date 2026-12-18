// src/vocab.rs
// 디코더 어휘(코어·탄두·치환기)의 런타임 로딩.
//
// 동기: 어휘가 Rust 소스에 하드코딩돼 있어 화학 공간을 넓히려면 매번 재빌드해야 했다.
//       JSON으로 외부화하면 어휘 추가 후 즉시 성능(커버리지·처리량)을 측정할 수 있다.
//
// 사용: --vocab <path.json>  (미지정 시 내장 기본값 = 기존 동작과 동일)

use serde::Deserialize;
use std::sync::OnceLock;

#[derive(Deserialize, Clone, Debug)]
pub struct CoreEntry {
    pub prefix: String,
    pub suffix: String,
    #[serde(default)]
    pub tail: bool, // 치환기(tail) 부착 가능 여부
}

#[derive(Deserialize, Clone, Debug)]
pub struct Vocab {
    pub cores: Vec<CoreEntry>,
    pub warheads: Vec<String>,
    pub tails: Vec<String>,
}

static VOCAB: OnceLock<Vocab> = OnceLock::new();

/// 내장 기본 어휘 — 기존 하드코딩 배열과 완전히 동일(동작 보존).
pub fn defaults() -> Vocab {
    let cores_raw: [(&str, &str, bool); 12] = [
        ("COc1cc2ncnc(", "c2cc1", true),
        ("COc1ccc2nc(", "cnc2c1", false),
        ("O=C(", "c1ccc2[nH]cnc2c1", true),
        ("CN1CCN(CC1)c2ccc(", "cc2", true),
        ("O=C(Nc1ccc(", "cc1)c2ccncc2", true),
        ("Cc1nc2ccccc2n1CC(=O)(", "", false),
        ("COc1ccc(", "cc1c2nc3ccccc3[nH]2", false),
        ("O=C(", "c1cc2ccccc2[nH]1", false),
        ("Fc1ccc2nc(", "cnc2c1", false),
        ("Clc1ccc2ncnc(", "c2c1", false),
        ("O=C(", "c1ccc2nccnc2c1", false),
        ("COc1cc2c(ncnc2cc1", "", true),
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
    Vocab {
        cores: cores_raw
            .iter()
            .map(|(p, s, t)| CoreEntry { prefix: p.to_string(), suffix: s.to_string(), tail: *t })
            .collect(),
        warheads: warheads.iter().map(|s| s.to_string()).collect(),
        tails: tails.iter().map(|s| s.to_string()).collect(),
    }
}

/// 어휘 로딩(1회). path=None이면 내장 기본값.
pub fn load(path: Option<&str>) -> Result<(), String> {
    let v = match path {
        Some(p) => {
            let text = std::fs::read_to_string(p)
                .map_err(|e| format!("어휘 파일 읽기 실패({p}): {e}"))?;
            let v: Vocab = serde_json::from_str(&text)
                .map_err(|e| format!("어휘 JSON 파싱 실패({p}): {e}"))?;
            if v.cores.is_empty() || v.warheads.is_empty() || v.tails.is_empty() {
                return Err("어휘는 cores/warheads/tails 모두 비어 있으면 안 된다".into());
            }
            v
        }
        None => defaults(),
    };
    VOCAB.set(v).map_err(|_| "어휘가 이미 로딩됨".to_string())
}

pub fn get() -> &'static Vocab {
    VOCAB.get_or_init(defaults)
}
