# 예제: Rust app (taegeuk-bio-cli)

Rust 앱에서 태극 엔진을 사용하는 예제. `taegeuk-bio-cli`는 Cargo bin 크레이트로
`taegeuk-bio-core`(rlib)를 의존한다.

## 빌드

```bash
cd taegeuk-bio-engine
RUSTC_WRAPPER= cargo build --release   # sccache 환경이면 RUSTC_WRAPPER= 필수 
```

## 실행 — SMILES 파일 채점 (6열 TSV: on/off/admet/fitness/effect)

```bash
./target/release/taegeuk-bio-cli --score-smiles data/pkis2/zinc_candidates_50k.smi
```

출력 예:

```
smiles  on  off  admet  fitness  effect_score
O=c1cc2ccccn2c2cc(Cl)ccc12  12  22  12  2  0
```

## 자기 앱에 크레이트로 추가

```toml
# Cargo.toml
[dependencies]
taegeuk-bio-core = { path = "taegeuk-bio-engine/core" }   # 또는 crates.io 배포 후 버전 지정
```

```rust
use taegeuk_bio_core::smiles_mapper::smiles_to_72trits_center;
use taegeuk_bio_core::built_in::{no_toxic_arm, centroid_weights};

let trits = smiles_to_72trits_center("CC(=O)Oc1ccccc1C(=O)O", 2); // aspirin
```

## 실측 성능 (zinc 100만 후보, M5 Ultra 실측 2026-12-18)

| 경로 | 처리량 |
|---|---|
| CLI 단독 (기동 포함) | ~409만 분자/초 |
| ctypes 배치 (비교군) | ~623만 분자/초 |

기동 시간(~0.24s)이 소규모 배치에서는 지배적이므로, 파이프라인 상시 연결은
Python 바인딩(`examples/python_app_example.py`)이 우위로 판정됐다.
CLI는 단독 실행·디버깅·배치 파일 산출에 적합하다.
