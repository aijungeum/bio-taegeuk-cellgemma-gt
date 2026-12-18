//! taegeuk-bio-core — 태극 이중진법 바이오 채점 엔진 핵심 라이브러리.
//!
//! 이 크레이트는 LLM/ML 앱 의존이 전혀 없다 — CI에서 문자열 검사로 강제한다.
//! SMILES→72트릿 결정론적 인코딩, 채널 분리 채점, 포켓 가중치 합성, 가속 계층 포함.

pub mod accel_simd_gpu;
pub mod aje_pua;
pub mod built_in_data;
pub mod codec;
pub mod compat;
pub mod compat_shim;
pub mod metal_zerocopy;
pub mod molecule;
pub mod pocket_pdb;
pub mod smiles_mapper;
pub mod sponge;
pub mod vocab;
pub mod zeromul;

pub use codec::{TaegeukBlock128, Trit};
pub use smiles_mapper::{smiles_to_72trits, smiles_to_72trits_center};

/// 내장 가중치 접근 (데이터셋별 주입은 미래 sub_가중치 API)
pub mod built_in {
    pub use crate::built_in_data::{centroid_weights, no_toxic_arm, Weights};
}