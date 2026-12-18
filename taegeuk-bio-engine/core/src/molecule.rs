//! 진화 후보 구조체 — core가 참조하는 최소 정의 (cli/evolution과 공유).
//! 진화 루프 전체는 cli 쪽에 남아 있고, core는 구조체만 공유한다.
use crate::codec::TaegeukBlock128;

#[derive(Clone, Debug)]
pub struct MoleculeCandidate {
    pub orig_idx: u64,
    pub block: TaegeukBlock128,
    pub on_score: i32,
    pub off_score: i32,
    pub admet_score: i32,
    pub fitness: i32,
}

/// xorshift64 기반 초경량 RNG — 진화 루프용 (thread_rng 대비 수백 배 빠름)
pub struct FastRng(pub u64);
impl FastRng {
    #[inline(always)]
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
}