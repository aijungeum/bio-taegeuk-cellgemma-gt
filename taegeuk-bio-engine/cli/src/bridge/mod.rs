//! bridge 모듈 — CellGemma 결합 계층 (응용). macOS 전용 가속은 core가 제공.
#[cfg(target_os = "macos")]
pub mod cellgemma;

#[cfg(not(target_os = "macos"))]
pub mod cellgemma {
    // 비-macOS 빌드를 위한 스텁 — 실제 기능은 macOS에서만 제공
    include!("cellgemma_stub.rs");
}