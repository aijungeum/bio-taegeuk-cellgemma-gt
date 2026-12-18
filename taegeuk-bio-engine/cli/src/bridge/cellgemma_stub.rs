//! 비-macOS 플랫폼용 bridge 스텁 — 컴파일 보존(기능 없음). macOS에서는 cellgemma.rs 사용.
pub struct WeightVariant;

impl WeightVariant {
    pub fn parse(_s: &str) -> Self {
        Self
    }
}

pub fn scan_smiles_stdin(_path: &str) -> Result<(), Box<dyn std::error::Error>> {
    Err("bridge는 macOS 전용입니다".into())
}

pub fn scan_csv_parallel(
    _csv: &str,
    _out: &str,
    _limit: Option<usize>,
) -> Result<(), Box<dyn std::error::Error>> {
    Err("bridge는 macOS 전용입니다".into())
}