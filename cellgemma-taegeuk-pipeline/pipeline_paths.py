# pipeline_paths.py — 이관 파이프라인 공통 경로 해석 (config/pipeline.toml)
#
# 사용: from pipeline_paths import P; tahoe = P.tahoe_dir

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # cellgemma-taegeuk-pipeline/의 상위 = repo 루트


class FilePathsError(RuntimeError):
    """config가 가리키는 필수 파일·디렉터리 누락. 안내 메시지 포함."""


def _load_toml() -> dict:
    cfg = ROOT / "config" / "pipeline.toml"
    if not cfg.exists():
        raise FilePathsError(
            f"[경로 누락] config 파일이 없다: {cfg}\n"
            f"  → repo 루트의 config/pipeline.toml를 확인하라 (ROOT={ROOT})"
        )
    if sys.version_info >= (3, 11):
        import tomllib
        with open(cfg, "rb") as f:
            return tomllib.load(f)
    # 3.10 이하 폴백: 아주 단순한 key = "value" 파서 (섹션 무시)
    out = {}
    for line in cfg.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or line.startswith("["):
            continue
        if "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip().strip('"')
    return out


def _resolve(key: str, env: str) -> Path:
    section = _CFG.get("paths", {})
    raw = os.environ.get(env) or section.get(key, "")
    p = Path(raw)
    if not p.is_absolute():
        p = ROOT / p
    return p


_CFG = _load_toml()

tahoe_dir = _resolve("tahoe_dir", "TBE_TAHOE_DIR")
gt_cache_dir = _resolve("gt_cache_dir", "TBE_GT_CACHE")
cell_controls_dir = _resolve("cell_controls_dir", "TBE_CELL_CONTROLS")
model_dir = _resolve("model_dir", "TBE_MODEL_DIR")
bench_dir = _resolve("bench_dir", "TBE_BENCH_DIR")
pkis2_dir = _resolve("pkis2_dir", "TBE_PKIS2")
l1000_dir = _resolve("l1000_dir", "TBE_L1000_DIR")
pdb_targets_dir = _resolve("pdb_targets_dir", "TBE_PDB_DIR")
cache_dir = _resolve("cache_dir", "TBE_CACHE_DIR")
scan_dir = _resolve("scan_dir", "TBE_SCAN_DIR")
decoder_dir = _resolve("decoder_dir", "TBE_DECODER_DIR")
engine_bin = _resolve("engine_bin", "TBE_ENGINE_BIN")


# ── CellGemma 부속 자원 (본체 model_dir 안: decoders/, controls_sample.json) ──
def cellgemma_resource(rel: str) -> Path:
    """CellGemma 부속 자원 경로. model_dir 하위에 없으면 누락 안내 후 예외."""
    p = model_dir / rel
    if not p.exists():
        raise FilePathsError(
            f"[CellGemma] 자원 미발견: {p}\n"
            f"  → model_dir({model_dir})에 {rel} 이(가) 있어야 한다 (decoders/, controls_sample.json)")
    return p


def check(required: list[Path] | None = None) -> None:
    """필수 경로 존재 검사. 누락이 모두 무엇인지 안내 후 예외.

    gt_cache는 프로젝트 생성물이므로 필수에서 제외 — 누락 시 run.sh(비-smoke)가
    gt_cache_build.py로 빌드한다. 직접 check(required=[gt_cache_dir])로 강제 검사 가능.
    """
    targets = required or [model_dir, tahoe_dir, cell_controls_dir]
    missing = [(t, _hint(t)) for t in targets if not t.exists()]
    if missing:
        lines = ["[경로 누락] 다음 경로가 존재하지 않는다:"]
        for p, hint in missing:
            lines.append(f"  ✗ {p}" + (f"  (안내: {hint})" if hint else ""))
        lines.append("  → config/pipeline.toml 경로 수정 또는 심볼릭 링크 생성.")
        raise FilePathsError("\n".join(lines))


def _hint(p: Path) -> str:
    name = p.name
    if "cellgemma" in name.lower():
        return "model/ 링크: ln -s <원본 cellgemma-e4b> model/cellgemma-e4b"
    if "Tahoe" in name:
        return "data/ 링크: ln -s <Tahoe-100M 원본> data/Tahoe-100M"
    if "gt_cache" in name:
        return "GT 캐시: cg_uma_workspace/case1/gt_cache 위치 확인"
    if "cell_controls" in name:
        return "CVCL 대조군 json 폴더"
    if "L1000" in name:
        return "level5 gctx·siginfo 위치 (35GB — 링크 권장)"
    return ""


if __name__ == "__main__":
    try:
        check()
        print("[경로 OK] 필수 경로 전부 존재:")
        for p in (model_dir, tahoe_dir, gt_cache_dir, cell_controls_dir):
            print("  ✓", p)
        if not gt_cache_dir.exists():
            print("  △ gt_cache 없음 — run.sh(비-smoke)가 gt_cache_build.py로 빌드한다")
    except FilePathsError as e:
        print(e)
        sys.exit(1)