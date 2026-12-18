#!/usr/bin/env bash
# bio-taegeuk-cellgemma-gt — 파이프라인 단일 엔트리
# 사용:
#   ./run.sh smoke      # 각 단계 1분 내 약식 점검 (전체 동작 확인)
#   ./run.sh all        # 전체 파이프라인 (스캔 → 디코딩 → 퍼널 → 게이트)
#   ./run.sh step <1-5> # 단계별 부분 실행
#   step 1: 경로 점검·GT 캐시 확보   step 2: 엔진 채점(smoke=500/기본=50k · PKIS2_LARGE로 확장)
#     step 3: 세포주 스캔    step 4: 디코딩·GT 캐시 구축
#     step 5: 분석(퍼널·게이트·집계)
# 모델·데이터 경로: config/pipeline.toml (상대경로) — TBE_* 환경변수로 오버라이드 가능
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$(pwd)"
MODE="${1:-smoke}"
STEP="${2:-}"

say() { printf '\n\033[1;36m[run.sh]\033[0m %s\n' "$*"; }

# ── uv 환경 정책: .venv를 repo 안에 만들지 않고 uv 캐시 영역의 공유 환경을 사용 ──
# (uv add의 하드링크로 캐시와 디스크 공유 — repo마다 266MB 중복 방지)
export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-$(uv cache dir)/envs/cgt-pipeline}"

# ── GT 캐시 확보: conditions.parquet 없으면 1회 빌드 (있으면 건너뜀) ──
gt_cache_ensure() {
  local GTP
  GTP="$(cd cellgemma-taegeuk-pipeline && env -u PYTHONPATH python3 -c 'import pipeline_paths as P; print(P.gt_cache_dir / "conditions.parquet")')"
  if [[ -f "$GTP" ]]; then
    say "GT 캐시 존재 — 빌드 건너뜀 ($GTP)"
    return 0
  fi
  if [[ "$MODE" == smoke ]]; then
    say "GT 캐시 없음 — smoke은 빌드하지 않음 (본 실행 step 1/all에서 빌드)"
    return 0
  fi
  say "GT 캐시 없음 → 빌드 (Tahoe 1,026 shard, 실측 ~13분)"
  ( cd cellgemma-taegeuk-pipeline && env -u PYTHONPATH uv run step_01_gt_cache_build.py )
}

# ── 사전 검사: config 필수 경로 (누락 시 무엇이 없는지 안내 후 중단) ──
preflight() {
  say "단계 1: 경로 점검 (config/pipeline.toml)"
  gt_cache_ensure
  ( cd cellgemma-taegeuk-pipeline && env -u PYTHONPATH python3 pipeline_paths.py )
}

# ── 단계 2: 엔진 채점 (taegeuk-bio-engine) ──
engine_score() {
  local PKIS2 N_INPUT N_INPUT_M
  PKIS2="$(cd cellgemma-taegeuk-pipeline && env -u PYTHONPATH python3 -c 'import pipeline_paths as P; print(P.pkis2_dir)')"
  N_INPUT="${PKIS2}/zinc_candidates_50k.smi"   # config pkis2_dir (상대경로) · TBE_PKIS2 오버라이드
  N_INPUT_M="${PKIS2_LARGE:-$N_INPUT}"
  [[ "$N_INPUT_M" != /* ]] && N_INPUT_M="$ROOT/$N_INPUT_M"   # 상대경로 입력은 ROOT 기준으로 해석
  say "단계 2: 엔진 채점 (Rust CLI + ctypes 비교 실측)"
  if [[ ! -x taegeuk-bio-engine/target/release/taegeuk-bio-cli ]]; then
    say "  엔진 미빌드 → cargo build --release (최초 1회)"
    ( cd taegeuk-bio-engine && RUSTC_WRAPPER= cargo build --release )
  fi
  if [[ "$MODE" == smoke ]]; then
    head -500 "$N_INPUT" > /tmp/tbe_smoke_500.smi
    ( cd taegeuk-bio-engine && ./target/release/taegeuk-bio-cli --score-smiles /tmp/tbe_smoke_500.smi | tail -2 )
    ( cd taegeuk-bio-engine/python && env -u PYTHONPATH python3 -c "
import sys; sys.path.insert(0, '.')
from taegeuk_bio import TaegeukEngine
eng = TaegeukEngine()
f, e = eng.score_batch(['CC(=O)Oc1ccccc1C(=O)O', 'CN1C=NC2=C1C(=O)N(C)C(=O)N2C'])
print('  ctypes 배치 채점 OK:', list(zip(f, e)))
" )
  else
    mkdir -p "$ROOT/output"
    ( cd taegeuk-bio-engine && time ./target/release/taegeuk-bio-cli --score-smiles "$N_INPUT_M" > "$ROOT/output/engine_score_cli.tsv" )
    say "  CLI 결과: output/engine_score_cli.tsv"
  fi
}

# ── 단계 3: 세포주 스캔 (CellGemma LLM) ──
scan_cells() {
  say "단계 3: 세포주 스캔 (CellGemma)"
  if [[ "$MODE" == smoke ]]; then
    ( cd cellgemma-taegeuk-pipeline && env -u PYTHONPATH uv run step_03_full_scan_cells.py --smoke --cells 1 )
  else
    ( cd cellgemma-taegeuk-pipeline && env -u PYTHONPATH uv run step_03_full_scan_cells.py )
  fi
}

# ── 단계 4: 디코딩 ──
decode() {
  say "단계 4: 스캔 결과 디코딩 (GT 캐시 결합)"
  ( cd cellgemma-taegeuk-pipeline && env -u PYTHONPATH uv run step_04_decode_cells.py )
}

# ── 단계 5: 분석 ──
analyze() {
  say "단계 5: 분석 (전수 집계·B2 퍼널·CG 게이트)"
  ( cd cellgemma-taegeuk-pipeline && env -u PYTHONPATH uv run step_05_scan49_analysis.py )
  ( cd cellgemma-taegeuk-pipeline && env -u PYTHONPATH uv run step_05_b2_funnel_49.py )
  ( cd cellgemma-taegeuk-pipeline && env -u PYTHONPATH uv run step_05_cg_gate_check.py )
  # 논문 인용 산출물 동기화 (1MB 이하 → paper/result/)
  ( cd cellgemma-taegeuk-pipeline && env -u PYTHONPATH python3 step_05_sync_paper_outputs.py )
}

case "$MODE" in
  smoke)
    preflight; engine_score
    say "smoke 완료 — 엔진·바인딩·경로 점검 통과 (스캔·디코딩은 all/step으로)"
    ;;
  all)
    preflight; engine_score; scan_cells; decode; analyze
    say "전체 파이프라인 완료"
    ;;
  step)
    case "$STEP" in
      1) preflight ;;
      2) engine_score ;;
      3) scan_cells ;;
      4) decode ;;
      5) analyze ;;
      *) echo "단계는 1~5: 1=경로 2=엔진 3=스캔 4=디코딩 5=분석"; exit 2 ;;
    esac
    ;;
  *)
    echo "사용: ./run.sh [smoke|all|step] [1-5]"; exit 2 ;;
esac