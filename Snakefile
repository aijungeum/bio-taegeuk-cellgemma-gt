# smoke: snakemake -c1
# all :  snakemake -c1 --config mode=all
# snakemake -c1 step1   # 1단계: 경로 점검·GT 캐시 확보
# snakemake -c1 step2   # 2단계: 엔진 채점
# snakemake -c1 step3 --config mode=all   # 3단계: 세포주 스캔
# snakemake -c1 step4 --config mode=all   # 4단계: 디코딩
# snakemake -c1 step5 --config mode=all   # 5단계: 분석
# snakemake -n -p --config mode=all           # 어떤 단계가 생략되고 실행될지 미리 확인
# snakemake -c1 -f analyze --config mode=all  # 이미 완료된 5단계(analyze)만 강제 재실행

import os
import sys
import subprocess
from pathlib import Path

# ── 1. 기본 설정 및 환경 변수 세팅 ──
ROOT = Path(workflow.basedir).resolve()
PIPELINE_DIR = ROOT / "cellgemma-taegeuk-pipeline"
ENGINE_DIR = ROOT / "taegeuk-bio-engine"

# uv 환경 정책 (공유 캐시 환경 자동 설정)
if "UV_PROJECT_ENVIRONMENT" not in os.environ:
    uv_cache = subprocess.check_output(["uv", "cache", "dir"], text=True).strip()
    os.environ["UV_PROJECT_ENVIRONMENT"] = f"{uv_cache}/envs/cgt-pipeline"

# Python 모듈에서 경로 동적 로드 (pipeline_paths.py 연동)
sys.path.insert(0, str(PIPELINE_DIR))
import pipeline_paths as P

GT_CACHE_FILE = Path(P.gt_cache_dir) / "conditions.parquet"
PKIS2_DIR = Path(P.pkis2_dir)
N_INPUT = PKIS2_DIR / "zinc_candidates_50k.smi"

# PKIS2_LARGE 환경변수 오버라이드 및 상대경로 처리
raw_large = os.environ.get("PKIS2_LARGE", str(N_INPUT))
N_INPUT_M = Path(raw_large) if Path(raw_large).is_absolute() else (ROOT / raw_large)

# ── 2. 실행 모드 엔트리 (기본값: smoke / 전체: --config mode=all) ──
MODE = config.get("mode", "smoke")

rule all:
    input:
        "output/.step5_analyze.done" if MODE == "all" else "output/.smoke.done"

# ── 3. 단계별 단독 실행용 단축 규칙 (기존 ./run.sh step 1~5 대체) ──
rule step1:
    input: "output/.step1_preflight.done"
rule step2:
    input: "output/engine_score_cli.tsv"
rule step3:
    input: "output/.step3_scan.done"
rule step4:
    input: "output/.step4_decode.done"
rule step5:
    input: "output/.step5_analyze.done"

# ── 4. 사전 빌드 및 GT 캐시 규칙 (파일이 있으면 Snakemake가 자동 건너뜀) ──
rule build_gt_cache:
    output:
        GT_CACHE_FILE
    shell:
        """
        echo "[Snakemake] GT 캐시 없음 → 빌드 (Tahoe 1,026 shard, 실측 ~13분)"
        cd {PIPELINE_DIR} && env -u PYTHONPATH uv run step_01_gt_cache_build.py
        """

rule build_rust_engine:
    output:
        ENGINE_DIR / "target/release/taegeuk-bio-cli"
    shell:
        """
        echo "[Snakemake] 엔진 미빌드 → cargo build --release (최초 1회)"
        cd {ENGINE_DIR} && RUSTC_WRAPPER= cargo build --release
        """

# ── 5. 단계 1: 경로 점검 (smoke 외 모드에서는 GT 캐시까지 확보 — run.sh gt_cache_ensure과 동일) ──
rule preflight:
    input:
        gt = str(GT_CACHE_FILE) if MODE != "smoke" else []
    output:
        touch("output/.step1_preflight.done")
    shell:
        """
        echo "[Snakemake] 단계 1: 경로 점검 (config/pipeline.toml)"
        cd {PIPELINE_DIR} && env -u PYTHONPATH python3 pipeline_paths.py
        """

# ── 6. 단계 2: 엔진 채점 (smoke vs all 분기) ──
rule smoke_test:
    input:
        "output/.step1_preflight.done",
        cli = ENGINE_DIR / "target/release/taegeuk-bio-cli",
        smi = N_INPUT
    output:
        touch("output/.smoke.done")
    shell:
        """
        echo "[Snakemake] Smoke 점검: Rust CLI + ctypes 비교 실측"
        head -500 "{input.smi}" > /tmp/tbe_smoke_500.smi
        ( cd {ENGINE_DIR} && ./target/release/taegeuk-bio-cli --score-smiles /tmp/tbe_smoke_500.smi | tail -2 )
        ( cd {ENGINE_DIR}/python && env -u PYTHONPATH python3 -c "
import sys; sys.path.insert(0, '.')
from taegeuk_bio import TaegeukEngine
eng = TaegeukEngine()
f, e = eng.score_batch(['CC(=O)Oc1ccccc1C(=O)O', 'CN1C=NC2=C1C(=O)N(C)C(=O)N2C'])
print('  ctypes 배치 채점 OK:', list(zip(f, e)))
" )
        echo "[Snakemake] smoke 완료 — 엔진·바인딩·경로 점검 통과"
        """

rule engine_score:
    input:
        "output/.step1_preflight.done",
        cli = ENGINE_DIR / "target/release/taegeuk-bio-cli",
        smi = N_INPUT_M
    output:
        tsv = "output/engine_score_cli.tsv"
    shell:
        """
        echo "[Snakemake] 단계 2: 본 엔진 채점"
        mkdir -p "{ROOT}/output"
        cd {ENGINE_DIR} && time ./target/release/taegeuk-bio-cli --score-smiles "{input.smi}" > "{ROOT}/{output.tsv}"
        """

# ── 7. 단계 3: 세포주 스캔 (CellGemma LLM) ──
rule scan_cells:
    input:
        "output/.step1_preflight.done",  
        "output/engine_score_cli.tsv"
    output:
        touch("output/.step3_scan.done")
    params:
        flag = "--smoke --cells 1" if MODE == "smoke" else ""
    shell:
        """
        echo "[Snakemake] 단계 3: 세포주 스캔 (CellGemma)"
        cd {PIPELINE_DIR} && env -u PYTHONPATH uv run step_03_full_scan_cells.py {params.flag}
        """

# ── 8. 단계 4: 디코딩 ──
rule decode:
    input:
        "output/.step3_scan.done",
        GT_CACHE_FILE
    output:
        touch("output/.step4_decode.done")
    shell:
        """
        echo "[Snakemake] 단계 4: 스캔 결과 디코딩 (GT 캐시 결합)"
        cd {PIPELINE_DIR} && env -u PYTHONPATH uv run step_04_decode_cells.py
        """

# ── 9. 단계 5: 분석 및 논문 산출물 동기화 ──
rule analyze:
    input:
        "output/.step4_decode.done"
    output:
        touch("output/.step5_analyze.done")
    shell:
        """
        echo "[Snakemake] 단계 5: 분석 (전수 집계·B2 퍼널·CG 게이트)"
        cd {PIPELINE_DIR}
        env -u PYTHONPATH uv run step_05_scan49_analysis.py
        env -u PYTHONPATH uv run step_05_b2_funnel_49.py
        env -u PYTHONPATH uv run step_05_cg_gate_check.py
        env -u PYTHONPATH python3 step_05_sync_paper_outputs.py
        echo "[Snakemake] 전체 파이프라인 완료"
        """

