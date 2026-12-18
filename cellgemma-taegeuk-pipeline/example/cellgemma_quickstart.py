# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["mlx-lm>=0.32.2", "numpy"]
# ///
# 태극 엔진 × CellGemma 퀵스타트 예제 
#
# 흐름: [1] 태극 엔진으로 약물 후보 채점 → [2] 상위 후보 선별(퍼널) →
#       [3] CellGemma Stage 1(LLM)로 유전자 반응 생성 → [4] Stage 2 디코더로 발현 복원.
#
# 요건:
#   1) 엔진 빌드: cd taegeuk-bio-engine && RUSTC_WRAPPER= cargo build --release
#      (또는 레포 루트에서 ./run.sh smoke)
#   2) 모델 링크: model/cellgemma-e4b (레포 루트 기준)
#   3) 실행: cd cellgemma-taegeuk-pipeline && env -u PYTHONPATH uv run example/cellgemma_quickstart.py
#
# 소요: 모델 로드 ~30초 + 생성 약 30초. LLM은 확률적(temp 0.7)이라 실행마다 유전자 목록이
#       조금씩 다르다 — 정밀 비교는 본 파이프라인(step_03~05)의 전수 스캔을 사용.

import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))            # cellgemma-taegeuk-pipeline/ (공용 모듈)
sys.path.insert(0, str(HERE.parent.parent / "taegeuk-bio-engine" / "python"))  # taegeuk_bio

import pipeline_paths as P

# ── 예제 입력: 약물 이름과 SMILES (원하는 후보로 자유롭게 교체) ──
DRUGS = {
    "Aspirin":   "CC(=O)Oc1ccccc1C(=O)O",
    "Caffeine":  "CN1C=NC2=C1C(=O)N(C)C(=O)N2C",
    "Ibuprofen": "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
    "Carbazole": "c1ccc2c(c1)[nH]c1ccccc12",
    "Nicotine":  "CN1CCC[C@H]1c1cccnc1",
    "Metformin": "CN(C)C(=N)N=C(N)N",
}
CONC = 1.0        # 농도 (uM)
TOP_K = 2         # 태극 퍼널로 CellGemma에 넘길 후보 수
MAX_TOKENS = 512  # Stage 1 생성 길이

INSTR = ("Examine how the single-cell sample, captured in 'Source:', responds"
         " transcriptionally to the perturbation under the stated experimental"
         " conditions. You are given the dataset-wide average prediction in 'Mean"
         " Global prediction:' and you need to predict the residual from that mean"
         " to the true final expression.")


def dense_text(genes, expr, top=1000):
    """발현 벡터 → 발현 상위 top개 유전자 나열 (공식 프롬프트 형식)."""
    import numpy as np
    order = np.argsort(-expr)
    return " ".join(genes[i] for i in order[:top] if expr[i] > 0)


def main():
    # ── [1] 태극 엔진 채점: SMILES → fitness(청정도)·effect(경보 tristate) ──
    print("=" * 62)
    print("[1] 태극 엔진 채점 (72트릿 인코딩, LLM 불필요 — ms급)")
    print("=" * 62)
    from taegeuk_bio import TaegeukEngine
    eng = TaegeukEngine()
    names = list(DRUGS)
    fit, eff = eng.score_batch([DRUGS[n] for n in names])
    for n, f, e in zip(names, fit, eff):
        print(f"  {n:10s}  fitness={f:5d}   effect={e:4d}")

    # ── [2] 태극 퍼널: effect 상위 TOP_K만 CellGemma에 넘긴다 (비용 절감 지점) ──
    ranked = sorted(zip(names, eff), key=lambda kv: -kv[1])[:TOP_K]
    print(f"\n[2] 태극 퍼널 → CellGemma 평가 대상 {TOP_K}종: {[n for n, _ in ranked]}")

    # ── [3] CellGemma Stage 1: LLM이 유전자 반응(+상향/−하향 목록)을 생성 ──
    print("\n[3] CellGemma Stage 1 로드 중… (최초 ~30초)")
    from mlx_lm import load
    from mlx_lm.generate import batch_generate
    from mlx_lm.sample_utils import make_sampler
    llm_dir = P.model_dir
    print(f"    {llm_dir.name}")
    model, tok = load(str(llm_dir))
    sampler = make_sampler(temp=0.7)

    from step_04_expression_decoder import (
        load_decoder, load_control_cell, build_baseline, parse_genes_first, reconstruct,
    )
    dec, md, _ = load_decoder("tahoe")
    genes, ctrl = load_control_cell("tahoe", 0)   # 공식 대조셀 0번 (A549 계열)
    baseline = build_baseline(genes, ctrl, md)
    g2i = {g: i for i, g in enumerate(genes)}

    prompts = []
    for name, _ in ranked:
        dd = f"Drug name: {name}\nDrug SMILES: {DRUGS[name]}\nConcentration: {CONC:g} uM"
        p = (f"{INSTR}\n\n{dd}\n\nSource: {dense_text(genes, ctrl)}\n\n"
             f"Mean Global prediction: {dense_text(genes, baseline)}\nTarget: ")
        prompts.append(tok.encode(f"<bos><|turn>user\n{p}<turn|>\n<|turn>model\n"))
    t0 = time.time()
    out = batch_generate(model, tok, prompts=prompts, max_tokens=MAX_TOKENS,
                         sampler=sampler, verbose=False)
    print(f"    {len(ranked)}콜 {time.time()-t0:.1f}s 완료")

    # ── [4] Stage 2 디코더: 생성 텍스트 → 발현 LFC 복원 → 상향/하향 유전자 ──
    for (name, _), text in zip(ranked, out.texts):
        up, down = parse_genes_first(text, set(genes))
        _, lfc = reconstruct(up, down, g2i, baseline, ctrl, dec)
        order = np.argsort(-lfc)
        top_up = [(genes[i], lfc[i]) for i in order[:8] if lfc[i] > 0]
        top_dn = [(genes[i], lfc[i]) for i in order[::-1][:8] if lfc[i] < 0]
        print("\n" + "=" * 62)
        print(f"[4] {name} — 예측 발현 변화 (Stage 2 복원, up {len(up)}·down {len(down)})")
        print("  상향 TOP:")
        for g, v in top_up:
            print(f"    {g:12s} log2FC {v:+.3f}")
        print("  하향 TOP:")
        for g, v in top_dn:
            print(f"    {g:12s} log2FC {v:+.3f}")
    print("\n완료 — 정밀 비교는 ./run.sh step 3 (전수 스캔)과 step 4~5 (분석)를 사용.")


if __name__ == "__main__":
    import numpy as np  
    main()