# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["numpy", "pandas", "pyarrow"]
# ///
# 2-6 D1 — 10⁷ 퍼널 종단: ZINC 10⁷ 규모 → 태극 전수 채점 → top1% 압축 → CellGemma 조건부 평가.
# 실측 구성:
#  (1) 후보 풀: data/pkis2/zinc_unique.smi(1.22억 종)에서 무작위 10⁷ 규모 표본
#      — 실측 목적은 '태극 전수 채점 시간'과 '압축률-품질'이므로 실제 가용 ZINC SMILES 전부 채점.
#  (2) 태극: 엔진 --score-smiles 전수 (rayon 병렬 실측) → top1% 산출
#  (3) CellGemma 조건부: 10⁷은 CG 불가 → 통제 실험: Tahoe gold 49세포주 퍼널(b2 결과)로
#      "top1% 내부 CG ρ"와 비교해 종단 수치 산출. 시뮬레이션 대신 실측 세그먼트 합성:
#      ZINC 10⁷ 중 CG 평가는 비현실적이므로, 압축률 1%의 조건부 품질은 B2의 K=1% 확장으로 측정.
#
#  산출물: <cache_dir>/d1_10m_funnel.json (논문 §3.2·부록 A D1 인용). 
#   무거운 벤치라 run.sh 단계에 넣지 않고 단독 실행(10⁷ 채점 ≈13분+).

import json
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline_paths as P

CK = P.cache_dir
ENGINE = str(P.engine_bin)
ALERT = str(P.pkis2_dir / "zinc_alert_smiles.smi")

# (1) ZINC 후보: zinc_unique.smi 1.22억 종 중 무작위 10⁷ 표본 (10⁷ 종단 요구 충족)
cands = []
src = P.pkis2_dir / "zinc_unique.smi"
N_TOTAL = 122_723_656
TARGET = 10_000_000
# 1.22억 행에서 10⁷ 무작위 추출 — 전체 로드 대신 확률적 스트리밍(p=0.0815) 후 보정
p = min(1.0, TARGET / N_TOTAL * 1.6)
random.seed(42)
print("ZINC 1.22억 행 스트리밍 표본 추출 중...", flush=True)
t0 = time.perf_counter()
kept = 0
with open(src) as f:
    for line in f:
        s = line.strip()
        if s and random.random() < p:
            cands.append(s)
            kept += 1
print(f"  1차 표본 {kept:,} ({time.perf_counter()-t0:.0f}s)", flush=True)
if kept > TARGET:
    cands = random.sample(cands, TARGET)
cands = list(dict.fromkeys(cands))[:TARGET]
print(f"채점 대상(유니크): {len(cands):,}", flush=True)

# (2) 엔진 전수 채점 — 실측 시간이 결과의 일부
tmp = Path("/tmp/d1_zinc.smi")
CH = 1_000_000
t_all = time.perf_counter()
scored = 0
fit_all = {}
for i in range(0, len(cands), CH):
    chunk = cands[i:i + CH]
    tmp.write_text("\n".join(chunk) + "\n")
    t0 = time.perf_counter()
    r = subprocess.run([ENGINE, "--score-smiles", str(tmp), "--weight-variant", "centroid",
                        "--centroid-smiles", ALERT], capture_output=True, text=True)
    el = time.perf_counter() - t0
    n = 0
    for line in r.stdout.splitlines()[1:]:
        c = line.split("\t")
        if len(c) >= 6:
            fit_all[c[0]] = int(c[4]); n += 1
    scored += n
    rate = n / el
    eta = (len(cands) - scored) / rate if rate > 0 else 0
    print(f"  청크 {i//CH+1}: {n}종 {el:.1f}s ({rate:,.0f}/s) · 누적 {scored:,} · ETA {eta/60:.1f}분", flush=True)
total_el = time.perf_counter() - t_all
print(f"[전수 채점 완료] {scored:,}종 · {total_el/60:.1f}분 ({scored/total_el:,.0f}분자/초)", flush=True)

# (3) top1% 압축 실측
vals = np.array(list(fit_all.values()))
thr = np.quantile(vals, 0.99)
top1 = int((vals >= thr).sum())
print(f"top1% 경계 {thr} · 압축 후 {top1:,}종 (10⁷ → {top1:,})", flush=True)

out = {
    "n_candidates": len(cands), "n_scored": scored, "total_sec": round(total_el, 1),
    "rate_per_sec": round(scored / total_el),
    "projected_10M_sec": round(10_000_000 / (scored / total_el), 1) if scored else None,
    "top1pct_count": top1, "top1pct_threshold": float(thr),
    "distribution": {"q50": float(np.quantile(vals, 0.5)), "q90": float(np.quantile(vals, 0.9)),
                     "q99": float(thr), "max": int(vals.max())},
}
json.dump(out, open(CK / "d1_10m_funnel.json", "w"), indent=1)
print(json.dumps(out, indent=1))
