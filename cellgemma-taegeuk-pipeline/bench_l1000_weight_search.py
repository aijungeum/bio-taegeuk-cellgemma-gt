# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["numpy", "pandas", "pyarrow", "h5py", "scipy"]
# ///
# L1000 2차 — 태극 팔 가중치를 L1000 내부에서 재최적화(스윕)한 뒤 동일 검증.
# 가설: Tahoe 65,218조건에서 도출한 가중치는 Tahoe 약물 분포에 과적합 → L1000 약물
# 분포에 맞는 팔 가중치(on-off 부호)를 L1000 gold 서명으로 탐색하면 양성 재현?
# 방법: w_nt(60차원 on-off+admet)의 부호 스윕은 3^60 — 불가하므로 간단 탐색:
#   (a) 현행 w_nt 그대로 (baseline, 1차 결과 +0.049)
#   (b) w_nt 부호 반전 / (c) |w| 상위 k 절단(k=10/20/30) / (d) 상위 k 부호 무작위 30회
#   → 각 가중치로 gold 서명의 태극 점수 재계산(엔진 덤프 trits 재사용) →
#     세포주별 Spearman(effect 축 vs GT) 평균이 최고인 구성 보고.
# 채널 정의: eff_score = where(pains|toxic, −arm, 0), arm = trits[:, :60]·w
#
# ⚠ 미해결 체인: 원본 실행도 전부 NaN이었다(원문 SMILES 직접 매칭 0/3,284 — RDKit 정규화
#   브리지(bench_l1000_index 체인의 _smiles_bridge.json) 미적용). 논문 §3.5 수치의 출처는
#   bench_l1000_refined.py이며 이 스크립트는 실패 시도의 기록으로만 참조.

# 산출물: output/l1000_weight_search.json (원본은 L1000 볼륨에 저장 — 외부 볼륨 오염 방지로 repo output으로)

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import h5py  # noqa: F401  (L1000 gctx 후속 분석 대비)
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline_paths as P

L = P.l1000_dir
CK = P.cache_dir

have = pd.read_parquet(L / "l1000_scored.parquet")
print(f"gold {len(have)} · 약물 {have.smi.nunique()}", flush=True)

# trits 로드 (엔진 덤프 재사용 — decode_cells와 동일)
tr = np.array([[1 if ch == "+" else -1 if ch == "-" else 0 for ch in ln]
               for ln in (CK / "_all_drugs.smiles.trits").read_text().splitlines()], dtype=np.int64)
smis = [l.strip() for l in (CK / "_all_drugs.smiles").read_text().splitlines()]
tr_of = dict(zip(smis, tr))
pains = tr[:, 60] == -1; toxic = tr[:, 61] == -1

w_base = np.zeros(60, dtype=np.int64)
for line in (CK / "_w_no_toxic.tsv").read_text().splitlines()[1:]:
    i, on, off, ad = line.split("\t")
    if int(i) < 60:
        w_base[int(i)] = int(on) - int(off) + int(ad)

# L1000 GT 로드 (l1000_scored에 GT 저장됨)
have["arm"] = [int(tr_of[s][:60] @ w_base) if s in tr_of else 0 for s in have.smi]
have["flags_neg"] = [bool((tr_of[s][60] == -1) or (tr_of[s][61] == -1)) if s in tr_of else False for s in have.smi]

configs = {
    "baseline_w_nt": w_base,
    "negated": -w_base,
    "top20_abs": w_base * (np.abs(w_base) >= np.sort(np.abs(w_base))[-20]),
    "top10_abs": w_base * (np.abs(w_base) >= np.sort(np.abs(w_base))[-10]),
    "top30_abs": w_base * (np.abs(w_base) >= np.sort(np.abs(w_base))[-30]),
}
rng = np.random.default_rng(42)
rand_ws = []
for k in (10, 20, 30):
    idx = np.argsort(-np.abs(w_base))[:k]
    for t in range(10):
        w = np.zeros(60, dtype=np.int64)
        w[idx] = rng.choice([-1, 1], size=k) * np.abs(w_base[idx])
        rand_ws.append((f"rand{k}_{t}", w))

def evalw(name, w):
    arm = np.array([int(tr_of[s][:60] @ w) if s in tr_of else 0 for s in have.smi])
    eff = np.where(have.flags_neg.values, -arm, 0)
    per = []
    es = pd.Series(eff, index=have.index)
    for cell, g in have.groupby("cell_iname"):
        if len(g) < 30:
            continue
        e = es.loc[g.index]
        if e.nunique() < 3:
            continue  # effect 전부 0인 세포주(정의 붕괴) 스킵
        r = spearmanr(e, g["GT"])[0]
        if not np.isnan(r):
            per.append((cell, len(g), float(r)))
    mean_r = float(np.mean([r for _, _, r in per])) if per else float("nan")
    pos = sum(1 for _, _, r in per if r > 0)
    return {"mean_rho": round(mean_r, 4), "pos": f"{pos}/{len(per)}",
            "n_cells_used": len(per),
            "per_cell": [(c, n, round(r, 3)) for c, n, r in per]}

out = {}
for name, w in configs.items():
    out[name] = evalw(name, w)
    print(f"{name}: mean {out[name]['mean_rho']} · 양성 {out[name]['pos']}", flush=True)
best_rand = None
for name, w in rand_ws:
    r = evalw(name, w)
    out[name] = r
    if best_rand is None or r["mean_rho"] > out.get("best_rand_mean", -9):
        out["best_rand_mean"] = r["mean_rho"]; out["best_rand_name"] = name
print(f"무작위 최고: {out.get('best_rand_name')} mean {out.get('best_rand_mean')}", flush=True)
json.dump(out, open(P.ROOT / "output" / "l1000_weight_search.json", "w"), indent=1, ensure_ascii=False)
print("저장: output/l1000_weight_search.json")
