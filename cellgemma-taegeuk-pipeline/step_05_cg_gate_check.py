# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["numpy", "pandas", "pyarrow", "scipy"]
# ///
# CG 신뢰 게이트 가치 검증: 태극·CG 불일치가 실제 GT 오류와 연관성 검증 
# 정의: 세포주 내 조건별 태극 effect 랭킹(pct) vs CG 랭킹(pct)의 차이 = 불일치도.
# 검증: 불일치 상위 조건에서 CG ρ(전체)와 비교해 "불일치 제거 후 CG ρ"가 향상되는지 여부 
#  → 향상되면 게이트가 의미 있음(불일치 = CG 오류 신호). 안 나아지면 불일치는 CG 오류와 무관.

import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import pipeline_paths as P
ROOT = P.ROOT
CK = P.ROOT / "output" / "cache"
DEC = CK / "cells_scan/decoder_cells"

# B2 v2의 rows 재사용 (T·CG·G 이미 계산됨)
df = pd.read_parquet(CK / "_b2_rows.parquet")
print(f"조건 {len(df)} · 세포주 {df.cell.nunique()}", flush=True)

# 세포주 내 랭킹 pct
df["T_pct"] = df.groupby("cell")["T"].rank(pct=True)
df["CG_pct"] = df.groupby("cell")["CG"].rank(pct=True)
df["disagree"] = (df["T_pct"] - df["CG_pct"]).abs()

# 검증: 불일치 상위 30%를 제거하면 CG ρ가 개선되는가 (세포주별 paired)
res = {}
for cut in (0.0, 0.2, 0.3, 0.5):
    rhos, rhos_keep = [], []
    for cell, g in df.groupby("cell"):
        if len(g) < 100:
            continue
        keep = g[g.disagree <= g.disagree.quantile(1 - cut)] if cut > 0 else g
        r_all = spearmanr(g["CG"], g["G"])[0]
        r_keep = spearmanr(keep["CG"], keep["G"])[0]
        if not (np.isnan(r_all) or np.isnan(r_keep)):
            rhos.append(r_all); rhos_keep.append(r_keep)
    res[f"cut{cut}"] = {"cg_rho_mean_all": round(float(np.mean(rhos)), 4),
                        "cg_rho_mean_after": round(float(np.mean(rhos_keep)), 4),
                        "delta": round(float(np.mean(rhos_keep) - np.mean(rhos)), 4),
                        "improved": f"{sum(1 for a, b in zip(rhos, rhos_keep) if b > a)}/{len(rhos)}"}
    print(f"제거 {int(cut*100)}%: 전체 {res[f'cut{cut}']['cg_rho_mean_all']} → "
          f"유지 {res[f'cut{cut}']['cg_rho_mean_after']} (Δ {res[f'cut{cut}']['delta']}) · "
          f"개선 {res[f'cut{cut}']['improved']}", flush=True)

# 반대 방향: 불일치 상위에서 CG가 특히 틀리는가 — 불일치 상위 30% 내부 CG ρ vs 하위 70% 내부 CG ρ
hi, lo = [], []
for cell, g in df.groupby("cell"):
    if len(g) < 100:
        continue
    thr = g.disagree.quantile(0.7)
    hi_g = g[g.disagree > thr]; lo_g = g[g.disagree <= thr]
    r_h = spearmanr(hi_g["CG"], hi_g["G"])[0] if len(hi_g) >= 50 else np.nan
    r_l = spearmanr(lo_g["CG"], lo_g["G"])[0]
    if not (np.isnan(r_h) or np.isnan(r_l)):
        hi.append(r_h); lo.append(r_l)
res["hi_disagree_cg_rho"] = round(float(np.mean(hi)), 4)
res["lo_disagree_cg_rho"] = round(float(np.mean(lo)), 4)
print(f"불일치 상위30% 내부 CG ρ {res['hi_disagree_cg_rho']} vs 하위70% {res['lo_disagree_cg_rho']}", flush=True)

# 태극 vs CG: 불일치 상위 조건에서 어느 쪽이 GT에 가까운가
# → 불일치 상위에서 태극 ρ와 CG ρ 각각 계산 (전체 대비)
t_hi, c_hi, t_all_, c_all_ = [], [], [], []
for cell, g in df.groupby("cell"):
    if len(g) < 100:
        continue
    thr = g.disagree.quantile(0.7)
    hi_g = g[g.disagree > thr]
    t_all_.append(spearmanr(g["T"], g["G"])[0])
    c_all_.append(spearmanr(g["CG"], g["G"])[0])
    t_hi.append(spearmanr(hi_g["T"], hi_g["G"])[0])
    c_hi.append(spearmanr(hi_g["CG"], hi_g["G"])[0])
res["hi_disagree_taegeuk_rho"] = round(float(np.nanmean(t_hi)), 4)
res["hi_disagree_cellgemma_rho"] = round(float(np.nanmean(c_hi)), 4)
res["all_taegeuk_rho"] = round(float(np.nanmean(t_all_)), 4)
res["all_cellgemma_rho"] = round(float(np.nanmean(c_all_)), 4)
print(f"불일치 상위에서: 태극 ρ {res['hi_disagree_taegeuk_rho']} (전체 {res['all_taegeuk_rho']}) · "
      f"CG ρ {res['hi_disagree_cellgemma_rho']} (전체 {res['all_cellgemma_rho']})", flush=True)

# 논문 §7 인용 경로(output/cg_gate_analysis.json)에 저장 — 읽기는 cache의 _b2_rows 사용
json.dump(res, open(P.ROOT / "output" / "cg_gate_analysis.json", "w"), indent=1, ensure_ascii=False)
print("저장: output/cg_gate_analysis.json")

