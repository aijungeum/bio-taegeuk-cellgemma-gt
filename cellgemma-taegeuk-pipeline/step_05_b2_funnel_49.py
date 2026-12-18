# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["numpy", "pandas", "pyarrow", "scipy"]
# ///
# 2-5 B2(퍼널) — 태극 effect_score 상위 K% 압축이 CellGemma 조건부 정확도를 높이는지
# 49세포주(metrics_8cells decoder 캐시 전부)에서 재현. 논문 §3.5의 n=8 → n=49 확장.

import json, os, subprocess, sys
from pathlib import Path
import numpy as np
import pandas as pd

import pipeline_paths as P
ROOT = P.ROOT
CK = P.cache_dir                  
DEC = P.decoder_dir                # decoder_cells — output/cache
sys.path.insert(0, str(P.ROOT / "cellgemma-taegeuk-pipeline"))

# 태극 effect_score (decode_cells와 동일 경로: no_toxic 팔 + C9 tristate — 엔진 호출 없음, 캐시 trits/w_ts 사용)
smi_file = CK / "_all_drugs.smiles"
tr = np.array([[1 if ch == "+" else -1 if ch == "-" else 0 for ch in ln]
               for ln in (smi_file.with_suffix(smi_file.suffix + ".trits")).read_text().splitlines()],
              dtype=np.int64)
w_nt = np.zeros(60, dtype=np.int64)
for line in (CK / "_w_no_toxic.tsv").read_text().splitlines()[1:]:
    i, on, off, ad = line.split("\t")
    if int(i) < 60:
        w_nt[int(i)] = int(on) - int(off) + int(ad)
smis = [l.strip() for l in smi_file.read_text().splitlines()]
pains = tr[:, 60] == -1; toxic = tr[:, 61] == -1
eff_score = dict(zip(smis, np.where(pains | toxic, -(tr[:, :60] @ w_nt), 0).tolist()))

dm = pd.read_parquet(P.tahoe_dir / "metadata/drug_metadata.parquet").set_index("drug")
smi_of = {d: (str(s) if isinstance(s, str) else None) for d, s in dm["canonical_smiles"].items()}
gt = pd.read_parquet(P.gt_cache_dir / "conditions.parquet")
gt["smi"] = gt["drug"].map(smi_of)
gt = gt[gt.smi.isin(eff_score)]
gt["T"] = gt["smi"].map(eff_score)
eff_cell = gt.groupby(["cell", "drug", "conc"]).effect.mean().to_dict()

md_up = {k.upper(): float(v) for k, v in json.load(open(P.cellgemma_resource("decoders/tahoe/mean_delta_global.json"))).items()}
panel = set(sorted(md_up, key=lambda g2: -abs(md_up.get(g2, 0.0)))[:200])

import os
os.chdir(P.ROOT)  # decoder 경로 접근용 — 이관 후에는 chdir 불필요
cells = sorted(f.stem for f in (CK / "cells_scan").glob("*.jsonl")
               if sum(1 for _ in open(f)) >= 1130)
print(f"대상 세포주 {len(cells)}", flush=True)

rows = []  # (cell, drug, conc, T, CG, G)
for cell in cells:
    dec_raw = json.load(open(DEC / f"{cell}.json"))
    dec = {}
    for k_str, v in dec_raw.items():
        d0, c0 = k_str.rsplit("|", 1)
        try:
            dec[(d0, float(c0))] = v
        except ValueError:
            continue
    eff = {k: v for k, v in eff_cell.items() if k[0] == cell}
    for (d0, c0), v in dec.items():
        key = (cell, d0, float(c0))
        if key not in eff:
            continue
        smi = smi_of.get(d0)
        if smi is None or smi not in eff_score:
            continue
        cg = -float(np.mean([v["lfc"].get(g2, 0.0) for g2 in panel]))
        rows.append((cell, d0, float(c0), eff_score[smi], cg, eff[key]))

df = pd.DataFrame(rows, columns=["cell", "drug", "conc", "T", "CG", "G"])
for col in ("T", "CG", "G"):
    df[col] = pd.to_numeric(df[col], errors="coerce")
df = df.dropna(subset=["T", "CG", "G"]).reset_index(drop=True)
df["T"] = df["T"].astype(float); df["CG"] = df["CG"].astype(float); df["G"] = df["G"].astype(float)
print(f"조건 {len(df)} · dtype T={df['T'].dtype} CG={df['CG'].dtype} G={df['G'].dtype}", flush=True)
df.to_parquet(CK / "_b2_rows.parquet")
str_G = df["G"].apply(lambda x: isinstance(x, str)).sum()
print(f"G 문자열 로우: {int(str_G)} · cell 타입: {df['cell'].map(type).value_counts().to_dict()}", flush=True)

from scipy.stats import spearmanr
def rho(a, b):
    return float(spearmanr(a, b)[0]) if len(a) >= 10 else np.nan

out = {"n_cells": len(cells), "n_conditions": len(df), "Ks": {}}
G10_thr = df.groupby("cell")["G"].quantile(0.90)  # 세포주 내 GT 상위 10% 경계
df["G_top10"] = [g >= G10_thr[c] for c, g in zip(df.cell, df.G)]
for K in (0.05, 0.10, 0.25, 0.50, 1.00):
    rec, inner, n_inner = [], [], 0
    for cell, g in df.groupby("cell"):
        thr = g["T"].quantile(1 - K)
        sel = g[g["T"] >= thr]
        rec.append(float(sel.G_top10.mean()))
        inner.append(rho(sel.CG, sel.G))
        n_inner += len(sel)
    out["Ks"][str(K)] = {
        "recall_top10_mean": round(float(np.nanmean(rec)), 4),
        "inner_cg_rho_mean": round(float(np.nanmean(inner)), 4),
        "inner_cg_rho_sd": round(float(np.nanstd(inner, ddof=1)), 4),
        "inner_n_mean": round(n_inner / len(cells), 1),
        "full_cg_rho": round(rho(df.CG, df.G), 4),
    }
    print(f"K={K:.2f}: 재현율 {out['Ks'][str(K)]['recall_top10_mean']} · "
          f"내부 CG ρ {out['Ks'][str(K)]['inner_cg_rho_mean']} (SD {out['Ks'][str(K)]['inner_cg_rho_sd']})", flush=True)

# 통계: 내부 ρ 개선 유의성 (K=10 vs 전체, 세포주별 paired)
sel10 = []
full = []
for cell, g in df.groupby("cell"):
    thr = g["T"].quantile(0.9)
    sel = g[g["T"] >= thr]
    sel10.append(rho(sel.CG, sel.G)); full.append(rho(g.CG, g.G))
from scipy.stats import wilcoxon
w = wilcoxon(sel10, full)
out["wilcoxon_p_K10_vs_full"] = float(w.pvalue)
out["n_cells_inner_pos_K10"] = int(sum(1 for x in sel10 if x > 0))
json.dump(out, open(P.ROOT / "output" / "b2_funnel_49cells.json", "w"), indent=1, ensure_ascii=False)
print("세포주별 내부ρ>0 (K=10%):", out["n_cells_inner_pos_K10"], "/", len(cells),
      "· Wilcoxon p =", out["wilcoxon_p_K10_vs_full"])
