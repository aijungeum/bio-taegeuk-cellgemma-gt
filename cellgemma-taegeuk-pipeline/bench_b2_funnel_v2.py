# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["numpy", "pandas", "pyarrow", "scipy"]
# ///
# B2 v2 — 복합 축 퍼널: fitness(청정도, 연속) + effect(방향) 조합으로 압축 축 재정의.
# 세 축 비교: (a) effect 단독 (b) fitness 단독 (c) fitness 내 effect 가산(사전 등록:
# composite = fitness_rank + effect_rank/2 — 데이터 없이 고정). 49세포주·decoder 캐시 전부.
# 논문 부록 A "B2 퍼널" 수치의 출처: effect_only 축 K10 내부 ρ vs 전체 ρ.
#
# 산출물: <cache_dir>/cells_scan/b2_funnel_v2_composite.json

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline_paths as P

CK = P.cache_dir
DEC = CK / "cells_scan/decoder_cells"

# 태극 fitness: centroid 채널 (엔진 재호출 없이 trits+가중치 재현 — decode_cells의 fitness와 동일)
ENGINE = str(P.engine_bin)
smi_file = CK / "_all_drugs.smiles"
subprocess_run = __import__("subprocess").run
subprocess_run([ENGINE, "--score-smiles", str(smi_file), "--dump-trits", "--center-encoding", "2"],
               capture_output=True, text=True, check=True)
subprocess_run([ENGINE, "--score-smiles", str(smi_file), "--weight-variant", "centroid",
                "--centroid-smiles", str(P.pkis2_dir / "zinc_alert_smiles.smi"),
                "--dump-weights", str(CK / "_w_centroid_b2.tsv")],
               capture_output=True, text=True, check=True)
tr = np.array([[1 if ch == "+" else -1 if ch == "-" else 0 for ch in ln]
               for ln in (smi_file.with_suffix(smi_file.suffix + ".trits")).read_text().splitlines()],
              dtype=np.int64)
w_c = np.zeros(60, dtype=np.int64)
for line in (CK / "_w_centroid_b2.tsv").read_text().splitlines()[1:]:
    i, on, off, ad = line.split("\t")
    if int(i) < 60:
        w_c[int(i)] = int(on) - int(off) + int(ad)
w_nt = np.zeros(60, dtype=np.int64)
for line in (CK / "_w_no_toxic.tsv").read_text().splitlines()[1:]:
    i, on, off, ad = line.split("\t")
    if int(i) < 60:
        w_nt[int(i)] = int(on) - int(off) + int(ad)
smis = [l.strip() for l in smi_file.read_text().splitlines()]
pains = tr[:, 60] == -1; toxic = tr[:, 61] == -1
fit_of = {s: int(tr[i, :60] @ w_c) for i, s in enumerate(smis)}
eff_of = {s: int(np.where(pains[i] | toxic[i], -(tr[i, :60] @ w_nt), 0)) for i, s in enumerate(smis)}

dm = pd.read_parquet(P.tahoe_dir / "metadata/drug_metadata.parquet").set_index("drug")
smi_of = {d: (str(s) if isinstance(s, str) else None) for d, s in dm["canonical_smiles"].items()}
gt = pd.read_parquet(CK / "gt_cache/conditions.parquet")
gt["smi"] = gt["drug"].map(smi_of)
gt = gt[gt.smi.isin(fit_of)]
gt["F"] = gt["smi"].map(fit_of)
gt["E"] = gt["smi"].map(eff_of)
eff_cell = gt.groupby(["cell", "drug", "conc"]).agg(effect=("effect", "mean")).to_dict()["effect"]
F_cell = gt.groupby(["cell", "drug", "conc"]).F.mean().to_dict()
E_cell = gt.groupby(["cell", "drug", "conc"]).E.mean().to_dict()

cells = sorted(f.stem for f in (CK / "cells_scan").glob("*.jsonl")
               if sum(1 for _ in open(f)) >= 1130)
md_up = {k.upper(): float(v) for k, v in json.load(open(P.cellgemma_resource("decoders/tahoe/mean_delta_global.json"))).items()}
panel_set = set(sorted(md_up, key=lambda g2: -abs(md_up.get(g2, 0.0)))[:200])
rows = []
for cell in cells:
    dec_raw = json.load(open(DEC / f"{cell}.json"))
    for k_str, v in dec_raw.items():
        d0, c0 = k_str.rsplit("|", 1)
        try:
            key = (cell, d0, float(c0))
        except ValueError:
            continue
        if key not in eff_cell:
            continue
        smi = smi_of.get(d0)
        if smi is None or smi not in fit_of:
            continue
        cg = -float(np.mean([v["lfc"].get(g2, 0.0) for g2 in panel_set]))
        rows.append((cell, d0, float(c0), F_cell[key], E_cell[key], cg, eff_cell[key]))
df = pd.DataFrame(rows, columns=["cell", "drug", "conc", "F", "E", "CG", "G"])
for col in ("F", "E", "CG", "G"):
    df[col] = pd.to_numeric(df[col], errors="coerce")
df = df.dropna(subset=["F", "E", "CG", "G"]).reset_index(drop=True)
print(f"조건 {len(df)} · 세포주 {df.cell.nunique()}", flush=True)

# 복합 축: 세포주 내 랭크 합산 (F 랭크 + E 랭크/2) — 사전 등록 고정 가중
def rank01(a):
    return pd.Series(a).rank(pct=True).values
df["composite"] = df.groupby("cell").apply(
    lambda g: pd.Series(rank01(g["F"].values) + 0.5 * rank01(g["E"].values), index=g.index)).values

axes = {"effect_only": "E", "fitness_only": "F", "composite": "composite"}
out = {"n_cells": int(df.cell.nunique()), "n_conditions": len(df), "axes": {}}
Ks = (0.05, 0.10, 0.25, 0.50, 1.00)
G10_thr = df.groupby("cell")["G"].quantile(0.90)
df["G_top10"] = [g >= G10_thr[c] for c, g in zip(df.cell, df.G)]
for name, col in axes.items():
    res = {}
    inners, recs = [], []
    for K in Ks:
        inners, recs = [], []
        for cell, g in df.groupby("cell"):
            thr = g[col].quantile(1 - K)
            sel = g[g[col] >= thr]
            if len(sel) >= 30 and sel[col].nunique() > 2:
                inners.append(spearmanr(sel["CG"], sel["G"])[0])
            if K <= 0.5:
                recs.append(float(sel["G_top10"].mean()))
        res[f"K{K}"] = {"inner_rho": round(float(np.nanmean(inners)), 4) if inners else None,
                        "recall": round(float(np.nanmean(recs)), 4) if recs else None,
                        "n_inner_mean": round(float(np.mean([len(g[g[col] >= g[col].quantile(1-K)]) for _, g in df.groupby('cell')])), 1)}
        if abs(K - 0.10) < 1e-9:
            sel10_rho = [x for x in inners if not np.isnan(x)]
    # paired 비교는 세포주별 매칭 필요 — 셀 단위로 sel10·full을 함께 계산
    pair = {}
    for cell, g in df.groupby("cell"):
        rr = spearmanr(g["CG"], g["G"])[0]
        if np.isnan(rr):
            continue
        thr = g[col].quantile(0.9)
        sel = g[g[col] >= thr]
        rr10 = spearmanr(sel["CG"], sel["G"])[0] if len(sel) >= 30 and sel[col].nunique() > 2 else np.nan
        pair[cell] = (rr10, rr)
    res["full_rho"] = round(float(np.nanmean([v[1] for v in pair.values()])), 4)
    x10 = [v[0] for v in pair.values() if not np.isnan(v[0])]
    xf = [pair[k][1] for k in pair if not np.isnan(pair[k][0])]
    res["wilcoxon_p_K10_vs_full"] = float(wilcoxon(x10, xf).pvalue) if len(x10) == len(xf) and len(x10) > 0 else None
    res["cells_inner_pos_K10"] = f"{sum(1 for x in x10 if x > 0)}/{len(x10)}"
    out["axes"][name] = res
    print(f"[{name}] K10 내부ρ {res['K0.1']['inner_rho']} vs 전체 {res['full_rho']} · "
          f"양성 {res['cells_inner_pos_K10']} · p={res['wilcoxon_p_K10_vs_full']:.4f}", flush=True)
json.dump(out, open(CK / "cells_scan/b2_funnel_v2_composite.json", "w"), indent=1, ensure_ascii=False)
print("저장: b2_funnel_v2_composite.json")
