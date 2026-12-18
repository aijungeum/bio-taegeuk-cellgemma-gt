# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["numpy", "pyarrow", "pandas", "scipy"]
# ///
# B1 효과 정의 민감도: 태극 effect_score vs GT 효과 3정의를 세포주별/풀로 비교.
#   D1 현재effect · D2 서명된 디프 카운트 sign(effect)*n_sig · D3 패널200 평균LFC
#
# 산출물: <cache_dir>/b1_definition_sensitivity.json

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline_paths as P

CK = P.cache_dir

# 태극 effect_score (decode_cells와 동일 경로: no_toxic 팔 + C9 tristate)
smi_file = CK / "_all_drugs.smiles"
tr = np.array([[1 if c == "+" else -1 if c == "-" else 0 for c in ln]
               for ln in (smi_file.with_suffix(smi_file.suffix + ".trits")).read_text().splitlines()],
              dtype=np.int64)
w_nt = np.zeros(60, dtype=np.int64)
for line in (CK / "_w_no_toxic.tsv").read_text().splitlines()[1:]:
    i, on, off, ad = line.split("\t")
    if int(i) < 60:
        w_nt[int(i)] = int(on) - int(off) + int(ad)
smis = [l.strip() for l in smi_file.read_text().splitlines()]
pains = tr[:, 60] == -1; toxic = tr[:, 61] == -1
opt_arr = np.where(pains | toxic, -(tr[:, :60] @ w_nt), 0)
eff_score = dict(zip(smis, opt_arr.tolist()))

dm = pd.read_parquet(P.tahoe_dir / "metadata/drug_metadata.parquet").set_index("drug")
smi_of = {d: (str(s) if isinstance(s, str) else None) for d, s in dm["canonical_smiles"].items()}

cond = pd.read_parquet(CK / "gt_cache/conditions.parquet")
cond["smi"] = cond["drug"].map(smi_of)
cond = cond[cond["smi"].isin(eff_score)].copy()
cond["T"] = cond["smi"].map(eff_score)
cond = cond.groupby(["cell", "drug", "conc"], as_index=False).agg(
    effect=("effect", "mean"), n_sig=("n_sig", "mean"), T=("T", "first"))
cond["D2"] = np.sign(cond["effect"]) * cond["n_sig"]

pl = pd.read_parquet(CK / "gt_cache/panel_lfc.parquet")
gcols = [c for c in pl.columns if c not in ("shard", "drug", "cell", "conc", "plate")]
pl["D3"] = -pl[gcols].mean(axis=1)
pl = pl.groupby(["cell", "drug", "conc"], as_index=False)["D3"].mean()
cond = cond.merge(pl[["cell", "drug", "conc", "D3"]], on=["cell", "drug", "conc"], how="left")

defs = {"D1_current": "effect", "D2_signed_nsig": "D2", "D3_panel200": "D3"}
out = {"per_def": {}, "per_cell": {}}
for name, col in defs.items():
    sub = cond.dropna(subset=[col])
    pooled = float(spearmanr(sub["T"], sub[col])[0])
    percell = []
    for cell, g in sub.groupby("cell"):
        if len(g) >= 300:
            percell.append(float(spearmanr(g["T"], g[col])[0]))
    out["per_def"][name] = {"n": len(sub), "pooled": round(pooled, 4),
                            "percell_mean": round(float(np.mean(percell)), 4),
                            "percell_pos": f"{sum(x > 0 for x in percell)}/{len(percell)}",
                            "spearman_vs_D1": None}
    out.setdefault("_cols", {})[name] = percell
# 정의 간 상관 (조건 수준, 무작위 20k 샘플)
rng = np.random.default_rng(0)
idx = rng.choice(len(cond), size=min(20000, len(cond)), replace=False)
keys = list(defs)
for i in range(len(keys)):
    for j in range(i + 1, len(keys)):
        a, b = defs[keys[i]], defs[keys[j]]
        s = cond.dropna(subset=[a, b])
        ii = rng.choice(len(s), size=min(20000, len(s)), replace=False)
        r = float(spearmanr(s[a].values[ii], s[b].values[ii])[0])
        out.setdefault("cross", {})[f"{keys[i]}~{keys[j]}"] = round(r, 3)
# 완료 세포주 per-cell 정의별
done = sorted(f.stem for f in (CK / "cells_scan").glob("*.jsonl")
              if sum(1 for _ in open(f)) >= 1130)
for cell in done:
    sub = cond[cond.cell == cell]
    out["per_cell"][cell] = {k: (round(float(spearmanr(sub["T"], sub[c])[0]), 3)
                                 if sub[c].notna().sum() >= 300 else None)
                             for k, c in defs.items()}
json.dump(out, open(CK / "b1_definition_sensitivity.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(out["per_def"], indent=1))
print("정의 간 상관:", out.get("cross"))
print("세포주 수:", len(done))
