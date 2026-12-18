# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["numpy", "pyarrow", "pandas", "scipy"]
# ///
# 49세포주 전수 분석 (sequential-plan 단계1 종결): 회귀·조직별·이상치·결합 효과.

import json, statistics
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import pipeline_paths as P
ROOT = P.ROOT
CK = P.ROOT / "output"           # output/ — 파이프라인 산출
ART = P.cache_dir            # output/cache — 참조(입력)
CS = P.scan_dir                    # cells_scan — config scan_dir
notes = [json.loads(l) for l in open(f"{CS}/percell_notes.jsonl") if l.strip()]
mx = json.load(open(f"{ART}/metrics_8cells.json"))
pc = mx["per_cell"]

out = {"n_cells": len(notes), "n_cells_metrics": len(pc)}
t = np.array([n["taegeuk"] for n in notes]); c = np.array([n["cellgemma"] for n in notes]); x = np.array([n["combined"] for n in notes])
ns = np.array([n["n"] for n in notes])

# 신뢰 가능 표본 (n>=300)
ok = ns >= 300
t_ok, c_ok, x_ok = t[ok], c[ok], x[ok]
out["taegeuk"] = {"pos": f"{int((t_ok>0).sum())}/{ok.sum()}", "mean": round(float(t_ok.mean()),4),
                  "median": round(float(np.median(t_ok)),4), "sd": round(float(t_ok.std(ddof=1)),4),
                  "min": round(float(t_ok.min()),4), "max": round(float(t_ok.max()),4)}
out["cellgemma"] = {"pos": f"{int((c_ok>0).sum())}/{ok.sum()}", "mean": round(float(c_ok.mean()),4),
                    "sd": round(float(c_ok.std(ddof=1)),4), "min": round(float(c_ok.min()),4), "max": round(float(c_ok.max()),4)}
out["combined"] = {"pos": f"{int((x_ok>0).sum())}/{ok.sum()}", "mean": round(float(x_ok.mean()),4)}
out["taegeuk_beats_cg"] = f"{int((t_ok>c_ok).sum())}/{ok.sum()}"
out["cross_spearman_taegeuk_cg"] = round(float(spearmanr(t_ok, c_ok)[0]), 3)
# 결합 단독 초과 세포주
out["combined_beats_both"] = int(((x_ok > t_ok) & (x_ok > c_ok)).sum())

# 조직별 (n>=300만)
df = pd.DataFrame([{"cell": n["cell"], "organ": n["organ"], "t": n["taegeuk"], "c": n["cellgemma"],
                    "x": n["combined"], "n": n["n"]} for n in notes])
df_ok = df[df.n >= 300]
agg = df_ok.groupby("organ").agg(cells=("cell", "count"), t_mean=("t", "mean"), t_min=("t", "min"),
                                 t_max=("t", "max"), c_mean=("c", "mean"), x_mean=("x", "mean")).round(3)
out["by_organ"] = agg.sort_values("t_mean", ascending=False).to_dict("index")

# 이상치/특이
out["flags"] = {n["cell"]: n["flags"] for n in notes if n["flags"]}
out["small_n"] = {n["cell"]: n["n"] for n in notes if n["n"] < 300}

# 풀 지표
out["pooled"] = mx["pooled"]

# 결합이 양쪽 단독보다 나은 세포주 목록
out["combined_wins_cells"] = sorted(df_ok[(df_ok.x > df_ok.t) & (df_ok.x > df_ok.c)]["cell"].tolist())

Path(CK / "cells_scan").mkdir(parents=True, exist_ok=True)
json.dump(out, open(CK / "cells_scan/scan49_analysis.json", "w"), indent=1, ensure_ascii=False)
# 논문 인용 요약 (output/scan49_summary.json — 헤드라인 수치만)
summary = {"n_cells": out["n_cells"], "n_cells_metrics": out["n_cells_metrics"],
           "taegeuk": out["taegeuk"], "cellgemma": out["cellgemma"],
           "combined": out["combined"], "taegeuk_beats_cg": out["taegeuk_beats_cg"],
           "pooled": out["pooled"]}
json.dump(summary, open(P.ROOT / "output" / "scan49_summary.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(out, indent=1, ensure_ascii=False))
