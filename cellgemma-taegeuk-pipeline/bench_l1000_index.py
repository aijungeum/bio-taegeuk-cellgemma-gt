# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["h5py", "numpy", "pandas", "pyarrow"]
# ///
# L1000 인덱스: siginfo(72만) → trt_cp·qc_pass·12교집합 세포주·NCS 제외·gold 표본 선택 →
# 행 인덱스 캐시. 이후 태극 점수와 비교는 이 캐시로 h5py 행 선택만.
#
# 산출물: <l1000_dir>/l1000_gold_index.parquet · l1000_index_summary.json — ⚠ L1000 볼륨(ADATA)에
#   기록되므로 재실행 시 원본 parquet(l1000_scored.parquet 체인)과 구분해 사용할 것.

import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

sys_path = Path(__file__).resolve().parent
import sys
sys.path.insert(0, str(sys_path))
import pipeline_paths as P

L = P.l1000_dir

si = pd.read_csv(L / "siginfo_beta.txt", sep="\t", low_memory=False)
print("siginfo 행:", len(si))
trt = si[(si.pert_type == "trt_cp") & (si.qc_pass == 1)]
print("trt_cp & qc_pass:", len(trt))

# 12교집합 세포주 (cellinfo 기준 표기: A549 등)
CELLS = ["A549", "AN3CA", "BT474", "HEC1A", "HS578T", "HT29", "J82", "LOVO",
         "NCIH1573", "NCIH596", "RKO", "SW480"]
sel = trt[trt.cell_iname.isin(CELLS)]
print("12세포주 trt_cp:", len(sel), "· 세포주별:", sel.cell_iname.value_counts().to_dict())
print("null/ncs 포함?", sel.is_null_sig.value_counts().to_dict(), sel.is_ncs_sig.value_counts().to_dict())
# NCS(비일관 서명) 제외 + ss_ngene>=50
sel = sel[(sel.is_ncs_sig == 0)]
print("NCS 제외 후:", len(sel))
gold = sel[sel.ss_ngene >= 50]
print("ss_ngene>=50:", len(gold))
# 유니크 pert_id 수
print("고유 pert_id:", gold.pert_id.nunique(), "· cmap_name:", gold.cmap_name.nunique())
# 행 인덱스 캐시 (COL id 순서와 결합)
with h5py.File(L / "level5_beta_trt_cp_n720216x12328.gctx", "r") as f:
    col_ids = f["0/META/COL/id"][:]
col_ids = [c.decode() for c in col_ids]
col_pos = {c: i for i, c in enumerate(col_ids)}
idx = gold.sig_id.map(col_pos)
missing = idx.isna().sum()
print("gctx COL에서 못 찾은 sig:", int(missing))
gold = gold[idx.notna()].copy()
gold["row_pos"] = idx[idx.notna()].astype(int)
out = {
    "n_total_sig": len(si), "n_trt_qc": len(trt), "n_12cells": len(sel),
    "n_gold_ss50": len(gold), "cells": gold.cell_iname.value_counts().to_dict(),
    "n_unique_pert": int(gold.pert_id.nunique()),
    "row_pos_minmax": [int(gold.row_pos.min()), int(gold.row_pos.max())],
}
gold[["sig_id", "row_pos", "cell_iname", "pert_id", "cmap_name", "pert_dose", "pert_itime", "ss_ngene",
      "distil_ids"]].to_parquet(L / "l1000_gold_index.parquet")
json.dump(out, open(L / "l1000_index_summary.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(out, indent=1, ensure_ascii=False))
