# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["pandas", "pyarrow"]
# ///
# H596 n=46 원인 확정: de_index(스캔 근거) vs gt_cache 조건 수 비교

import pandas as pd
import pipeline_paths as P
C = str(P.cache_dir / "gt_cache")
idx = pd.read_parquet(f"{C}/de_index.parquet")
gt = pd.read_parquet(f"{C}/gt_cache/conditions.parquet")
i596 = idx[idx.cell == "NCI-H596"]
g596 = gt[gt.cell == "NCI-H596"]
print("de_index H596 고유 (drug,conc):", i596.groupby(["drug", "conc"]).ngroups)
print("gt_cache H596 고유 (drug,conc):", g596.groupby(["drug", "conc"]).ngroups)
# 다른 세포주와 비교 (H596만 그런가)
for c in ["A549", "HT-29", "NCI-H23"]:
    di = idx[idx.cell == c].groupby(["drug", "conc"]).ngroups
    gc = gt[gt.cell == c].groupby(["drug", "conc"]).ngroups
    print(f"{c}: de_index {di} vs gt_cache {gc}")
# H596의 padj 유의 조건이 적은 이유: DE 테이블에서 H596 조건별 n_cells_trt 확인
print("\nH596 n_sig 분포:", g596.n_sig.describe().round(1).to_dict())
