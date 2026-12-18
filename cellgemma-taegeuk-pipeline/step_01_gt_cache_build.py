# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["pyarrow", "pandas", "numpy"]
# ///
# GT 캐시 빌드: 1,026 shard 전수 읽기 → 조건별 (cell, drug, conc, plate) 요약 캐시.
#   요약: n_sig(padj<0.05), effect(유의 유전자 평균 |log2FC|), 패널200 LFC(tahoe |mean_delta| 상위).
#   산출물: <gt_cache>/{conditions.parquet, panel_lfc.parquet} — 최초 빌드 이후 모든 최적화는 캐시만 사용.
#   예상: shard당 ~3-5s → 1,026 shard ≈ 60-85분 (백그라운드).

import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline_paths as P

OUT = P.gt_cache_dir
OUT.mkdir(parents=True, exist_ok=True)

# 1회 빌드 후 건너뛰기 (강제 재빌드: FORCE_GT_BUILD=1)
if (OUT / "conditions.parquet").exists() and (OUT / "panel_lfc.parquet").exists() \
        and os.environ.get("FORCE_GT_BUILD", "") != "1":
    print(f"[건너뜀] GT 캐시 이미 존재: {OUT} (재빌드: FORCE_GT_BUILD=1)")
    sys.exit(0)

# 패널 200: tahoe |mean_delta_global| 상위 유전자 (기존 O4 패널과 동일 정의)
import json
md = json.load(open(P.cellgemma_resource("decoders/tahoe/mean_delta_global.json")))
md_up = {k.upper(): float(v) for k, v in md.items()}
panel = sorted(md_up, key=lambda g: -abs(md_up.get(g, 0.0)))[:200]
panel_set = set(panel)

os.chdir(P.tahoe_dir)  # Tahoe 진입 후 상대 경로 (사용자 지시)
de = Path("metadata/pseudobulk_differential_expression")
shards = sorted(de.glob("train-*.parquet"))
print("shard 수:", len(shards), flush=True)

cond_rows = []
panel_rows = []
t0 = time.perf_counter()
for i, f in enumerate(shards):
    try:
        t = pq.read_table(f, columns=["gene_name", "log2FoldChange", "padj",
                                      "drug", "Cell_Name_Vevo", "concentration", "plate"])
    except Exception as e:
        print(f"  shard {i} 읽기 실패: {e}", flush=True)
        continue
    d = t.to_pandas()
    d = d.dropna(subset=["log2FoldChange"])
    d = d[d.baseMean >= 10] if "baseMean" in d.columns else d
    key = ["drug", "Cell_Name_Vevo", "concentration", "plate"]
    sig = d[d.padj < 0.05]
    g = sig.assign(al=sig.log2FoldChange.abs()).groupby(key).al.agg(["mean", "size"])
    for (drug, cell, conc, plate), r in g.iterrows():
        cond_rows.append({"shard": i, "drug": drug, "cell": cell, "conc": float(conc),
                          "plate": plate, "effect": float(r["mean"]), "n_sig": int(r["size"])})
    # 패널 LFC
    p = d[d.gene_name.isin(panel_set)]
    for (drug, cell, conc, plate), grp in p.groupby(key):
        gl = grp.set_index("gene_name").log2FoldChange
        panel_rows.append({"shard": i, "drug": drug, "cell": cell, "conc": float(conc),
                           "plate": plate, **{gn: float(gl.get(gn, np.nan)) for gn in panel}})
    if i % 64 == 0:
        el = time.perf_counter() - t0
        eta = el / (i + 1) * (len(shards) - i - 1)
        print(f"  {i+1}/{len(shards)} · 경과 {el:.0f}s · ETA {eta:.0f}s · 조건 {len(cond_rows)}", flush=True)
        pd.DataFrame(cond_rows).to_parquet(OUT / "_conditions_wip.parquet")

pd.DataFrame(cond_rows).to_parquet(OUT / "conditions.parquet")
pdf = pd.DataFrame(panel_rows)
pdf.to_parquet(OUT / "panel_lfc.parquet")
print(f"완료: {time.perf_counter()-t0:.0f}s · 조건 {len(cond_rows)} · 패널행 {len(pdf)}", flush=True)
