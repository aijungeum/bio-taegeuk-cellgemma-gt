# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["pyarrow", "pandas", "numpy"]
# ///
# GT 캐시 빌드 병렬화 벤치: multiprocessing Pool(코어수)로 shard 분산 — 순차 497s 대비 실측.
# 출력은 순차판(gt_cache/conditions.parquet)과 동일 형식, 별도 파일(_conditions_par.parquet)로 검증.
#
#   벤치 산출은 <cache_dir>/_conditions_par.parquet에 기록 (순차판 gt_cache와 별개 파일).

import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline_paths as P

OUT = P.cache_dir
md = json.load(open(P.cellgemma_resource("decoders/tahoe/mean_delta_global.json")))
md_up = {k.upper(): float(v) for k, v in md.items()}
panel = sorted(md_up, key=lambda g: -abs(md_up.get(g, 0.0)))[:200]
panel_set = set(panel)


def shard_summary(args):
    i, f = args
    t = pq.read_table(f, columns=["gene_name", "log2FoldChange", "padj",
                                  "drug", "Cell_Name_Vevo", "concentration", "plate"])
    d = t.to_pandas()
    d = d.dropna(subset=["log2FoldChange"])
    key = ["drug", "Cell_Name_Vevo", "concentration", "plate"]
    sig = d[d.padj < 0.05].assign(al=lambda x: x.log2FoldChange.abs())
    g = sig.groupby(key).al.agg(["mean", "size"])
    rows = [{"shard": i, "drug": drug, "cell": cell, "conc": float(conc), "plate": plate,
             "effect": float(r["mean"]), "n_sig": int(r["size"])}
            for (drug, cell, conc, plate), r in g.iterrows()]
    p = d[d.gene_name.isin(panel_set)]
    prows = [{"shard": i, "drug": drug, "cell": cell, "conc": float(conc), "plate": plate,
              **{gn: float(grp.set_index("gene_name").log2FoldChange.get(gn, np.nan)) for gn in panel}}
             for (drug, cell, conc, plate), grp in p.groupby(key)]
    return rows, prows


if __name__ == "__main__":
    os.chdir(P.tahoe_dir)  # Tahoe 진입 후 상대 경로 (사용자 지시)
    de = Path("metadata/pseudobulk_differential_expression")
    shards = sorted(de.glob("train-*.parquet"))
    nproc = min(10, os.cpu_count() or 4)
    print(f"병렬 GT 캐시 빌드: {len(shards)} shard × Pool({nproc})", flush=True)
    t0 = time.perf_counter()
    cond_rows, panel_rows = [], []
    with Pool(nproc) as pool:
        for k, (rows, prows) in enumerate(pool.imap_unordered(shard_summary, enumerate(shards), chunksize=8)):
            cond_rows += rows
            panel_rows += prows
            if (k + 1) % 256 == 0:
                print(f"  {k+1}/{len(shards)} · {time.perf_counter()-t0:.0f}s", flush=True)
    dt = time.perf_counter() - t0
    pd.DataFrame(cond_rows).to_parquet(OUT / "_conditions_par.parquet")
    print(f"완료: {dt:.0f}s (순차 497s → {497/dt:.1f}배) · 조건 {len(cond_rows)}", flush=True)
    