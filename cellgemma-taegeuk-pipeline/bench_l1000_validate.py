# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["pandas", "numpy", "h5py", "pyarrow", "scipy"]
# ///
# L1000 검증 — Tahoe와 독립 플랫폼에서 태극 effect_score 재검증.
# 절차: gold 인덱스(12세포주·3,422서명) → compoundinfo SMILES 매핑 → 엔진 태극 점수 →
#        L1000 GT(서명 rank 점수를 유전자 벡터로)와 Spearman.
# GT 정의: level5 행 = Z-score 벡터(12,328 유전자). GT 효과 = 전유전자 |z| 상위 500 유전자의
#          signed 평균(sum sign·|z| / 500 — 방향 포함) = "서명 강도·방향".
# 태극 비교: 태극 effect_score(경보 −arm·drug_like +arm)는 '효과 방향·크기'를 예측한다.
#   세포주별 Spearman(태극, GT서명강도) — Tahoe 프로토콜과 동일한 세포주 내 랭킹 검증.

import json, os, subprocess, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import h5py
from scipy.stats import spearmanr

import pipeline_paths as P
ROOT = P.ROOT
L = P.l1000_dir

# 1) gold 인덱스
gold = pd.read_parquet(L / "l1000_gold_index.parquet")
print(f"gold 서명 {len(gold)} · 세포주 {gold.cell_iname.nunique()}", flush=True)

# 2) SMILES 매핑 (compoundinfo)
comp = pd.read_csv(L / "compoundinfo_beta.txt", sep="\t", low_memory=False)
comp["canonical_smiles"] = comp["canonical_smiles"].astype(str).replace('"\""', "")
smi_of = (comp.dropna(subset=["canonical_smiles"])
          .drop_duplicates("pert_id").set_index("pert_id")["canonical_smiles"].to_dict())
gold["smi"] = gold["pert_id"].map(smi_of)
have = gold[gold.smi.notna() & (gold.smi != '""') & (gold.smi != "nan")].copy()
print(f"SMILES 매핑 성공: {len(have)}/{len(gold)} 서명 · 약물 {have.pert_id.nunique()}", flush=True)

# 3) 엔진 태극 점수 (유니크 SMILES 1회 채점 — fitness+effect 채널)
uni = sorted(have.smi.unique())
tmp = Path("/tmp/l1000_uni.smi")
tmp.write_text("\n".join(uni) + "\n")
ENGINE = str(P.engine_bin)
ALERT = str(P.pkis2_dir / "zinc_alert_smiles.smi")
t0 = time.perf_counter()
r = subprocess.run([ENGINE, "--score-smiles", str(tmp), "--weight-variant", "centroid",
                    "--centroid-smiles", ALERT], capture_output=True, text=True, check=True)
print(f"엔진 채점 {len(uni)}종 {time.perf_counter()-t0:.1f}s", flush=True)
fit, eff = {}, {}
for line in r.stdout.splitlines()[1:]:
    c = line.split("\t")
    if len(c) >= 6:
        fit[c[0]] = int(c[4]); eff[c[0]] = int(c[5])
have["T_fit"] = have.smi.map(fit)
have["T_eff"] = have.smi.map(eff)

# 4) L1000 GT: h5py 행 선택 → 세포주별 GT 서명강도
os.chdir(str(L))
with h5py.File("level5_beta_trt_cp_n720216x12328.gctx", "r") as f:
    mat = f["0/DATA/0/matrix"]
    # 12,328 유전자 전체 대신 GT 서명강도는 행 내부 계산 — 청크로 처리
    rows = np.asarray(have.row_pos, dtype=np.int64)
    order = np.argsort(rows)
    gt_sig = np.empty(len(rows), dtype=np.float64)
    CH = 4096
    for s in range(0, len(rows), CH):
        idx_sorted = np.sort(rows[s:s+CH])
        block = mat[idx_sorted, :]  # fancy indexing
        # signed 강도: |z| 상위 500 유전자의 sum(sign(z)·|z|)/500 = sum(z^2 성분) 아님 →
        # 상위500 |z|의 부호화 평균
        zz = block
        k = 500
        part = np.partition(-np.abs(zz), k, axis=1)[:, :k]  # 음의 |z| k개
        top_abs = -part
        # 방향: 해당 위치의 z 부호 필요 → argsort로 인덱스 추적
        idx_top = np.argpartition(-np.abs(zz), k, axis=1)[:, :k]
        vals = np.take_along_axis(zz, idx_top, axis=1)
        gt_sig[s:s+CH] = (np.sign(vals) * top_abs).sum(axis=1) / k
    # 순서 복원
    gt_restored = np.empty_like(gt_sig)
    gt_restored[order] = gt_sig[np.argsort(np.argsort(rows))]  # 정렬 복원은 아래에서 재계산
# 안전: 단순하게 행 순서대로 다시 읽어 매핑 (행렬 fancy index는 비정렬 인덱스도 지원)
with h5py.File("level5_beta_trt_cp_n720216x12328.gctx", "r") as f:
    mat = f["0/DATA/0/matrix"]
    gt_sig = np.empty(len(rows), dtype=np.float64)
    CH = 2048
    for s in range(0, len(rows), CH):
        chunk_idx = rows[s:s+CH]
        block = mat[np.sort(chunk_idx), :]
        uniq, inv = np.unique(np.sort(chunk_idx), return_inverse=True)
        rowmap = {v: i for i, v in enumerate(uniq)}
        pos_in_block = np.array([rowmap[x] for x in chunk_idx])
        block = block[pos_in_block]
        k = 500
        idx_top = np.argpartition(-np.abs(block), k, axis=1)[:, :k]
        vals = np.take_along_axis(block, idx_top, axis=1)
        gt_sig[s:s+CH] = (np.sign(vals) * np.abs(vals)).sum(axis=1) / k
have["GT"] = gt_sig
have.to_parquet(L / "l1000_scored.parquet")
print("GT 서명강도 계산 완료", flush=True)

# 5) 세포주별 Spearman (태극 effect 축 vs GT) — Tahoe 프로토콜 동일
out = {"n_sig": len(have), "per_cell": {}}
for cell, g in have.groupby("cell_iname"):
    if len(g) < 20:
        continue
    r_eff = float(spearmanr(g["T_eff"], g["GT"])[0])
    r_fit = float(spearmanr(g["T_fit"], g["GT"])[0])
    out["per_cell"][cell] = {"n": len(g), "rho_effect": round(r_eff, 4), "rho_fitness": round(r_fit, 4)}
    print(f"{cell}: n={len(g)} · 태극effect ρ {r_eff:+.3f} · fitness ρ {r_fit:+.3f}", flush=True)
pos = [v for v in out["per_cell"].values()]
out["effect_pos"] = f"{sum(1 for v in pos if v['rho_effect'] > 0)}/{len(pos)}"
out["fitness_pos"] = f"{sum(1 for v in pos if v['rho_fitness'] > 0)}/{len(pos)}"
# 풀
out["pooled_effect"] = round(float(spearmanr(have["T_eff"], have["GT"])[0]), 4)
out["pooled_fitness"] = round(float(spearmanr(have["T_fit"], have["GT"])[0]), 4)
# H596 별도 표기
h5 = have[have.cell_iname == "NCIH596"]
if len(h5) >= 20:
    out["H596"] = {"n": len(h5), "rho_effect": round(float(spearmanr(h5["T_eff"], h5["GT"])[0]), 4),
                   "rho_fitness": round(float(spearmanr(h5["T_fit"], h5["GT"])[0]), 4)}
json.dump(out, open(L / "l1000_validation.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps({k: v for k, v in out.items() if k != "per_cell"}, indent=1, ensure_ascii=False))
