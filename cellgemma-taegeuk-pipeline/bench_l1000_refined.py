# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["numpy", "pandas", "pyarrow", "h5py", "scipy", "rdkit"]
# ///
# L1000 후속 정밀화 — 3가지 정렬 실험 (사용자 승인 항목 l1000c):
#  (1) GT 정의 정렬: 부호화 강도 → '상위 500 유전자 랭킹 집합 기반' + 부호 무시 |z| 기반 비교
#  (2) 시간 분리: pert_itime 3h/6h/24h 각각
#  (3) 공통 약물 전이: Tahoe∩L1000 공통 약물 한정 → Tahoe w vs L1000 w 비교
# 각 조건에서 세포주별 Spearman(effect vs GT) 평균 보고.
#
# 산출물: output/l1000_refined.json (원본은 L1000 볼륨 저장 — 외부 볼륨 오염 방지로 repo output으로)

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import h5py
from scipy.stats import spearmanr
from rdkit import Chem, RDLogger

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline_paths as P

RDLogger.DisableLog("rdApp.*")
L = P.l1000_dir
CK = P.cache_dir
ENGINE = str(P.engine_bin)

have = pd.read_parquet(L / "l1000_scored.parquet")
w_opt = np.load(L / "l1000_opt_w.npy")


def canon(s):
    m = Chem.MolFromSmiles(s)
    return Chem.MolToSmiles(m) if m else None


have["canon"] = [canon(s) for s in have.smi]
w_nt = np.zeros(60, dtype=np.int64)
for line in (CK / "_w_no_toxic.tsv").read_text().splitlines()[1:]:
    i, on, off, ad = line.split("\t")
    if int(i) < 60:
        w_nt[int(i)] = int(on) - int(off) + int(ad)
have = have[have.canon.notna()].copy()
uni = sorted(have.canon.unique())
print(f"서명 {len(have)} · 약물 {len(uni)}", flush=True)

# /tmp 브리지 자체 생성 (2차 세션 파일 소실 — trits 결정론으로 동일 좌표계 재현)
tmp_smi = Path("/tmp/l1000_canon.smi")
tmp_trits = Path("/tmp/l1000_canon.smi.trits")
tmp_smi.write_text("\n".join(uni) + "\n")
subprocess.run([ENGINE, "--score-smiles", str(tmp_smi), "--dump-trits", "--center-encoding", "2"],
               capture_output=True, text=True, check=True)
tr = np.array([[1 if ch == "+" else -1 if ch == "-" else 0 for ch in ln]
               for ln in tmp_trits.read_text().splitlines()], dtype=np.int64)
tr_of = dict(zip(uni, tr))
have = have[have.canon.isin(tr_of)].copy()
pains = np.array([tr_of[c][60] == -1 for c in have.canon])
toxic = np.array([tr_of[c][61] == -1 for c in have.canon])
flags_neg = pains | toxic
trits60 = np.stack([tr_of[c][:60] for c in have.canon])
GT = have["GT"].values
itime = have["pert_itime"].astype(str)

def evalw(w, mask=None, gt=None):
    m = np.ones(len(have), dtype=bool) if mask is None else mask
    gtv = GT if gt is None else gt
    arm = trits60[m] @ w
    eff = np.where(flags_neg[m], -arm, 0)
    per = []
    cells = have.cell_iname.values[m]
    for cell in np.unique(cells):
        mm = cells == cell
        if mm.sum() < 30 or len(np.unique(eff[mm])) < 3:
            continue
        r = spearmanr(eff[mm], gtv[m][mm])[0]
        if not np.isnan(r):
            per.append((cell, int(mm.sum()), float(r)))
    mean_r = float(np.mean([x[2] for x in per])) if per else float("nan")
    return mean_r, per

out = {}
# (1) GT 정의: 부호화 강도(기존) vs |z| 랭킹 강도(방향 무시) vs 상위500 평균 z
with h5py.File(L / "level5_beta_trt_cp_n720216x12328.gctx", "r") as f:
    mat = f["0/DATA/0/matrix"]
    rows = np.asarray(have.row_pos, dtype=np.int64)
    gt_abs = np.empty(len(rows)); gt_rank = np.empty(len(rows))
    CH = 2048
    for s in range(0, len(rows), CH):
        cidx = rows[s:s+CH]
        uniq, inv = np.unique(np.sort(cidx), return_inverse=True)
        block = mat[uniq, :][inv]
        k = 500
        idx_top = np.argpartition(-np.abs(block), k, axis=1)[:, :k]
        vals = np.take_along_axis(block, idx_top, axis=1)
        gt_abs[s:s+CH] = np.abs(vals).sum(axis=1) / k          # 방향 무시 강도
        gt_rank[s:s+CH] = np.mean(vals) / (np.abs(vals).mean() + 1e-9)  # 방향성 비율(−1~1)
for name, gtv in [("signed_top500", GT), ("abs_top500", gt_abs), ("direction_ratio", gt_rank)]:
    m, per = evalw(w_opt, gt=gtv)
    out[f"gt_{name}"] = {"l1000_w_mean": round(m, 4), "per_cell": [(c, n, round(r, 3)) for c, n, r in per]}
    print(f"GT={name}: L1000w mean {m:+.4f}", flush=True)

# (2) 시간 분리 (l1000_w, signed GT)
for t in sorted(itime.unique()):
    m = (itime == t).values
    if m.sum() < 100:
        continue
    mr, per = evalw(w_opt, mask=m)
    out[f"time_{t}"] = {"n": int(m.sum()), "mean": round(mr, 4),
                        "per_cell": [(c, n, round(r, 3)) for c, n, r in per]}
    print(f"itime={t}: n={int(m.sum())} mean {mr:+.4f}", flush=True)

# (3) 공통 약물 한정: Tahoe↔L1000 교집합 서명
bridge_path = L / "_smiles_bridge.json"
if bridge_path.exists():
    bridge = json.load(open(bridge_path))
    have["canon_l1000"] = [canon(s) for s in have.smi]
    mcommon = have.canon_l1000.isin(set(bridge["l1000_canon"].keys())).values
    if mcommon.sum() >= 100:
        mr_t, per_t = evalw(w_nt, mask=mcommon)
        mr_l, per_l = evalw(w_opt, mask=mcommon)
        out["common54_tahoe_w"] = {"n": int(mcommon.sum()), "mean": round(mr_t, 4),
                                   "per_cell": [(c, n, round(r, 3)) for c, n, r in per_t]}
        out["common54_l1000_w"] = {"n": int(mcommon.sum()), "mean": round(mr_l, 4),
                                   "per_cell": [(c, n, round(r, 3)) for c, n, r in per_l]}
        print(f"공통약물(n={int(mcommon.sum())}): Tahoe w {mr_t:+.4f} vs L1000 w {mr_l:+.4f}", flush=True)
    else:
        out["common54"] = f"서명 부족: {int(mcommon.sum())}"
        print(f"공통약물 서명 부족: {int(mcommon.sum())}", flush=True)
else:
    out["common54"] = "브리지 파일 부재 (_smiles_bridge.json)"
    print(out["common54"], flush=True)

json.dump(out, open(P.ROOT / "output" / "l1000_refined.json", "w"), indent=1, ensure_ascii=False)
print("저장: output/l1000_refined.json")
