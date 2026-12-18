# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["numpy", "pandas", "pyarrow", "scipy"]
# ///

# 2-3 B3 — DMSO null 검증 (순차계획 단계2).

# 질문: 약물 효과가 '없는' 셀들(DMSO_TF vehicle) 간 pseudobulk 차이(= 순수 음향/기술 분산)가
# 만드는 log2FC 분포 vs 실제 약물 조건의 |log2FC| 분포 — 태극 effect_score가 노이즈 위에서
# 우연히 양성이 되는지의 귀무 기준선 확립.
#
# 방법: obs에서 DMSO_TF 셀을 plate별·세포주별로 뽑아, 같은 plate·세포주 내
# (DMSO_A vs DMSO_B) 가상 쌍 차이를 원시 발현에서 계산하는 대신,
# Tahoe DE 테이블에는 DMSO_TF가 없으므로(실측 확인: shard에 없음) 하위 대안:
#   (a) 관측된 약물 조건의 |log2FC| 분포의 하위 꼬리(무효 농도 0.05uM의 저효과 조건)와
#   (b) DMSO 셀 수 대비 실제 측정된 조건 수 구조를 이용한 '무효 조건' 기준선.
#
# 실현 가능한 정밀 방법: n_sig=0(padj<0.05 유전자 없음)인 조건 = '측정상 효과 없음' 조건.
#   → 그 조건들의 |log2FC| 평균 분포 vs n_sig>0 조건 — 태극 점수가 n_sig=0 조건에서도
#   양성 상관을 보이면(해서는 안 됨) 위양성. 태극 점수 vs (n_sig=0) 조건의 GT effect 상관 확인.

import json, subprocess
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import pipeline_paths as P
ROOT = P.ROOT
CK = P.cache_dir                   # 읽기 앵커 — output/cache (gt_cache·_all_drugs·_w_no_toxic)

cond = pd.read_parquet(CK / "gt_cache/conditions.parquet")
print(f"GT 조건 {len(cond)} · n_sig=0 조건: {(cond.n_sig==0).sum()}", flush=True)

# 태극 effect_score (decode_cells와 동일 경로)
ENGINE = P.engine_bin              # config engine_bin 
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
pains = tr[:, 60] == -1
toxic = tr[:, 61] == -1
opt_arr = np.where(pains | toxic, -(tr[:, :60] @ w_nt), 0)
eff_score = dict(zip(smis, opt_arr.tolist()))

dm = pd.read_parquet(ROOT / "data/Tahoe-100M/tahoebio/Tahoe-100M/metadata/drug_metadata.parquet").set_index("drug")
smi_of = {d: (str(s) if isinstance(s, str) else None) for d, s in dm["canonical_smiles"].items()}
cond["smi"] = cond["drug"].map(smi_of)
cond = cond[cond["smi"].isin(eff_score)].copy()
cond["T"] = cond["smi"].map(eff_score)
cond = cond.groupby(["cell", "drug", "conc"], as_index=False).agg(
    effect=("effect", "mean"), n_sig=("n_sig", "mean"), T=("T", "first"))

null_grp = cond[cond.n_sig < 5]   # 측정상 효과 무시 가능(유의 유전자 <5개) = null 근사
act_grp = cond[cond.n_sig >= 50]  # 확실히 유효
out = {
    "n_null_conditions": len(null_grp), "n_active_conditions": len(act_grp),
    "null_effect_mean_abs": round(float(null_grp.effect.abs().mean()), 4),
    "active_effect_mean_abs": round(float(act_grp.effect.abs().mean()), 4),
    "null_nsig_mean": round(float(null_grp.n_sig.mean()), 2),
}
# 태극 점수가 '무효 조건'에서 상관을 보이면 위양성 신호
if len(null_grp) >= 100:
    r_null = float(spearmanr(null_grp["T"], null_grp["effect"])[0])
    r_act = float(spearmanr(act_grp["T"], act_grp["effect"])[0])
    out["spearman_T_effect_null_nsig0"] = round(r_null, 4)
    out["spearman_T_effect_active"] = round(r_act, 4)
    # 세포주별: 무효 조건 20개 이상인 세포주에서의 null 상관
    per = []
    for cell, g in null_grp.groupby("cell"):
        if len(g) >= 20:
            per.append((cell, len(g), float(spearmanr(g["T"], g["effect"])[0])))
    per.sort(key=lambda x: x[2])
    out["null_percell"] = [(c, n, round(r, 3)) for c, n, r in per]
    pos = sum(1 for _, _, r in per if r > 0)
    out["null_percell_pos"] = f"{pos}/{len(per)}"
json.dump(out, open(P.ROOT / "output" / "b3_dmso_null.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps({k: v for k, v in out.items() if k != "null_percell"}, indent=1, ensure_ascii=False))
print("null per-cell 상관 하위5:", out.get("null_percell", [])[:5])
print("null per-cell 상위5:", out.get("null_percell", [])[-5:])
