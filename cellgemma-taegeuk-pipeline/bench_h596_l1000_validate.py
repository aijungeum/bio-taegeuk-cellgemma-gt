# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["numpy", "pandas", "scipy", "pyarrow"]
# ///
# H596 L1000 재검증 — decode_cells.py와 동일한 effect 규칙(tristate: PAINS|toxic → −arm, 그 외 0) 적용.
# l1000_validate.py의 표준 CLI effect가 22/23이 0인 이유: CLI effect는 tristate 경보만 반영하는데
# H596 약물 23종 중 경보(PAINS|toxic)가 1종뿐. decode_cells 규칙도 동일하므로,
# Tahoe 프로토콜과의 정합성을 위해 ①동일 tristate(주 검정) ②fitness 보조를 함께 산출한다.

import json, subprocess, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline_paths as P

L = str(P.l1000_dir)

sc = pd.read_parquet(f"{L}/l1000_scored.parquet")
h5 = sc[sc.cell_iname == "NCIH596"].copy()
print(f"H596 gold 서명 {len(h5)} · 약물 {h5.pert_id.nunique()} (GT: L1000 서명강도, |z|상위500 signed mean)", flush=True)

# /tmp/h596_uni.smi 자체 생성 — H596 고유 SMILES (외부 스크립트 의존 제거)
uni = sorted(set(h5.smi.dropna()))
Path("/tmp/h596_uni.smi").write_text("\n".join(uni) + "\n")
print(f"H596 고유 SMILES {len(uni)}종 → /tmp/h596_uni.smi", flush=True)

# decode_cells와 동일 규칙: trits 덤프 → no_toxic 팔 → PAINS|toxic tristate
ENGINE = str(P.engine_bin)              # config engine_bin 
subprocess.run([ENGINE, "--score-smiles", "/tmp/h596_uni.smi", "--dump-trits", "--center-encoding", "2"],
               capture_output=True, text=True, check=True)
subprocess.run([ENGINE, "--score-smiles", "/tmp/h596_uni.smi", "--weight-variant", "no_toxic",
                "--dump-weights", "/tmp/h596_w_no_toxic.tsv",
                "--centroid-smiles", str(P.pkis2_dir / "zinc_alert_smiles.smi")],
               capture_output=True, text=True, check=True)
smis = [l.strip() for l in open("/tmp/h596_uni.smi") if l.strip()]
lines = open("/tmp/h596_uni.smi.trits").read().splitlines()
tr = np.array([[1 if c == "+" else -1 if c == "-" else 0 for c in ln] for ln in lines], dtype=np.int64)
w_nt = np.zeros(60, dtype=np.int64)
for line in open("/tmp/h596_w_no_toxic.tsv").read().splitlines()[1:]:
    i, on, off, ad = line.split("\t")
    if int(i) < 60:
        w_nt[int(i)] = int(on) - int(off) + int(ad)
pains = tr[:, 60] == -1
toxic = tr[:, 61] == -1
arm_nt = tr[:, :60] @ w_nt
eff_arr = np.where(pains | toxic, -arm_nt, 0)
eff = dict(zip(smis, eff_arr.tolist()))

# centroid fitness (T_fit 보조축 — 기존 scored의 T_fit 재사용)
r = subprocess.run([ENGINE, "--score-smiles", "/tmp/h596_uni.smi", "--weight-variant", "centroid",
                    "--centroid-smiles", str(P.pkis2_dir / "zinc_alert_smiles.smi")],
                   capture_output=True, text=True, check=True)
fit = {}
for line in r.stdout.splitlines()[1:]:
    c = line.split("\t")
    if len(c) >= 6:
        fit[c[0]] = int(c[5])

h5["T_eff_tristate"] = h5.smi.map(eff)
h5["T_fit_centroid"] = h5.smi.map(fit)

n_eff_nonzero = int((h5.T_eff_tristate != 0).sum())
print(f"tristate 비영 표본: {n_eff_nonzero}/23", flush=True)

out = {"cell": "NCI-H596", "n_sig": len(h5), "source": "L1000 gold 23서명"}
if n_eff_nonzero >= 5:
    rho = float(spearmanr(h5.T_eff_tristate, h5.GT)[0])
    pval = float(spearmanr(h5.T_eff_tristate, h5.GT)[1])
    out["rho_effect_tristate"] = round(rho, 4)
    out["p"] = round(pval, 4)
    print(f"① tristate effect ρ = {rho:+.4f} (p={pval:.3f}, n={len(h5)})", flush=True)
else:
    out["rho_effect_tristate"] = None
    print(f"① tristate effect: 비영 표본 {n_eff_nonzero} < 5 — 랭킹 검정 불가", flush=True)

rho_f = float(spearmanr(h5.T_fit_centroid, h5.GT)[0])
out["rho_fitness_centroid"] = round(rho_f, 4)
print(f"② fitness(centroid) ρ = {rho_f:+.4f}", flush=True)

# GT 크기 분포 — 서명 강도가 희박한지
out["gt_abs_mean"] = round(float(h5.GT.abs().mean()), 3)
ref = sc[sc.cell_iname.isin(["A549", "MCF7", "PC3"])]
out["gt_abs_mean_ref3"] = round(float(ref.GT.abs().mean()), 3)
print(f"③ GT 서명강도 |GT| 평균: H596 {out['gt_abs_mean']} vs 대조 3세포주 {out['gt_abs_mean_ref3']}", flush=True)

with open(P.ROOT / "output" / "h596_l1000_validation.json", "w") as f:
    json.dump(out, f, indent=1, ensure_ascii=False)
print(f"저장: output/h596_l1000_validation.json", flush=True)
