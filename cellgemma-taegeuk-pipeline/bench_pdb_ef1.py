# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["rdkit"]
# ///
# 2-2 A1+A2+D3 — 타깃별 PDB 공결합 구조(--pdb) 채점 vs 내장 EGFR 포켓 채점 비교.
# 데이터: data/bench/actives|decoys/{target}.smi (기존 bench와 동일 세트 — 외생성 통제)
# PDB: data/pdb_targets/{PDB}.pdb (RCSB 공결합 구조, 리간드 중심 8Å 포켓)
# 산출: output/pdb_ef1.tsv, output/pdb_compare.json (논문 부록 A "PKIS2 10타깃×PDB" 근거)
# 전제: output/summary.tsv — 내장 포켓 벤치 baseline (이관전 프로젝트 bench_out에서 복사)

import json
import math
import statistics
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline_paths as P

sys.path.insert(0, str(P.ROOT / "data" / "tox"))  # bench_auc (data 링크 경유)
from bench_auc import auc  # noqa: E402

BENCH = P.bench_dir
PDIR = P.pdb_targets_dir
OUT = P.ROOT / "output"
ENGINE = str(P.engine_bin)
ALERT = str(P.pkis2_dir / "zinc_alert_smiles.smi")

TARGETS = {  # target -> (PDB id, 공결합 리간드, 근거)
    "EGFR": ("1M17", "erlotinib"),
    "ABL1": ("1IEP", "imatinib"),
    "BRAF": ("1UWH", "sorafenib"),
    "JAK2": ("3FUP", "CMP6"),
    "CDK2": ("2A4L", "purvalanol B"),
    "PTGS2": ("1CX2", "SC-558"),
    "DRD3": ("3PBL", "eticlopride"),
    "ESR1": ("1ERE", "estradiol"),
    "AR": ("2AMA", "R1881"),
    "ACHE": ("1EVE", "donepezil"),
}

def ef1(scores, labels, smis):
    n = len(scores)
    k = math.ceil(0.01 * n)
    n_act = sum(labels)
    order = sorted(range(n), key=lambda i: (-scores[i], smis[i]))
    a_top = sum(labels[i] for i in order[:k])
    return a_top / (0.01 * n_act), a_top, k

rows = []
summary = {}
for g, (pdb_id, lig) in TARGETS.items():
    a = [s.strip() for s in (BENCH / f"actives/{g}.smi").read_text().splitlines() if s.strip()]
    d = [s.strip() for s in (BENCH / f"decoys/{g}.smi").read_text().splitlines() if s.strip()]
    smis = a + d
    labels = [1] * len(a) + [0] * len(d)
    tmp = Path(f"/tmp/pdbe_{g}.smi")
    tmp.write_text("\n".join(smis) + "\n")
    r = subprocess.run([ENGINE, "--score-smiles", str(tmp), "--pdb", str(PDIR / f"{pdb_id}.pdb"),
                        "--weight-variant", "centroid", "--centroid-smiles", ALERT],
                       capture_output=True, text=True)
    warn = "[경고]" in r.stderr
    fit = {}
    for line in r.stdout.splitlines()[1:]:
        c = line.split("\t")
        if len(c) >= 6:
            fit[c[0]] = (int(c[4]), int(c[5]))
    missing = sum(1 for s in smis if s not in fit)
    sc_fit = [fit.get(s, (0, 0))[0] for s in smis]
    sc_eff = [fit.get(s, (0, 0))[1] for s in smis]
    e1f, af, kf = ef1(sc_fit, labels, smis)
    e1e, ae, ke = ef1(sc_eff, labels, smis)
    auc_f = auc([sc_fit[i] for i, l in enumerate(labels) if l == 1],
                [sc_fit[i] for i, l in enumerate(labels) if l == 0])
    # 기존(내장 포켓) EF1 로드
    base = {}
    for line in (OUT / "summary.tsv").read_text().splitlines()[1:]:
        c = line.split("\t")
        if c[0] == g and c[1] == "taegeuk":
            base = {"EF1": float(c[4]), "AUC": float(c[10])}
    rows.append({"target": g, "pdb": pdb_id, "ligand": lig, "n": len(smis),
                 "parse_warn": warn, "missing_scores": missing,
                 "EF1_pdb_fit": round(e1f, 4), "EF1_builtin": base.get("EF1"),
                 "AUC_pdb_fit": round(auc_f, 4), "AUC_builtin": base.get("AUC"),
                 "EF1_pdb_effect": round(e1e, 4), "a_top_fit": af, "a_top_effect": ae})
    print(f"[{g}] {pdb_id}({lig}) n={len(smis)} warn={warn} missing={missing} "
          f"EF1 fit {e1f:.3f} vs 내장 {base.get('EF1')} · effect축 {e1e:.3f}", flush=True)

OUT.mkdir(parents=True, exist_ok=True)
with open(OUT / "pdb_ef1.tsv", "w") as f:
    f.write("target\tpdb\tligand\tn\tEF1_pdb_fit\tEF1_builtin\tAUC_pdb_fit\tAUC_builtin\tEF1_pdb_effect\twarn\n")
    for r in rows:
        f.write(f"{r['target']}\t{r['pdb']}\t{r['ligand']}\t{r['n']}\t{r['EF1_pdb_fit']}\t"
                f"{r['EF1_builtin']}\t{r['AUC_pdb_fit']}\t{r['AUC_builtin']}\t{r['EF1_pdb_effect']}\t{r['parse_warn']}\n")
mf = statistics.fmean(r["EF1_pdb_fit"] for r in rows)
mb = statistics.fmean(r["EF1_builtin"] for r in rows)
win = sum(1 for r in rows if r["EF1_pdb_fit"] > r["EF1_builtin"])
print(f"\n== 타깃별 PDB vs 내장포켓: EF1 평균 {mf:.3f} vs {mb:.3f} · PDB 승리 {win}/10")
json.dump({"rows": rows, "mean_pdb": round(mf, 4), "mean_builtin": round(mb, 4), "pdb_wins": win},
          open(OUT / "pdb_compare.json", "w"), indent=1, ensure_ascii=False)
print(f"저장: {OUT/'pdb_ef1.tsv'} · {OUT/'pdb_compare.json'}")
