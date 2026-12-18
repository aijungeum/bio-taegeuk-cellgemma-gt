# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["numpy", "pyarrow", "pandas", "scipy"]
# ///
# 8세포주 Stage 2 복원 + GT 비교: 태극 effect_score(엔진) vs CellGemma 패널 vs 결합.
# 산출물: cells_scan/decoder_cells/{cell}.json, cells_scan/metrics_8cells.json 

import json, os, statistics, subprocess, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import spearmanr

import pipeline_paths as P
ROOT = P.ROOT
CK = P.cache_dir                        # 캐시 앵커 — output/cache (gt_cache·_all_drugs·_w_no_toxic·metrics)
CTRL_DIR = P.cell_controls_dir          # 참조 — data
SCANDIR = P.scan_dir                    # 스캔 원본 — config scan_dir (읽기)
DEC = P.cache_dir / "decoder_cells" # 참조 캐시 — output/cache
os.chdir(P.tahoe_dir)
sys.path.insert(0, str(ROOT / "cellgemma-taegeuk-pipeline"))

# 이름↔CVCL
clm = pq.read_table("metadata/cell_line_metadata.parquet").to_pandas()
cvcl_of_name = {}
for _, r in clm.iterrows():
    name = cvcl = None
    for c in clm.columns:
        v = str(r[c])
        if v.startswith("CVCL_"):
            cvcl = v
        elif name is None and len(v) > 2 and v not in ("nan",) and c.lower() not in ("cell_line_id",):
            name = v
    if cvcl and name:
        cvcl_of_name.setdefault(name, cvcl)

dm = pq.read_table("metadata/drug_metadata.parquet").to_pandas().set_index("drug")
md_up = {k.upper(): float(v) for k, v in json.load(open(P.cellgemma_resource("decoders/tahoe/mean_delta_global.json"))).items()}
GENES = [g.upper() for g in json.load(open(P.cellgemma_resource("controls_sample.json")))["tahoe"]["genes"]]
panel = set(sorted(md_up, key=lambda g: -abs(md_up.get(g, 0.0)))[:200])

os.chdir(ROOT)  # 분리 repo에는 cellgemma-taegeuk 폴더 없음 — import는 위 sys.path로 해결
from step_04_expression_decoder import load_decoder, build_baseline, parse_genes_first, reconstruct
dec_model, _, _ = load_decoder("tahoe")
G2I = {g: i for i, g in enumerate(GENES)}

gt = pd.read_parquet(P.gt_cache_dir / "conditions.parquet")
# 파일명↔세포주 역매핑: 'HepG2_C3A.jsonl' ↔ GT 셀 'HepG2/C3A' (스캔의 슬래시 치환 규칙과 짝)
_gt_cells = set(gt.cell.unique())
def gt_cell_of(stem: str):
    if stem in _gt_cells:
        return stem
    for c in _gt_cells:
        if c.replace("/", "_") == stem:
            return c
    return None

# CVCL 폴백: obs의 cell_name↔cell_line 직접 매핑 (H4 → CVCL_1239)
import pyarrow.parquet as _pq
_obs = _pq.read_table(P.tahoe_dir / "metadata/obs_metadata.parquet",
                      columns=["cell_name", "cell_line"]).to_pandas().drop_duplicates()
OBS_CVCL_FALLBACK = dict(zip(_obs.cell_name, _obs.cell_line))

# 태극 effect 채널: 스윕 최적 = no_toxic 나선팔 + C9 tristate (엔진 기본 centroid 나선팔은 음성 — 채널 분리 필요)
ENGINE = P.engine_bin                   # 이 repo 엔진 (config engine_bin)
smi_file = CK / "_all_drugs.smiles"
subprocess.run([str(ENGINE), "--score-smiles", str(smi_file), "--dump-trits", "--center-encoding", "2"],
               capture_output=True, text=True, check=True)
subprocess.run([str(ENGINE), "--score-smiles", str(smi_file), "--weight-variant", "no_toxic",
                "--dump-weights", str(CK / "_w_no_toxic.tsv"),
                "--centroid-smiles", str(P.pkis2_dir / "zinc_alert_smiles.smi")],
               capture_output=True, text=True, check=True)
smis = [l.strip() for l in smi_file.read_text().splitlines()]
lines = (CK / "_all_drugs.smiles.trits").read_text().splitlines()
tr = np.array([[1 if c == "+" else -1 if c == "-" else 0 for c in ln] for ln in lines], dtype=np.int64)
w_nt = np.zeros(60, dtype=np.int64)
for line in (CK / "_w_no_toxic.tsv").read_text().splitlines()[1:]:
    i, on, off, ad = line.split("\t")
    if int(i) < 60:
        w_nt[int(i)] = int(on) - int(off) + int(ad)
pains = tr[:, 60] == -1
toxic = tr[:, 61] == -1
arm_nt = tr[:, :60] @ w_nt
opt_arr = np.where(pains | toxic, -arm_nt, 0)
eff_score = dict(zip(smis, opt_arr.tolist()))
smi_of = {d: (str(dm.loc[d]["canonical_smiles"]) if d in dm.index and isinstance(dm.loc[d].get("canonical_smiles"), str) else None)
          for d in dm.index}

cells = sorted(f.stem for f in SCANDIR.glob("*.jsonl"))
# 1,137 완료 세포주만
cells = [c for c in cells if sum(1 for _ in open(SCANDIR / f"{c}.jsonl")) >= 1130]
print(f"복원 대상 세포주 {len(cells)}: {cells}", flush=True)

results = {"per_cell": {}, "pooled": {}}
all_E, all_C, all_G = [], [], []
for cell in cells:
    actual = gt_cell_of(cell) or cell
    cvcl = cvcl_of_name.get(actual)
    if cvcl is None:
        # 2자 이름(H4)·슬래시(HepG2/C3A) 등 매핑 실패 폴백: obs의 cell_name↔cell_line 직접 매핑
        cvcl = OBS_CVCL_FALLBACK.get(actual) or OBS_CVCL_FALLBACK.get(cell)
    prof = json.load(open(CTRL_DIR / f"{cvcl}.json"))
    ctrl_dense = np.zeros(len(GENES), dtype=np.float32)
    cmap = dict(zip((g.upper() for g in prof["cell_genes"]), prof["cell_expr"]))
    for i, g in enumerate(GENES):
        if g in cmap:
            ctrl_dense[i] = cmap[g]
    baseline = build_baseline(GENES, ctrl_dense, md_up)
    dec_file = DEC / f"{cell}.json"
    dec = {}
    if dec_file.exists():
        for k, v in json.load(open(dec_file)).items():
            d0, c0 = k.rsplit("|", 1)
            dec[(d0, float(c0))] = v
    todo = []
    for line in open(SCANDIR / f"{cell}.jsonl"):
        rj = json.loads(line)
        key = (rj["drug"], float(rj["conc"]))
        if key not in dec:
            todo.append((key, rj["text"]))
    t0 = time.perf_counter()
    dump = {f"{d}|{c}": v for (d, c), v in dec.items()}
    if todo:
        for key, text in todo:
            up, down = parse_genes_first(text, set(GENES))
            _, lfc = reconstruct(up, down, G2I, baseline, ctrl_dense, dec_model)
            dec[key] = {"lfc": {g: float(lfc[G2I[g]]) for g in GENES}, "n_up": len(up), "n_down": len(down)}
            dump[f"{key[0]}|{key[1]}"] = dec[key]
        json.dump(dump, open(dec_file, "w"))
    el = time.perf_counter() - t0
    print(f"  [{cell}] 복원 {len(todo)}신규/{len(dec)}총 · {el:.0f}s", flush=True)

    # 지표
    actual_cell = gt_cell_of(cell)
    if actual_cell is None:
        print(f"    [스킵] {cell}: GT 캐시에 없는 세포주명", flush=True)
        continue
    eff_cell = gt[gt.cell == actual_cell].groupby(["drug", "conc"]).effect.mean().to_dict()
    E, C, G = [], [], []
    for (d, c), v in dec.items():
        if (d, c) not in eff_cell:
            continue
        smi = smi_of.get(d)
        if smi is None or smi not in eff_score:
            continue
        E.append(eff_score[smi])
        C.append(-statistics.fmean(v["lfc"].get(g, 0.0) for g in panel))
        G.append(eff_cell[(d, c)])
    def z(a):
        a = np.array(a, dtype=np.float64)
        return (a - a.mean()) / (a.std() + 1e-9)
    rho_t = spearmanr(E, G)[0]; rho_c = spearmanr(C, G)[0]
    rho_x = spearmanr(list(z(E) + z(C)), G)[0]
    results["per_cell"][cell] = {"n": len(G), "taegeuk": round(float(rho_t), 4),
                                 "cellgemma": round(float(rho_c), 4), "combined": round(float(rho_x), 4)}
    all_E += E; all_C += C; all_G += G
    print(f"    n={len(G)} · 태극 {rho_t:+.3f} · CellGemma {rho_c:+.3f} · 결합 {rho_x:+.3f}", flush=True)

for k, E in [("taegeuk", all_E), ("cellgemma", all_C)]:
    pass
Gv = np.array(all_G, dtype=np.float64)
Ea = np.array(all_E, dtype=np.float64); Ca = np.array(all_C, dtype=np.float64)
za = (Ea - Ea.mean()) / (Ea.std() + 1e-9); zc = (Ca - Ca.mean()) / (Ca.std() + 1e-9)
results["pooled"] = {"n_conditions": len(all_G),
                     "taegeuk": round(float(spearmanr(all_E, all_G)[0]), 4),
                     "cellgemma": round(float(spearmanr(all_C, all_G)[0]), 4),
                     "combined": round(float(spearmanr(list(za + zc), all_G)[0]), 4)}
Path(CK).mkdir(parents=True, exist_ok=True)
json.dump(results, open(CK / "metrics_8cells.json", "w"), indent=1)
print("\n== 8세포주 풀 ==·", json.dumps(results["pooled"], indent=1))
