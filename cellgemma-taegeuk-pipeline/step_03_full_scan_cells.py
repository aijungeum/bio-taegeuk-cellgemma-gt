# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["mlx-lm>=0.32.2", "numpy", "pyarrow", "pandas"]
# ///
# 50세포주 전체 LLM 스캔 : 49세포주 × ~1,137 (drug,conc) = ~55,700콜.
# 프롬프트/디코더 ctrl: cell_controls/{CVCL}.json의 대표 단일셀 (공식 파이프라인 형식).
# 체크포인트: data/cells_scan/{cell}.jsonl (재개 가능).
# 사용: uv run full_scan_cells.py [--cells N] [--smoke]

import argparse, json, os, sys, time
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline_paths as P

ROOT = P.ROOT
CK_CTRL = P.cell_controls_dir          # data/cell_controls (링크)
CK = P.scan_dir.parent                 # results/ — cells_scan 산출 위치
CTRL_DIR = CK_CTRL
TAHOE = P.tahoe_dir
if not TAHOE.exists():
    print(f"[경로 누락] Tahoe 데이터 디렉터리가 없다: {TAHOE}")
    print("  → config/pipeline.toml의 paths.tahoe_dir 또는 심볼릭 링크 data/Tahoe-100M 확인.")
    sys.exit(1)
os.chdir(TAHOE)
sys.path.insert(0, str(ROOT / "cellgemma-taegeuk-pipeline"))

ap = argparse.ArgumentParser()
ap.add_argument("--cells", type=int, default=0, help="처리할 세포주 수 제한(0=전체)")
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--mt", type=int, default=512)
ap.add_argument("--temp", type=float, default=0.7)
args = ap.parse_args()

# CVCL ↔ 세포주 이름 매핑 (gt_cache/de_index는 이름, data shard는 CVCL)
clm = pq.read_table("metadata/cell_line_metadata.parquet").to_pandas()
cols = [c for c in clm.columns if "cell" in c.lower() or "name" in c.lower() or "cvcl" in c.lower()]
print("cell_line_metadata 컬럼:", clm.columns.tolist())
cvcl_of_name = {}
for _, r in clm.iterrows():
    name = None; cvcl = None
    for c in clm.columns:
        v = str(r[c])
        if v.startswith("CVCL_"):
            cvcl = v
        elif name is None and c.lower() not in ("cell_line_id",) and len(v) > 2 and v not in ("nan",):
            name = v
    if cvcl and name:
        cvcl_of_name.setdefault(name, cvcl)
print(f"이름↔CVCL 매핑: {len(cvcl_of_name)}종 · 예시:", list(cvcl_of_name.items())[:3])

idx = pq.read_table(P.cache_dir / "de_index.parquet").to_pandas()   # de_index — output/cache
idx = idx[~idx.cell.isin(["A549"])]                      # A549 완료분 제외
# 2자 이름 폴백: obs의 cell_name↔cell_line(CVCL) 직접 매핑 (H4 → CVCL_1239 등)
_obs = pq.read_table(TAHOE / "metadata/obs_metadata.parquet",
                     columns=["cell_name", "cell_line"]).to_pandas().drop_duplicates()
CVCL_OF_NAME_FALLBACK = dict(zip(_obs.cell_name, _obs.cell_line))
cond_by_cell = {c: sorted(set(zip(g.drug, g.conc))) for c, g in idx.drop_duplicates(
    subset=["cell", "drug", "conc"]).groupby("cell")}
print(f"대상 세포주 {len(cond_by_cell)} · 총 조건 {sum(len(v) for v in cond_by_cell.values())}")

dm = pq.read_table("metadata/drug_metadata.parquet").to_pandas().set_index("drug")
md_up = {k.upper(): float(v) for k, v in json.load(open(P.cellgemma_resource("decoders/tahoe/mean_delta_global.json"))).items()}
INSTR = ("Examine how the single-cell sample, captured in 'Source:', responds"
         " transcriptionally to the perturbation under the stated experimental"
         " conditions. You are given the dataset-wide average prediction in 'Mean"
         " Global prediction:' and you need to predict the residual from that mean"
         " to the true final expression.")

def tk_dense(genes, expr):
    order = np.argsort(-expr)
    return " ".join(genes[i] for i in order[:1000] if expr[i] > 0)

SCANDIR = CK / "cells_scan"
SCANDIR.mkdir(exist_ok=True)

todo_cells = sorted(cond_by_cell)
if args.smoke:
    todo_cells = todo_cells[:1]
if args.cells:
    todo_cells = todo_cells[: args.cells]

os.chdir(P.ROOT)  # 모델 상대경로 ../model → ROOT 기준
from mlx_lm import load
from mlx_lm.generate import batch_generate
from mlx_lm.sample_utils import make_sampler
print(f"[CellGemma] {P.model_dir}", flush=True)
model, tok = load(str(P.model_dir))
sampler = make_sampler(temp=args.temp)

total_done = 0
t_all = time.perf_counter()
for cell_name in todo_cells:
    cvcl = cvcl_of_name.get(cell_name)
    # H4 등 2자 이름 폴백: 이름 매핑 실패 시 GT 캐시의 CVCL 직접 조회 (obs 기반)
    if cvcl is None:
        cvcl = CVCL_OF_NAME_FALLBACK.get(cell_name)
    ctrl_file = CTRL_DIR / f"{cvcl}.json" if cvcl else None
    if ctrl_file is None or not ctrl_file.exists():
        print(f"[스킵] {cell_name}: CVCL 프로필 부재 ({cvcl})", flush=True)
        continue
    prof = json.load(open(ctrl_file))
    # B4 : 대표 단일셀 → 발현 상위 16셀 평균(mean16) — CellGemma −0.075 손해 해소 검증
    if "mean16_genes" in prof:
        cgenes = [g.upper() for g in prof["mean16_genes"]]
        cexpr = np.array(prof["mean16_expr"], dtype=np.float32)
    else:
        cgenes = [g.upper() for g in prof["cell_genes"]]
        cexpr = np.array(prof["cell_expr"], dtype=np.float32)
    baseline_dense = np.zeros(len(cgenes), dtype=np.float32)
    mdv = np.array([md_up.get(g, 0.0) for g in cgenes], dtype=np.float32)
    baseline_dense = np.maximum(0.0, cexpr + mdv)
    source_txt = tk_dense(cgenes, cexpr)
    mean_txt = tk_dense(cgenes, baseline_dense)
    conds = cond_by_cell[cell_name]
    # 파일명: 'HepG2/C3A'처럼 슬래시 포함 세포주는 '_'로 치환해 저장(디코더도 동일 규칙으로 역매핑)
    st1 = SCANDIR / f"{cell_name.replace('/', '_')}.jsonl"
    done = set()
    if st1.exists():
        for line in st1.read_text().splitlines():
            r = json.loads(line)
            done.add((r["drug"], float(r["conc"])))
    todo = [(d, c) for d, c in conds if (d, c) not in done]
    if not todo:
        print(f"[완료] {cell_name} — 이미 전부 존재", flush=True)
        continue
    print(f"[{cell_name}] {len(conds)}조건 · 완료 {len(done)} · 잔여 {len(todo)}", flush=True)
    t0 = time.perf_counter()
    with open(st1, "a") as f:
        for i in range(0, len(todo), 24):
            chunk = todo[i:i + 24]
            prompts = []
            for dname, conc in chunk:
                row = dm.loc[dname] if dname in dm.index else None
                smi = str(row["canonical_smiles"]) if row is not None and isinstance(row.get("canonical_smiles"), str) else "CS(=O)C"
                dd = f"Drug name: {dname}\nDrug SMILES: {smi}\nConcentration: {conc:g} uM"
                prompts.append(tok.encode(f"<bos><|turn>user\n{INSTR}\n\n{dd}\n\nSource: {source_txt}\n\nMean Global prediction: {mean_txt}\nTarget: "))
            out = batch_generate(model, tok, prompts=prompts, max_tokens=args.mt,
                                 sampler=sampler, verbose=False)
            for (dname, conc), t in zip(chunk, out.texts):
                f.write(json.dumps({"drug": dname, "conc": float(conc), "text": t}) + "\n")
            f.flush()
            if args.smoke and i >= 24:
                break
    el = time.perf_counter() - t0
    written = len(st1.read_text().splitlines())
    total_done += written - len(done)
    eta_all = (time.perf_counter() - t_all) / max(total_done, 1) * (sum(len(v) for v in cond_by_cell.values()) - total_done)
    rate = max(written - len(done), 1) / el
    print(f"  작성 {written - len(done)}콜 {el:.0f}s ({rate:.2f}콜/s) · 누적 {total_done} · 전체 ETA {eta_all/3600:.1f}h", flush=True)
    if args.smoke:
        break
print(f"[스캔 종료] 누적 {total_done}콜", flush=True)
