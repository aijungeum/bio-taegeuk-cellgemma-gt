# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["mlx-lm>=0.32.2", "numpy", "pyarrow", "pandas", "rdkit"]
# ///

# case1 파이프 프로토타입 — 태극×CellGemma 절대 정확도 검증 (design-case1-pipeline.md)
#
# 스테이지(각 1분 이내): index(1회 setup ~3분) → select → score → llm → decode → gt → metrics
# 본 테스트(세포주별 확장)는 --taegeuk-only: 태극 관여 나선팔만 진행
#
# 사용:  uv run case1_pipeline.py --stage index          # 1회 setup (~3분)
#       uv run case1_pipeline.py --stage all            # case1 전체 (S1~S6)
#       uv run case1_pipeline.py --stage all --cell A549 --n-drugs 25
# 산출물: cg_uma_workspace/case1/{candidates,scores,stage1,decoder,groundtruth,metrics}.json


import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline_paths as P

ROOT = P.ROOT                                          # 프로젝트 루트
CK = P.ROOT / "output"  # 파이프라인 생성 파일은 output 전용
ENGINE = P.engine_bin
CENTROID = P.pkis2_dir / "zinc_alert_smiles.smi"
CONTROLS = P.cellgemma_resource("controls_sample.json")
PANEL_N = 200
DATASET, CELL_IDX = "tahoe", 0
PROMPT_INSTRUCTION = (
    "Examine how the single-cell sample, captured in 'Source:', responds"
    " transcriptionally to the perturbation under the stated experimental"
    " conditions. You are given the dataset-wide average prediction in 'Mean"
    " Global prediction:' and you need to predict the residual from that mean"
    " to the true final expression."
)


def ck(name):
    CK.mkdir(parents=True, exist_ok=True)
    return CK / name


def timed(tag, fn):
    t = time.perf_counter()
    out = fn()
    print(f"[{tag}] {time.perf_counter() - t:.1f}s", flush=True)
    return out


def enter_tahoe():
    d = P.tahoe_dir
    os.chdir(d)
    assert Path("metadata/pseudobulk_differential_expression").exists(), "Tahoe-100M/metadata 미발견"
    return Path("metadata/pseudobulk_differential_expression")


# ── S0 인덱스 (1회 setup) ──
def stage_index():
    de = enter_tahoe()
    shards = sorted(de.glob("train-*.parquet"))
    rows = []
    for i, f in enumerate(shards):
        pf = pq.ParquetFile(f)
        cond = pf.read(columns=["Cell_Name_Vevo", "drug", "concentration", "plate"]).to_pandas()
        g = cond.groupby(["drug", "Cell_Name_Vevo", "concentration", "plate"]).size().reset_index(name="n_rows")
        for _, r in g.iterrows():
            rows.append({"shard": i, "cell": r.Cell_Name_Vevo, "drug": r.drug,
                         "conc": float(r.concentration), "plate": r.plate, "n_rows": int(r.n_rows)})
        if i % 128 == 0:
            print(f"  {i}/{len(shards)}", flush=True)
    import pandas as pd
    pd.DataFrame(rows).to_parquet(ck("de_index.parquet"))
    cells = sorted({r["cell"] for r in rows})
    print(f"인덱스: {len(rows)}조건 · 세포주 {len(cells)}종 → {ck('de_index.parquet')}")
    return cells


# ── S1 후보 선정 (결정적) ──
def stage_select(cell, n_drugs, seed_rank):
    enter_tahoe()
    import pandas as pd
    idx = pd.read_parquet(ck("de_index.parquet"))
    sub = idx[idx.cell == cell].copy()
    drugs_meta = pq.read_table("metadata/drug_metadata.parquet").to_pandas().set_index("drug")
    dm = {d: drugs_meta.loc[d] if d in drugs_meta.index else None for d in sub.drug.unique()}

    def approved_clear(d):
        m = dm.get(d)
        if m is None:
            return False
        ha = str(m.get("human-approved", "")).lower() == "yes"
        moa = str(m.get("moa-broad", "")).lower()
        return ha and any(k in moa for k in ("inhibitor", "antagonist", "agonist", "activator"))

    conds = {}
    for _, r in sub.iterrows():
        conds.setdefault(r.drug, []).append((r.conc, r.plate, r.shard, int(r.n_rows)))
    all_drugs = sorted(conds)
    approved = sorted(d for d in all_drugs if approved_clear(d))
    negative = sorted(d for d in all_drugs if not approved_clear(d))
    # 결정적 선정: 승인·MoA 명확 순 → 이름순 상위, 음성은 이름순 상위
    k = max(1, int((n_drugs - 1) * 0.8))       # 19/25 비율
    sel_pos = approved[:k]
    sel_neg = [d for d in negative if d != "DMSO_TF"][: n_drugs - 1 - len(sel_pos)]
    dmso = "DMSO_TF" if "DMSO_TF" in conds else None
    sel = sel_pos + sel_neg + ([dmso] if dmso else [])
    out = []
    for d in sel:
        conc, plate, shard, n_rows = sorted(conds[d])[0]   # 결정적: 농도·plate 오름차순 첫 조건
        m = dm.get(d)
        smiles = str(m["canonical_smiles"]) if m is not None else "CS(=O)C"
        out.append({"drug": d, "smiles": smiles, "conc": float(conc), "plate": plate,
                    "shard": int(shard), "approved": approved_clear(d),
                    "moa": str(m.get("moa-broad")) if m is not None else "vehicle",
                    "null": d == "DMSO_TF"})
    json.dump({"cell": cell, "n": len(out), "candidates": out, "seed_rank": seed_rank},
              open(ck("candidates.json"), "w"), indent=1)
    print(f"[선정] {len(out)}종 (승인·MoA명확 {len(sel_pos)} + 음성 {len(sel_neg)} + DMSO {1 if dmso else 0})")
    for c in out:
        print(f"  {c['drug']:22s} {c['conc']:6.2f} {c['moa'][:24]:24s} {'NULL' if c['null'] else ''}")
    return out


# ── S2 태극 채점 ──
def stage_score(cands):
    smi = ck("_c1.smiles")
    smi.write_text("\n".join(c["smiles"] for c in cands) + "\n")
    r = subprocess.run([str(ENGINE), "--score-smiles", str(smi), "--weight-variant", "centroid",
                        "--centroid-smiles", str(CENTROID)], capture_output=True, text=True, check=True)
    scores = []
    for line in r.stdout.strip().splitlines()[1:]:
        f = line.split("\t")
        scores.append({"smiles": f[0], "on": int(f[1]), "off": int(f[2]),
                       "admet": int(f[3]), "fitness": int(f[4])})
    assert len(scores) == len(cands)
    for c, s in zip(cands, scores):
        c["taegeuk"] = s
    json.dump(cands, open(ck("scores.json"), "w"), indent=1)
    print(f"[태극] {len(scores)}종 채점 완료 (fitness 범위 {min(s['fitness'] for s in scores)}~{max(s['fitness'] for s in scores)})")
    return cands


# ── S3 CellGemma Stage 1 ──
def stage_llm(cands, mt, temp):
    import json as j
    controls = j.load(open(CONTROLS))["tahoe"]
    genes = [g.upper() for g in controls["genes"]]
    import numpy as np
    ctrl = np.array(controls["cells"][CELL_IDX]["expression"], dtype=np.float32)
    md_up = {k.upper(): float(v) for k, v in j.load(open(P.cellgemma_resource("decoders/tahoe/mean_delta_global.json"))).items()}
    baseline = np.maximum(0.0, ctrl + np.array([md_up.get(g, 0.0) for g in genes], dtype=np.float32))

    def tk(expr):
        return " ".join([genes[i] for i in np.argsort(expr)[::-1] if expr[i] > 0][:1000])

    unit = "uM"
    prompts = []
    for c in cands:
        d = (f"Drug name: {c['drug']}\nDrug SMILES: {c['smiles']}\n"
             f"Concentration: {c['conc']:g} {unit}")
        p = (f"{PROMPT_INSTRUCTION}\n\n{d}\n\nSource: {tk(ctrl)}\n\n"
             f"Mean Global prediction: {tk(baseline)}\nTarget: ")
        prompts.append(f"<bos><|turn>user\n{p}<turn|>\n<|turn>model\n")

    os.chdir(P.ROOT)  # 이관 후 cellgemma-taegeuk 폴더 없음 — ROOT 기준
    sys.path.insert(0, ".")
    from mlx_lm import load
    from mlx_lm.generate import batch_generate
    from mlx_lm.sample_utils import make_sampler

    print(f"[CellGemma] {P.model_dir}", flush=True)
    model, tok = load(str(P.model_dir))
    sampler = make_sampler(temp=temp)
    wrapped = [tok.encode(p) for p in prompts]
    t0 = time.perf_counter()
    texts = []
    for i in range(0, len(wrapped), 24):
        out = batch_generate(model, tok, prompts=wrapped[i:i + 24], max_tokens=mt,
                             sampler=sampler, verbose=False)
        texts += out.texts
    secs = time.perf_counter() - t0
    with open(ck("stage1.jsonl"), "w") as f:
        for c, t in zip(cands, texts):
            f.write(json.dumps({"drug": c["drug"], "text": t}) + "\n")
    print(f"[Stage1] {len(texts)}콜 {secs:.1f}s ({secs/len(texts):.2f}s/콜, 예산 60s)")
    assert secs <= 60, "Stage 1 예산 초과"
    return texts


# ── S4 Stage 2 디코더 ──
def stage_decode(cands, stage1_texts):
    sys.path.insert(0, str(P.ROOT / "cellgemma-taegeuk-pipeline"))
    os.chdir(P.ROOT)  
    from step_04_expression_decoder import load_decoder, load_control_cell, build_baseline, parse_genes_first, reconstruct

    dec, md, _ = load_decoder("tahoe")
    genes, ctrl = load_control_cell("tahoe", CELL_IDX)
    baseline = build_baseline(genes, ctrl, {k.upper(): float(v) for k, v in md.items()})
    g2i = {g: i for i, g in enumerate(genes)}
    out = {}
    for c, txt in zip(cands, stage1_texts):
        up, down = parse_genes_first(txt, set(genes))
        _, lfc = reconstruct(up, down, g2i, baseline, ctrl, dec)
        out[c["drug"]] = {"lfc": {g: float(lfc[g2i[g]]) for g in genes},
                          "n_up": len(up), "n_down": len(down)}
    json.dump(out, open(ck("decoder_lfc.json"), "w"))
    print(f"[Stage2] {len(out)}약물 복원 완료 (유전자 {len(genes)})")
    return out


# ── S5 정답 로드 ──
def stage_gt(cands, cell):
    enter_tahoe()
    de = Path("metadata/pseudobulk_differential_expression")
    shards = sorted(de.glob("train-*.parquet"))
    gt = {}
    for c in cands:
        f = shards[c["shard"]]
        t = pq.read_table(f, filters=[("drug", "=", c["drug"]),
                                      ("concentration", "=", c["conc"]),
                                      ("plate", "=", c["plate"]),
                                      ("Cell_Name_Vevo", "=", cell)],
                          columns=["gene_name", "log2FoldChange", "padj", "baseMean"])
        d = t.to_pandas()
        d = d.dropna(subset=["log2FoldChange"])
        d = d[d.baseMean >= 10]          # 저발현 유전자의 비대칭 LFC 제거 (gt_effect 왜곡 방지)
        sig = d[d.padj < 0.05]
        gt[c["drug"]] = {"lfc": dict(zip(d.gene_name, d.log2FoldChange.round(5))),
                         "effect": float(sig.log2FoldChange.abs().mean()) if len(sig) else 0.0,
                         "n_sig": int(len(sig)), "n_rows": int(len(d))}
    json.dump(gt, open(ck("groundtruth.json"), "w"))
    eff = {c["drug"]: gt[c["drug"]]["effect"] for c in cands}
    top = sorted(eff.items(), key=lambda kv: -kv[1])[:5]
    print(f"[GT] {len(gt)}조건 로드 · 효과 크기 상위: {[(k, round(v, 2)) for k, v in top]}")
    print(f"  DMSO null 효과: {eff.get('DMSO_TF', 'N/A')}")
    return gt


# ── S6 지표 ──
def stage_metrics(cands, gt, dec, taegeuk_only):
    def pearson(a, b):
        a, b = np.array(a), np.array(b)
        if len(a) < 3 or a.std() == 0 or b.std() == 0:
            return float("nan")
        return float(np.corrcoef(a, b)[0, 1])

    md_up = {k.upper(): float(v) for k, v in
             json.load(open(P.cellgemma_resource("decoders/tahoe/mean_delta_global.json"))).items()}

    per_drug = {}
    drugs = [c["drug"] for c in cands]
    gt_rank_score = {}
    for c in cands:
        d = c["drug"]
        dec_l = dec[d]["lfc"]; gt_l = gt[d]["lfc"]
        common = sorted(set(dec_l) & set(gt_l))
        pairs = [(dec_l[g], gt_l[g.upper()]) for g in common if gt_l[g.upper()] == gt_l[g.upper()]]
        pp = [p for p, _ in pairs]; gg = [g for _, g in pairs]
        mv = [md_up.get(g, 0.0) for g in common]
        pear = pearson(pp, gg); ms = pearson(mv[: len(gg)], gg)
        # 보조: GT 상위 500유전자(|LFC|)에서의 Pearson — 강한 반응 포착 여부
        top_gt = sorted(common, key=lambda g: -abs(gt_l[g.upper()]))[:500]
        pear_top = pearson([dec_l[g] for g in top_gt], [gt_l[g.upper()] for g in top_gt])
        eff = gt[d]["effect"]
        gt_rank_score[d] = eff
        per_drug[d] = {"pearson_decoder": round(pear, 4) if pear == pear else None,
                       "pearson_meanshift": round(ms, 4) if ms == ms else None,
                       "pearson_decoder_top500gt": round(pear_top, 4) if pear_top == pear_top else None,
                       "gt_effect": round(eff, 4), "n_sig": gt[d]["n_sig"],
                       "taegeuk_fitness": c["taegeuk"]["fitness"], "null": c["null"],
                       "n_common_genes": len(pairs)}

    def spearman(x, y):
        def rk(v):
            order = sorted(range(len(v)), key=lambda i: v[i])
            r = [0.0] * len(v); i = 0
            while i < len(order):
                j = i
                while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                    j += 1
                for k2 in range(i, j + 1):
                    r[order[k2]] = (i + j) / 2 + 1
                i = j + 1
            return r
        ra, rb = rk(x), rk(y)
        ma, mb = statistics.fmean(ra), statistics.fmean(rb)
        num = sum((ra[i] - ma) * (rb[i] - mb) for i in range(len(x)))
        da = sum((v - ma) ** 2 for v in ra) ** .5; db = sum((v - mb) ** 2 for v in rb) ** .5
        return num / (da * db) if da and db else float("nan")

    ranked = [d for d in drugs if not per_drug[d]["null"]]
    # C팔 점수 = 디코더 패널 반응 (O4 패널 200유전자, 태극 미관여)
    md_sorted = sorted(md_up, key=lambda g: -abs(md_up.get(g, 0.0)))
    panel = set(md_sorted[:PANEL_N])
    cg_score = {d: -statistics.fmean(dec[d]["lfc"].get(g, 0.0) for g in panel) for d in ranked}
    tg = [per_drug[d]["taegeuk_fitness"] for d in ranked]
    cg = [cg_score[d] for d in ranked]
    gtv = [per_drug[d]["gt_effect"] for d in ranked]
    res = {"n_ranked": len(ranked),
           "spearman_taegeuk_vs_gt": round(spearman(tg, gtv), 3),
           "spearman_cellgemma_vs_gt": round(spearman(cg, gtv), 3),
           "spearman_taegeuk_vs_cellgemma": round(spearman(tg, cg), 3)}
    if not taegeuk_only:
        pass  # C팔 지표는 위에 포함됨 (동일 Stage-1 출력의 랭킹 차이 — 추가 호출 없음)
    print(f"\n== 랭킹 비교 (약물 {len(ranked)}종, DMSO 제외) ==")
    print(f"  Spearman(태극, GT효과)      = {res['spearman_taegeuk_vs_gt']}")
    print(f"  Spearman(CellGemma, GT효과) = {res['spearman_cellgemma_vs_gt']}")
    print(f"  Spearman(태극, CellGemma)   = {res['spearman_taegeuk_vs_cellgemma']}")

    pear_ds = [per_drug[d]["pearson_decoder"] for d in ranked if per_drug[d]["pearson_decoder"] is not None]
    ms_ds = [per_drug[d]["pearson_meanshift"] for d in ranked if per_drug[d]["pearson_meanshift"] is not None]
    res["mean_pearson_decoder"] = round(statistics.fmean(pear_ds), 4) if pear_ds else None
    res["mean_pearson_meanshift"] = round(statistics.fmean(ms_ds), 4) if ms_ds else None
    print(f"  Pearson Δ(디코더) 평균 {res['mean_pearson_decoder']} · mean-shift 평균 {res['mean_pearson_meanshift']} "
          f"(공식 벤치: 0.56±0.02 vs 0.26)")

    for K in (5, 10):
        gt_top = set(sorted(ranked, key=lambda d: -per_drug[d]["gt_effect"])[:K])
        tk_top = set(sorted(ranked, key=lambda d: -per_drug[d]["taegeuk_fitness"])[:K])
        cg_top = set(sorted(ranked, key=lambda d: -cg_score[d])[:K])
        res[f"precision@{K}_taegeuk"] = round(len(tk_top & gt_top) / K, 3)
        res[f"precision@{K}_cellgemma"] = round(len(cg_top & gt_top) / K, 3)
    print(f"  precision@5: 태극 {res['precision@5_taegeuk']} / CellGemma {res['precision@5_cellgemma']} "
          f"· @10: {res['precision@10_taegeuk']} / {res['precision@10_cellgemma']}")

    dmso = next((d for d in drugs if per_drug[d]["null"]), None)
    if dmso:
        res["dmso_gt_effect"] = per_drug[dmso]["gt_effect"]
        print(f"  DMSO null GT 효과: {res['dmso_gt_effect']} (≈0이어야 함)")

    json.dump({"per_drug": per_drug, "summary": res}, open(ck("metrics.json"), "w"), indent=1)
    print(f"→ {ck('metrics.json')}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all",
                    choices=["index", "select", "score", "llm", "decode", "gt", "metrics", "all"])
    ap.add_argument("--cell", default="A549")
    ap.add_argument("--n-drugs", type=int, default=25)
    ap.add_argument("--mt", type=int, default=1024)
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--taegeuk-only", action="store_true", help="본 테스트: 태극 관여 팔만 (사용자 지시)")
    args = ap.parse_args()

    st = args.stage
    if st in ("index", "all"):
        timed("S0 index", lambda: stage_index())
    cands = None
    if st in ("select", "all"):
        cands = timed("S1 select", lambda: stage_select(args.cell, args.n_drugs, None))
    if st in ("score", "all"):
        cands = cands or json.load(open(ck("candidates.json")))["candidates"]
        cands = timed("S2 score", lambda: stage_score(cands))
    if st in ("llm", "all"):
        cands = cands or json.load(open(ck("scores.json")))
        texts = timed("S3 llm", lambda: stage_llm(cands, args.mt, args.temp))
    if st in ("decode", "all"):
        cands = cands or json.load(open(ck("scores.json")))
        if "texts" not in dir():
            texts = [json.loads(l)["text"] for l in open(ck("stage1.jsonl"))]
        dec = timed("S4 decode", lambda: stage_decode(cands, texts))
    if st in ("gt", "all"):
        cands = cands or json.load(open(ck("scores.json")))
        gt = timed("S5 gt", lambda: stage_gt(cands, args.cell))
    if st in ("metrics", "all"):
        cands = cands or json.load(open(ck("scores.json")))
        dec = dec if "dec" in dir() else json.load(open(ck("decoder_lfc.json")))
        gt = gt if "gt" in dir() else json.load(open(ck("groundtruth.json")))
        timed("S6 metrics", lambda: stage_metrics(cands, gt, dec, args.taegeuk_only))


if __name__ == "__main__":
    main()
    