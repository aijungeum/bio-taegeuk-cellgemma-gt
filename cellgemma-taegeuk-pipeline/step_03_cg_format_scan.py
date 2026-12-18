# cg_format_scan.py — 2차: 데이터 파싱 포맷 스캔 (design §10, 사용자 지시)
#
# 최적화: 같은 분자를 Stage 1에 어떻게 직렬화해서 넣을지 
#   I-NAT    : 공식 자연어 (SMILES)            — 대조군 입력, 1차 캐시 재사용 (신규 호출 0)
#   I-T3-C3  : 팔 60 trit + 중심 3¹ (1 trit)   — base-3 텍스트 61자
#   I-T3-C9  : 팔 60 trit + 중심 3² (2 trit)   — 62자
#   I-T3-C27 : 팔 60 trit + 중심 3³ (3 trit)   — 63자
#   I-T3-C12 : 팔 60 trit + 중심 3¹² (12 trit) — 72자 (현행 center)
#   I-B27    : 63 trit → base-27 심볼 21개 (PUA 0xE200+, 엔진 aje_pua.rs 매핑 계열)
#
# 목적함수(조밀, 사전 등록): O1 = −mean(lfc[MYC, BCL2, BCL2L1, MCL1]) — 패널 전체 복원값.
# 무효 방지 게이트: 판정 전 O1 고유값 ≥ N/2, 동점 깨기 = sha1(smiles) (사전순·필터와 무관).
#
# 사용: uv run cg_format_scan.py            # 5 포맷 × N=40 = 200콜 (≈242s)
#       uv run cg_format_scan.py --formats I-T3-C27,I-B27   # 부분 실행
# 출력: cg_uma_workspace/cg_speed/formats.json + stage1_fmt_<name>.jsonl + 콘솔 표
# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["mlx-lm>=0.32.2", "numpy"]
# ///
import argparse
import hashlib
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import pipeline_paths as P
WS = P.ROOT / "output" / "cg_speed"   # probe 산출 — output/ 영역
ENGINE = P.engine_bin                 # 이 repo 엔진 (config engine_bin)
DATASET, CELL_IDX = "tahoe", 0
PANEL = ["MYC", "BCL2", "BCL2L1", "MCL1"]
PROMPT_INSTRUCTION = (
    "Examine how the single-cell sample, captured in 'Source:', responds"
    " transcriptionally to the perturbation under the stated experimental"
    " conditions. You are given the dataset-wide average prediction in 'Mean"
    " Global prediction:' and you need to predict the residual from that mean"
    " to the true final expression."
)
TRIT_DIGIT = {"-": 0, "0": 1, "+": 2}


def top_k_sentence(expr, genes, k=1000):
    ranked = [genes[i] for i in np.argsort(expr)[::-1] if expr[i] > 0]
    return " ".join(ranked[:k])


def prompt_for(ctrl_expr, genes, baseline, drug_field):
    return (
        f"{PROMPT_INSTRUCTION}\n\n{drug_field}\n\n"
        f"Source: {top_k_sentence(ctrl_expr, genes)}\n\n"
        f"Mean Global prediction: {top_k_sentence(baseline, genes)}\nTarget: "
    )


def drug_nat(smiles):
    return f"Drug name: Candidate_Ligand\nDrug SMILES: {smiles}\nConcentration: 0.5 uM"


def drug_trits(trits):
    return f"Drug name: Candidate_Ligand\nDrug Taegeuk encoding: {trits}\nConcentration: 0.5 uM"


def dump_trits(smis, center_enc):
    """엔진 --dump-trits → 분자별 72자 트릿 문자열."""
    tmp = WS / f"_fmt_in_c{center_enc}.smi"
    tmp.write_text("\n".join(smis) + "\n")
    t0 = time.perf_counter()
    subprocess.run(
        [str(ENGINE), "--score-smiles", str(tmp), "--dump-trits", "--center-encoding", str(center_enc)],
        capture_output=True, text=True, check=True)
    dt = time.perf_counter() - t0
    lines = (tmp.with_suffix(".smi.trits")).read_text().splitlines()
    assert len(lines) == len(smis), f"trits {len(lines)} != {len(smis)}"
    for ln in lines:
        assert len(ln) == 72 and set(ln) <= {"-", "0", "+"}, f"bad trit line: {ln[:20]}… len={len(ln)}"
    return lines, dt


def to_base27(t63):
    out = []
    for i in range(0, len(t63), 3):
        v = TRIT_DIGIT[t63[i]] * 9 + TRIT_DIGIT[t63[i + 1]] * 3 + TRIT_DIGIT[t63[i + 2]]
        out.append(chr(0xE200 + v))
    return "".join(out)


def stage2_scores(texts, genes, ctrl, baseline, dec, g2i):
    from expression_decoder import parse_genes_first, reconstruct

    rows, miss = [], 0
    for txt in texts:
        up, down = parse_genes_first(txt, set(genes))
        _, lfc = reconstruct(up, down, g2i, baseline, ctrl, dec)
        vals = [float(lfc[g2i[g]]) for g in PANEL]
        rows.append({"o1": -statistics.fmean(vals), "n_up": len(up), "n_down": len(down)})
    return rows


def rank_key(rows, smis):
    return sorted(range(len(smis)), key=lambda i: (-rows[i]["o1"], hashlib.sha1(smis[i].encode()).hexdigest()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--chunk", type=int, default=24)
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--model", default=str(P.model_dir), help="CellGemma 디렉터리 (기본: config model_dir)")
    ap.add_argument("--formats", default="I-T3-C3,I-T3-C9,I-T3-C27,I-T3-C12,I-B27")
    args = ap.parse_args()
    t0 = time.perf_counter()

    cand = json.load(open(WS / "cand.json"))
    smis = cand["smiles"][:args.n]
    n = len(smis)

    # Stage 2 리소스
    from expression_decoder import load_decoder, load_control_cell, build_baseline

    dec, md, _ = load_decoder(DATASET)
    genes, ctrl = load_control_cell(DATASET, CELL_IDX)
    missing = [g for g in PANEL if g not in set(genes)]
    assert not missing, f"패널 유전자 없음: {missing}"
    baseline = build_baseline(genes, ctrl, md)
    g2i = {g: i for i, g in enumerate(genes)}
    src = top_k_sentence(ctrl, genes)
    mean_s = top_k_sentence(baseline, genes)

    # 참조: I-NAT = 1차 캐시 (처음 n종)
    nat_recs = [json.loads(l) for l in open(WS / "stage1.jsonl")][:n]
    nat_meta = json.load(open(WS / "stage1_meta.json"))

    # 트릿 덤프 (엔진, ms급)
    t12, dt12 = dump_trits(smis, 12)
    t3, dt3 = dump_trits(smis, 3)
    t2, dt2 = dump_trits(smis, 2)
    t1, dt1 = dump_trits(smis, 1)
    arms = [s[:60] for s in t12]
    print(f"[트릿 덤프] 4종 {dt12 + dt3 + dt2 + dt1:.2f}s (팔 60자 케이스 간 일치: "
          f"{all(a == b[:60] for a, b in zip(arms, (s[:60] for s in t3)))})", flush=True)

    fmts = {}
    for name in args.formats.split(","):
        if name == "I-T3-C3":
            fmts[name] = [drug_trits(a + s[60:61]) for a, s in zip(arms, t1)]
        elif name == "I-T3-C9":
            fmts[name] = [drug_trits(a + s[60:62]) for a, s in zip(arms, t2)]
        elif name == "I-T3-C27":
            fmts[name] = [drug_trits(a + s[60:63]) for a, s in zip(arms, t3)]
        elif name == "I-T3-C12":
            fmts[name] = [drug_trits(s) for s in t12]
        elif name == "I-B27":
            fmts[name] = [drug_trits(to_base27(a + s[60:63])) for a, s in zip(arms, t3)]
        else:
            raise SystemExit(f"알 수 없는 포맷 {name}")

    from mlx_lm import load
    from mlx_lm.generate import batch_generate
    from mlx_lm.sample_utils import make_sampler

    model_path = args.model or str(P.model_dir)
    print(f"[CellGemma] {model_path}", flush=True)
    model, tok = load(model_path)
    sampler = make_sampler(temp=args.temp)

    def run(fmt_prompts, tag):
        wrapped = [tok.encode(f"<bos><|turn>user\n{p}<turn|>\n<|turn>model\n") for p in fmt_prompts]
        ptoks = statistics.mean(len(tok.encode(f"<bos><|turn>user\n{p}<turn|>\n<|turn>model\n")) for p in fmt_prompts)
        texts, t_start = [], time.perf_counter()
        for i in range(0, len(wrapped), args.chunk):
            out = batch_generate(model, tok, prompts=wrapped[i:i + args.chunk],
                                 max_tokens=args.max_tokens, sampler=sampler, verbose=False)
            texts += out.texts
        secs = time.perf_counter() - t_start
        with open(WS / f"stage1_fmt_{tag}.jsonl", "w") as f:
            for i, t in enumerate(texts):
                f.write(json.dumps({"i": i, "smiles": smis[i], "text": t}) + "\n")
        return {"prompt_tokens": round(ptoks), "gen_s": round(secs, 1),
                "s_per_call": round(secs / len(wrapped), 3), "texts": texts}

    # 참조 목적함수 (캐시)
    ref_rows = stage2_scores([r["text"] for r in nat_recs], genes, ctrl, baseline, dec, g2i)
    ref_rank = rank_key(ref_rows, smis)
    ref10 = set(ref_rank[:10])
    ref_unique = len({round(r["o1"], 8) for r in ref_rows})

    out = {"n": n, "panel": PANEL, "objective": "O1 = -mean(lfc[MYC,BCL2,BCL2L1,MCL1])",
           "tiebreak": "sha1(smiles)", "ref_unique": ref_unique, "formats": {}}
    print(f"\n[참조 I-NAT] 캐시({nat_meta['n']}콜 {nat_meta['gen_s']}s = {nat_meta['sec_per_call']}s/콜) · "
          f"O1 고유값 {ref_unique}/{n} (게이트 ≥{n // 2})", flush=True)
    for name, prompts in fmts.items():
        m = run(prompts, name.replace("I-", "").replace("-", ""))
        rows = stage2_scores(m.pop("texts"), genes, ctrl, baseline, dec, g2i)
        rk = rank_key(rows, smis)
        top10 = set(rk[:10])
        ov = len(top10 & ref10)
        # Spearman (전체 n, o1 값)
        def ranks(xs):
            order = sorted(range(len(xs)), key=lambda i: xs[i]); r = [0.0] * len(xs); i = 0
            while i < len(order):
                j = i
                while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
                    j += 1
                for k in range(i, j + 1):
                    r[order[k]] = (i + j) / 2 + 1
                i = j + 1
            return r
        ra, rb = ranks([r["o1"] for r in ref_rows]), ranks([r["o1"] for r in rows])
        ma, mb = statistics.fmean(ra), statistics.fmean(rb)
        rho = (sum((ra[i] - ma) * (rb[i] - mb) for i in range(n))
               / (sum((v - ma) ** 2 for v in ra) ** .5 * sum((v - mb) ** 2 for v in rb) ** .5))
        uniq = len({round(r["o1"], 8) for r in rows})
        ties10 = sum(1 for a, b in zip(rk[:10], rk[1:10]) if rows[a]["o1"] == rows[b]["o1"])
        m.update({"o1_unique": uniq, "degeneracy_gate": uniq >= n // 2,
                  "overlap_C10": ov, "recall@10": round(ov / 10, 2),
                  "jaccard@10": round(ov / (20 - ov), 2), "spearman_vs_NAT": round(rho, 3),
                  "mean_out_tokens": round(statistics.mean(r["n_up"] + r["n_down"] for r in rows)),
                  "top10_ties": ties10,
                  "speedup_vs_NAT_call": round(nat_meta["sec_per_call"] / m["s_per_call"], 2)})
        out["formats"][name] = m
        print(f"{name:10s} ptok {m['prompt_tokens']:5d}  {m['s_per_call']:.2f}s/콜 "
              f"(×{m['speedup_vs_NAT_call']})  고유 {uniq:3d}  ov@10 {ov}  ρ {rho:+.3f}  "
              f"출력 {m['mean_out_tokens']}토큰  동점 {ties10}", flush=True)

    nat_t = {"prompt_tokens": None, "gen_s": nat_meta["gen_s"], "s_per_call": nat_meta["sec_per_call"],
             "o1_unique": ref_unique, "degeneracy_gate": ref_unique >= n // 2,
             "overlap_C10": 10, "recall@10": 1.0, "jaccard@10": 1.0, "spearman_vs_NAT": 1.0,
             "speedup_vs_NAT_call": 1.0}
    out["formats"]["I-NAT"] = nat_t
    json.dump(out, open(WS / "formats.json", "w"), indent=1)
    print(f"\n총 {time.perf_counter() - t0:.0f}s → {WS / 'formats.json'}", flush=True)


if __name__ == "__main__":
    main()
    