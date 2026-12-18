#!/usr/bin/env python3
"""CellGemma Stage 2 ExpressionDecoder — 공식 구현의 numpy 이식 (torch 불필요).

근거 스펙: `spec/cellgemma-official-pipeline.md` (= 로컬 README Getting Started).
- 특징(유전자당 12차원) = [is_up, rank, len(up), len(down)] + task one-hot 8차원(마지막=1)
- 디코더 입력 = 특징 12 + baseline 발현 1 = 13 → BatchNorm1d(13, eval) → 13→32→32→32→1 + ReLU
- 출력: x>0 → x, else ctrl_safe·(exp(clamp(x/ctrl_safe, max=88))−1), +1e-6
- 복원: predicted_expr = baseline + residual_vec, LFC = predicted_expr − ctrl_expr

사용: python3 expression_decoder.py (단독 실행 시 셀프테스트)
"""
import json
import struct
from pathlib import Path

import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline_paths as P

MODEL_DIR = P.model_dir
TASK_OH = [0.0] * 7 + [1.0]  # mean_global 잔차 과제 one-hot (공식: [0]*7+[1])
BN_EPS = 1e-5  # torch BatchNorm1d 기본 eps
OUT_EPS = 1e-6


def load_safetensors(path: Path) -> dict:
    """safetensors → numpy (외부 패키지 불필요. BF16은 f32로 상위 16비트 패딩)."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        blob = f.read()
    out = {}
    for k, v in header.items():
        if k == "__metadata__":
            continue
        dt, shape = v["dtype"], v["shape"]
        a, b = v["data_offsets"]
        raw = blob[a:b]
        if dt == "BF16":
            u = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
            arr = u.view(np.float32).reshape(shape)
        elif dt == "F32":
            arr = np.frombuffer(raw, dtype=np.float32).reshape(shape)
        elif dt == "F16":
            arr = np.frombuffer(raw, dtype=np.float16).reshape(shape)
        elif dt == "F64":
            arr = np.frombuffer(raw, dtype=np.float64).reshape(shape)
        elif dt == "I64":
            arr = np.frombuffer(raw, dtype=np.int64).reshape(shape)
        else:
            raise ValueError(f"미지원 dtype {dt}")
        out[k] = np.array(arr, dtype=np.float32)
    return out


class ExpressionDecoder:
    """순서: BN→(Lin+ReLU)×3→Lin."""

    def __init__(self, weights: dict, max_exp_arg: float = 88.0):
        self.max_exp_arg = max_exp_arg
        self.bn_w, self.bn_b = weights["bn0.weight"], weights["bn0.bias"]
        self.rm, self.rv = weights["bn0.running_mean"], weights["bn0.running_var"]
        self.lin = [
            (weights["mlp.1.weight"], weights["mlp.1.bias"]),
            (weights["mlp.3.weight"], weights["mlp.3.bias"]),
            (weights["mlp.5.weight"], weights["mlp.5.bias"]),
            (weights["mlp.7.weight"], weights["mlp.7.bias"]),
        ]

    def forward(self, feats: np.ndarray, ctrl: np.ndarray) -> np.ndarray:
        """feats (N,12) float32, ctrl (N,) baseline 발현 → 잔차 delta (N,).

        공식 Sequential = [BN, Linear, ReLU, Linear, ReLU, Linear, ReLU, Linear] —
        BN 직후 ReLU가 아니라 Linear 다음에 ReLU가 온다(2026-12-17 디버그)."""
        x = np.concatenate([feats, ctrl[:, None]], axis=1)
        x = (x - self.rm) / np.sqrt(self.rv + BN_EPS) * self.bn_w + self.bn_b
        for i, (w, b) in enumerate(self.lin):
            x = x @ w.T + b
            if i < len(self.lin) - 1:
                x = np.maximum(x, 0.0)
        x = x.ravel()
        ctrl_safe = ctrl - np.where(x >= 0, OUT_EPS, -OUT_EPS)
        t = np.clip(x / ctrl_safe, None, self.max_exp_arg)
        neg = ctrl_safe * (np.exp(t) - 1.0)
        return np.where(x > 0, x, neg) + OUT_EPS


def load_decoder(name: str) -> tuple[ExpressionDecoder, dict, dict]:
    """decoders/<name>/ 로드. 반환: (decoder, mean_deltas(대문자 키), config)."""
    d = P.cellgemma_resource(f"decoders/{name}")
    cfg = json.loads((d / "config.json").read_text())
    dec = ExpressionDecoder(load_safetensors(d / "model.safetensors"))
    md = {k.upper(): float(v) for k, v in json.loads((d / "mean_delta_global.json").read_text()).items()}
    return dec, md, cfg


def load_control_cell(dataset: str, cell_idx: int = 0, model_dir: Path | None = None):
    """controls_sample.json → (genes 대문자, ctrl_expr, baseline). 공식 load_control_cell과 동일."""
    model_dir = model_dir or P.cellgemma_resource("controls_sample.json").parent
    controls = json.loads((model_dir / "controls_sample.json").read_text())[dataset]
    genes = [g.upper() for g in controls["genes"]]
    cell = controls["cells"][cell_idx]
    ctrl = np.array(cell["expression"], dtype=np.float32)
    return genes, ctrl


def build_baseline(genes: list[str], ctrl: np.ndarray, mean_deltas: dict) -> np.ndarray:
    mv = np.array([mean_deltas.get(g, 0.0) for g in genes], dtype=np.float32)
    return np.maximum(0.0, ctrl + mv)


def parse_genes_first(text: str, gene_set: set[str]) -> tuple[list[str], list[str]]:
    """+/- 토큰 파싱, 미지 유전자 폐기, **중복은 첫 등장만 유지**(Google Cloud 가이드)."""
    up, down, seen = [], [], set()
    for t in text.split():
        if (t.startswith("+") or t.startswith("-")) and len(t) > 1:
            g = t[1:].upper()
            if g in gene_set and g not in seen:
                seen.add(g)
                (up if t.startswith("+") else down).append(g)
    return up, down


def reconstruct(
    up: list[str], down: list[str], gene_to_idx: dict, baseline: np.ndarray, ctrl: np.ndarray, dec: ExpressionDecoder
) -> tuple[np.ndarray, np.ndarray]:
    """공식 reconstruct: 특징 구성 → 디코더 → predicted_expr, LFC(=expr−ctrl)."""
    residual = np.zeros_like(baseline)
    if up or down:
        feats, ctrl_vals, idxs = [], [], []
        for is_up, g_list in ((1.0, up), (0.0, down)):
            for rank, g in enumerate(g_list):
                i = gene_to_idx[g]
                feats.append([is_up, float(rank), float(len(up)), float(len(down))] + TASK_OH)
                ctrl_vals.append(baseline[i])
                idxs.append(i)
        deltas = dec.forward(np.array(feats, dtype=np.float32), np.array(ctrl_vals, dtype=np.float32))
        residual[np.array(idxs)] = deltas
    predicted = baseline + residual
    return predicted, predicted - ctrl


def predict_text(text: str, dataset: str, cell_idx: int = 0) -> dict:
    """Stage 1 출력 텍스트 → (predicted_expr, LFC, up/down 목록). Stage 2 전체."""
    dec, md, _ = load_decoder(dataset)
    genes, ctrl = load_control_cell(dataset, cell_idx)
    baseline = build_baseline(genes, ctrl, md)
    g2i = {g: i for i, g in enumerate(genes)}
    up, down = parse_genes_first(text, set(genes))
    expr, lfc = reconstruct(up, down, g2i, baseline, ctrl, dec)
    return {"expr": expr, "lfc": lfc, "up": up, "down": down, "baseline": baseline, "ctrl": ctrl}


if __name__ == "__main__":
    # 셀프테스트: tahoe 셀 0, 합성 Stage 1 출력(상위 300 상향/다음 300 하향)
    dec, md, cfg = load_decoder("tahoe")
    genes, ctrl = load_control_cell("tahoe", 0)
    baseline = build_baseline(genes, ctrl, md)
    order = np.argsort(baseline)[::-1]
    up = [genes[i] for i in order[:300]]
    down = [genes[i] for i in order[300:600]]
    expr, lfc = reconstruct(up, down, {g: i for i, g in enumerate(genes)}, baseline, ctrl, dec)
    print(f"config input_dim={cfg['input_dim']} hidden={cfg['hidden_dims']} / genes={len(genes)}")
    print(f"expr 범위 [{expr.min():.4f}, {expr.max():.4f}] 음수 {int((expr < 0).sum())}개")
    print(f"LFC up평균 {lfc[[g in up for g in genes]].mean():+.4f} down평균 {lfc[[g in down for g in genes]].mean():+.4f}")
    # 중복은 첫 등장만 유지 + 미지 유전자 폐기. 주의: ZZZ3는 실제 유전자라 tahoe
    # 유전자집합(19,720)에 포함된다 — 미지 폐기 검증에는 가짜 이름을 써야 한다.
    dup = parse_genes_first("+GAPDH +GAPDH -MYC +GAPDH +NOT_A_GENE_999", set(genes))
    assert dup == (["GAPDH"], ["MYC"]), dup
    print("중복 첫 등장 규칙 OK:", dup)
    