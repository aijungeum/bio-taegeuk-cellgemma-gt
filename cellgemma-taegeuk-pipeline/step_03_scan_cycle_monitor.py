# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["numpy", "pyarrow", "pandas", "scipy"]
# ///
# 순차계획 단계1 사이클 모니터: 새 세포주 완료마다 decode_cells.py 증분 실행 →
# <scan_dir>/percell_notes.jsonl에 특이사항 누적. 50종 완료 또는 스캔 종료 시 자동 종료.

import json
import subprocess
import sys
import time
from pathlib import Path

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline_paths as P

ROOT = P.ROOT
SCANDIR = P.scan_dir
NOTES = SCANDIR / "percell_notes.jsonl"
MTX = P.cache_dir / "metrics_8cells.json"
ROOTD = P.tahoe_dir
PIPE_DIR = ROOT / "cellgemma-taegeuk-pipeline"


def organs():
    import os
    prev = os.getcwd()
    os.chdir(ROOTD)
    clm = pq.read_table("metadata/cell_line_metadata.parquet").to_pandas()
    os.chdir(prev)
    col = next(c for c in clm.columns if c.lower() == "organ")
    ncol = next(c for c in clm.columns if c.lower() in ("cell_name", "cel_name", "name"))
    return dict(zip(clm[ncol], clm[col]))


def noted():
    if not NOTES.exists():
        return set()
    return {json.loads(l)["cell"] for l in NOTES.read_text().splitlines() if l.strip()}


ORG = None
CYCLE_LOG = SCANDIR / "cycle_log.txt"


def cycle():
    global ORG
    if ORG is None:
        ORG = organs()
    r = subprocess.run(
        ["env", "-u", "PYTHONPATH", "uv", "run", "--python", "3.12",
         str(PIPE_DIR / "step_04_decode_cells.py")],
        capture_output=True, text=True, timeout=3600, cwd=str(PIPE_DIR))
    if r.returncode != 0:
        print(f"[decode 실패 rc={r.returncode}] {r.stderr[-500:]}", flush=True)
        with open(CYCLE_LOG, "a") as f:
            f.write(f"[{time.strftime('%m-%d %H:%M')}] decode 실패 rc={r.returncode}: "
                    f"{r.stderr[-300:]}\n")
        return
    m = json.loads(MTX.read_text())
    have = noted()
    for cell, v in m["per_cell"].items():
        if cell in have:
            continue
        flags = []
        if v["taegeuk"] <= 0:
            flags.append("태극양성붕괴")
        if v["cellgemma"] > v["taegeuk"]:
            flags.append("CG우세")
        if v["cellgemma"] <= 0.01:
            flags.append("CG붕괴")
        if v["n"] < 900:
            flags.append(f"n짧음{v['n']}")
        note = {"cell": cell, "organ": ORG.get(cell) or ORG.get(cell.replace("_", "/"), "?"),
                "n": v["n"],
                "taegeuk": v["taegeuk"], "cellgemma": v["cellgemma"],
                "combined": v["combined"], "flags": flags,
                "ts": time.strftime("%m-%d %H:%M")}
        with open(NOTES, "a") as f:
            f.write(json.dumps(note, ensure_ascii=False) + "\n")
        print(f"[노트] {cell}({note['organ']}) 태극{v['taegeuk']:+.3f} CG{v['cellgemma']:+.3f} "
              f"결합{v['combined']:+.3f} {' '.join(flags) or '정상'}", flush=True)


if __name__ == "__main__":
    while True:
        try:
            cycle()
        except Exception as e:
            print(f"[사이클 오류] {e}", flush=True)
        done = sum(1 for f in SCANDIR.glob("*.jsonl") if sum(1 for _ in open(f)) >= 1130)
        print(f"[상태] 완료 {done}/50 · 노트 {len(noted())}", flush=True)
        if done >= 50:
            print("[모니터 종료] 50/50 완료", flush=True)
            break
        scan_alive = subprocess.run(["pgrep", "-f", "step_03_full_scan_cells"],
                                    capture_output=True).returncode == 0
        if not scan_alive:
            print("[모니터 종료] 스캔 프로세스 없음 — 스캔 재기동 후 모니터도 재기동 필요", flush=True)
            break
        time.sleep(420)
        