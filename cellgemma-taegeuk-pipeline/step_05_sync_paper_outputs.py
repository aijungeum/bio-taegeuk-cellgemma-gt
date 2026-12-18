# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = []
# ///

# 산출물 관리: 논문에 인용되는 산출물만 추가 복사 
# 사용: python3 cellgemma-taegeuk-pipeline/sync_paper_outputs.py

import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAPER = ROOT / "paper"
LIMIT = 1_000_000  # 1MB


def collect_refs() -> tuple[list[Path], list[Path]]:
    """논문 md에서 output/ 파일 경로 추출 (중괄호 확장 표기 포함).

    반환: (존재하는 경로, 누락된 경로) — 누락은 생산 미완료 표시로 함께 보고한다."""
    tokens = set()
    for md in PAPER.glob("*.md"):
        t = md.read_text()
        for m in re.finditer(r'output/[\w./-]+\.(?:jsonl|json|csv|parquet|tsv)', t):
            tokens.add(m.group(0))
        for m in re.finditer(r'(output/[\w/-]+)/\{([^}]+)\}', t):
            base = m.group(1)
            for name in m.group(2).split(","):
                name = name.strip().strip('`')
                if name:
                    tokens.add(f"{base}/{name}")
    cited = [ROOT / tok for tok in sorted(tokens)]
    return [p for p in cited if p.is_file()], [p for p in cited if not p.is_file()]


def main() -> None:
    dest = PAPER / "result"
    dest.mkdir(parents=True, exist_ok=True)
    cited, missing = collect_refs()
    copied, skipped_size = [], []
    for src in cited:
        rel = src.relative_to(ROOT)
        size = src.stat().st_size
        if size > LIMIT:
            skipped_size.append((rel, size))
            continue
        target = dest / src.relative_to(ROOT / "output")
        target.parent.mkdir(parents=True, exist_ok=True)
        # 실제 내용을 복사
        shutil.copyfile(src, target)
        copied.append((rel, size))
    for rel, size in copied:
        print(f"  복사 {size/1e3:8.1f}KB  {rel}")
    for rel, size in skipped_size:
        print(f"  제외 {size/1e6:8.2f}MB  {rel} (1MB 초과)")
    total = sum(s for _, s in copied)
    print(f"\n→ {len(copied)}개 복사 · 합계 {total/1e3:.0f}KB → {dest.relative_to(ROOT)}")
    if missing:
        print("[논문 인용 누락] 다음 파일이 아직 없다 — 생산 후 다시 실행:")
        for p in missing:
            print(f"  ✗ {p.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
