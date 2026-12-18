# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = []
# ///
# 예제: Python app — taegeuk_bio 패키지로 태극 엔진 호출
#
# 실행: cd taegeuk-bio-engine/python && env -u PYTHONPATH python3 examples/python_app_example.py
# (빌드 선행: cd taegeuk-bio-engine && RUSTC_WRAPPER= cargo build --release)

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # taegeuk_bio 임포트 경로
from taegeuk_bio import TaegeukEngine  # noqa: E402

eng = TaegeukEngine()
print(f"taegeuk-bio-engine v{eng.version}")

# 1) SMILES → 72트릿 (결정론적 인코딩 규칙)
trits = eng.smiles_to_trits("CC(=O)Oc1ccccc1C(=O)O")  # aspirin
print("aspirin 72트릿 앞 12:", trits[:12])

# 2) 배치 채점 — fitness(청정도 축)·effect(경보 tristate) 채널 동시 산출
drugs = [
    "CC(=O)Oc1ccccc1C(=O)O",                    # aspirin
    "CN1C=NC2=C1C(=O)N(C)C(=O)N2C",             # caffeine
    "OC(=O)Cc1ccc(O)cc1",                       # 파라세타몰 대사체
    "c1ccc2c(c1)[nH]c1ccccc12",                 # carbazole (경보 구조 예)
]
fit, eff = eng.score_batch(drugs)
for d, f, e in zip(drugs, fit, eff):
    print(f"  {d:40s} fitness={f:5d}  effect={e:4d}")

# 3) 대용량 배치 성능 (예: PKIS2/ZINC 후보 100만)
# 기본값: repo 루트 기준 data/pkis2 (인자로 다른 SMILES 파일 지정 가능)
big = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[3] / "data/pkis2/zinc_candidates_1000000.smi"
if big.exists():
    smis = [l.strip() for l in big.open() if l.strip()]
    eng.score_batch(smis[:5000])  # 워밍업
    t0 = time.time()
    f, e = eng.score_batch(smis)
    dt = time.time() - t0
    print(f"100만 배치: {dt:.2f}s → {len(f)/dt:.0f}분자/초")
else:
    print("(100만 파일 없음 — 생략)")
    