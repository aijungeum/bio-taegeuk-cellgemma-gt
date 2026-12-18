# taegeuk_bio — 태극 바이오 엔진 Python 바인딩 (ctypes, cdylib 로드)
#
# 사용:
#   from taegeuk_bio import TaegeukEngine
#   eng = TaegeukEngine()                 # 라이브러리 자동 탐색
#   trits = eng.smiles_to_trits("CC(=O)Oc1ccccc1C(=O)O")
#   fit, eff = eng.score_batch(["CCO", "c1ccc(Nc2ncnc3[nH]c(=O)cc23)cc1"])
#

import ctypes
import os
from pathlib import Path

_ENGINE_NAME = "taegeuk_bio_engine"


def _default_search_dirs() -> list[str]:
    """라이브러리 탐색 경로 — 환경변수 → 워크스페이스 target/release → 패키지 인접."""
    here = Path(__file__).resolve()
    ws_release = here.parent.parent / "target" / "release"          # taegeuk-bio-engine/target/release
    ws_release2 = here.parent.parent.parent / "target" / "release"  # workspace 루트
    pkg_adjacent = here.parent.parent / "target" / "release"
    env_dir = os.environ.get("TBE_ENGINE_DIR", "")
    return [env_dir, str(ws_release), str(ws_release2), str(pkg_adjacent)]


_SEARCH_DIRS = _default_search_dirs()
_EXT = {"darwin": ".dylib", "linux": ".so", "win32": ".dll"}


class EngineNotFound(Exception):
    """taegeuk_bio_engine 동적 라이브러리를 찾지 못했다. 빌드 방법 안내와 함께 발생."""


class TaegeukEngine:
    """태극 바이오 엔진 바인딩. 채널 분리 점수(fitness·effect) 배치 채점."""

    def __init__(self, lib_path: str | None = None, center_case: int = 2):
        self.center_case = center_case
        self.lib = self._load(lib_path)
        self._bind()

    @staticmethod
    def _candidates() -> list[Path]:
        ext = _EXT.get(os.sys.platform if os.sys.platform != "linux2" else "linux", ".so")
        name = f"lib{_ENGINE_NAME}{ext}"
        cands = []
        for d in _SEARCH_DIRS:
            if d:
                cands.append(Path(d) / name)
        # 개발 배치: taegeuk-bio-engine/python → ../../target/release
        cands.append(Path(__file__).resolve().parent.parent / "target" / "release" / name)
        return cands

    def _load(self, lib_path: str | None) -> ctypes.CDLL:
        candidates = [Path(lib_path)] if lib_path else self._candidates()
        for p in candidates:
            if p and Path(p).exists():
                return ctypes.CDLL(str(p))
        tried = "\n  ".join(str(p) for p in candidates if p)
        raise EngineNotFound(
            f"[taegeuk_bio] 엔진 라이브러리({_ENGINE_NAME})를 찾지 못했다.\n"
            f"  확인한 경로:\n  {tried}\n"
            f"  빌드: cd taegeuk-bio-engine && RUSTC_WRAPPER= cargo build --release\n"
            f"  또는 TBE_ENGINE_DIR 환경변수에 target/release 디렉터리를 지정하세요."
        )

    def _bind(self) -> None:
        self.lib.tbe_version.restype = ctypes.c_char_p
        self.version = self.lib.tbe_version().decode()
        self.lib.tbe_smiles_to_trits.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int8)]
        self.lib.tbe_smiles_to_trits.restype = ctypes.c_int
        self.lib.tbe_score_batch.argtypes = [ctypes.c_char_p, ctypes.c_size_t,
                                             ctypes.POINTER(ctypes.c_int32),
                                             ctypes.POINTER(ctypes.c_int32), ctypes.c_size_t]
        self.lib.tbe_score_batch.restype = ctypes.c_int

    def smiles_to_trits(self, smiles: str) -> list[int]:
        out = (ctypes.c_int8 * 72)()
        rc = self.lib.tbe_smiles_to_trits(smiles.encode(), self.center_case, out)
        if rc != 0:
            raise ValueError(f"SMILES 파싱 실패(rc={rc}): {smiles!r}")
        return list(out)

    def score_batch(self, smiles_list: list[str]) -> tuple[list[int], list[int]]:
        """배치 채점 → (fitness, effect) 리스트. 빈 입력은 ([], []) 반환."""
        if not smiles_list:
            return [], []
        blob = ("\n".join(smiles_list) + "\n").encode()
        n = len(smiles_list)
        fit = (ctypes.c_int32 * n)()
        eff = (ctypes.c_int32 * n)()
        rc = self.lib.tbe_score_batch(blob, len(blob), fit, eff, n)
        if rc != 0:
            raise RuntimeError(f"배치 채점 실패(rc={rc}) — 로그 참조")
        return list(fit), list(eff)
    