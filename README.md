# bio-taegeuk-cellgemma-gt

태극 이중진법 바이오 채점 엔진 × CellGemma 전수 GT 검증 — 50세포주 확정 연구

* **Papers:** [한국어 논문](./paper/bio-taegeuk-cellgemma-gt.md) | [English Paper](./paper/bio-taegeuk-cellgemma-gt-en.md)

## 핵심 결론 (논문 초록 요약)

1. **보편성** — 단일 고정 가중치로 50세포주 전수 수행, 유효 검정(n≥300) 49종 100% 양성
   (평균 ρ +0.082 · SD 0.023), 13조직·정상 유래 포함. 1종(NCI-H596)은 Tahoe GT 유효 조건
   n=46<300으로 통계 판정 불가(L1000 재검증도 표본 부족).
2. **속도** — 10⁷ 후보 전수 채점 13초(771,284분자/초). CellGemma 콜을 1/88로 줄여
   워크스테이션(Apple Mac Studio M5 Ultra) 단일 기기에서 10⁷ 스크리닝 77일 → 21시간(88×).
3. **품질** — A549 1,125조건에서 태극 effect ρ +0.100 vs CellGemma +0.095 (동급, LLM 비용 0).
4. **원리** — 경보 플래그×나선팔 tristate 규칙이 유일한 양성 결합 — 효과 정의 3종·프로토콜
   변화에서도 부호 보존.

## 논문

- `paper/` — 정식 논문(`bio-taegeuk-cellgemma-gt.md`) · 인용 산출물 복사본(`paper/result/`, 1MB 이하)

## 빠른 시작

```bash
./run.sh smoke        # 1분 내 약식 점검: 경로·엔진·바인딩
./run.sh all          # 전체 파이프라인 (스캔 ~11h)
./run.sh step 2       # 단계별: 1=경로 2=엔진 3=스캔 4=디코딩 5=분석
```

환경변수: `config/pipeline.toml` 모델, 데이터 위치 지정. 단계 2 기본 입력은 50k
(`PKIS2_LARGE` 환경변수로 100만 등 확장).

## 모델

`model/cellgemma-e4b`(원본 bf16) 단일 변형 — mlx_lm이 직접 로드하며 Stage 2 디코더·
컨트롤 자원도 같은 디렉터리에서 제공됩니다.

## 구조

```
taegeuk-bio-engine/           Rust 엔진 (workspace 3멤버)
  core/                       taegeuk-bio-core rlib
  cli/                        taegeuk-bio-cli 실행 app (CellGemma bridge 포함)
  python/                     cdylib 바인딩 + taegeuk_bio 패키지 (ctypes)

cellgemma-taegeuk-pipeline/   스캔·디코딩·퍼널·게이트·L1000 Python 파이프라인
  example/                    퀵스타트 예제 (일반 사용자용 — 엔진×CellGemma 미니 흐름, 12s)

data/                         참조 데이터
model/                        CellGemma 모델 링크: e4b 원본 (bf16 직접 로드 + 디코더·컨트롤 자원)
output/                       파이프라인 빌드 산출
output/cache/                 원본 캐시 링크 (빌드·분석 중간산물 — 이관전 case1)
paper/                        정식 논문
paper_sub/                    중간 논문·README 주석 (부연 자료)
```

## 예제 앱 2종 + 속도 실측 (1분 약식, 2026-12-18)

| 앱 | 처리량(100만 후보) | 판정 |
|---|---|---|
| Python 바인딩 (`python/examples/python_app_example.py`) | **~623만/초** | 바인딩 표준 (smoke 점검·임베딩용) |
| Rust CLI (`python/examples/rust_app_example.md`) | ~409만/초 (기동 0.24s 포함) | 파이프라인 실사용 (subprocess 호출)·배치 산출 |

## 빌드

```bash
cd taegeuk-bio-engine && RUSTC_WRAPPER= cargo build --release
```

## 라이선스·저자

KYG <aijungeum.com><aijungeum@gmail.com> — MIT 