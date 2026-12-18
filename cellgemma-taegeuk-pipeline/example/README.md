# example/ — 태극 엔진 × CellGemma 퀵스타트 

태극 엔진과 CellGemma를 함께 쓰는 가장 짧은 예제입니다. 본 파이프라인(step_01~05)의
전체 데이터(Tahoe-100M·GT 캐시) 없이, **model/ 링크와 빌드된 엔진만**으로
"분자 채점 → 상위 선별 → 유전자 반응 예측 → 발현 복원" 흐름을 체험합니다.

## 실행

```bash
# 1) 엔진 빌드 (최초 1회 — 레포 루트에서)
./run.sh smoke

# 2) 퀵스타트 실행
cd cellgemma-taegeuk-pipeline
env -u PYTHONPATH uv run example/cellgemma_quickstart.py
```

소요: 약 1분 (모델 로드 ~30초 + 생성 ~30초).

## 무엇을 보여주나

| 단계 | 내용 | 비용 |
|---|---|---|
| [1] 태극 엔진 채점 | SMILES → 72트릿 인코딩 → fitness(청정도)·effect(경보) 6열 산출 | ms급, LLM 불필요 |
| [2] 태극 퍼널 | effect 상위 TOP_K만 선별 — **CellGemma 호출을 줄이는 지점** | 0 |
| [3] CellGemma Stage 1 | LLM이 약물의 유전자 반응(+상향/−하향 목록) 생성 | LLM 콜당 수 초 |
| [4] Stage 2 디코더 | 생성 텍스트 → 발현 log2FC 복원 → 상향/하향 TOP 유전자 | 수십 ms |

## 파일

- `cellgemma_quickstart.py` — 단일 스크립트 예제 (입력 약물은 상단 `DRUGS`에서 교체)

## 모델

`model/cellgemma-e4b`(원본 bf16) 하나만 사용 — mlx_lm이 직접 로드하며 디코더·컨트롤
자원(decoders/, controls_sample.json)도 같은 디렉터리에서 제공됩니다.

## 주의

- LLM은 확률적(temp 0.7)이라 실행마다 유전자 목록이 조금씩 다릅니다 — 이 예제는
  흐름 체험용이고, 정밀 비교·논문 수치는 본 파이프라인(`./run.sh step 3~5`)을 사용합니다.
- model/ 링크가 없으면 `./run.sh step 1`이 안내합니다: `model/cellgemma-e4b-MLX-8bit`
  (추론용 양자화)과 `model/cellgemma-e4b`(디코더·컨트롤 자원) 두 심볼릭 링크.
- 엔진 채점만 필요하면 Stage 1~4 없이 `taegeuk-bio-engine/python/examples/python_app_example.py`가
  더 가볍습니다.