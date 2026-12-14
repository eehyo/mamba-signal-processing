# Phase 2 T5 · 모델 실험 재현 (jeehyo 담당 부분)

이 문서는 Phase 2 T5에서 jeehyo가 맡은 부분만 재현하는 방법을 적는다.

- 1D CNN baseline (20 epoch, 보조 60 epoch)과 Mamba Spiral inward·Column 추가 학습
- 모델 없는 보조 신호 분석 (F1–F6)
- 검증 split 기준 예측·Δ 분석과 그림 (F0, F7–F17)
- 공식 테스트셋 평가와 그림 (T1–T5), 절차는 [FINAL_PROTOCOL.md](FINAL_PROTOCOL.md)

스캔 분석과 Mamba 주 학습(`d_conv=4`, `d_conv=1`)은 다른 팀원이 맡았다. [README.md](README.md), [PROTOCOL.md](PROTOCOL.md)를 본다. 결과 해석은 [RESULTS_EXPLAINED.md](RESULTS_EXPLAINED.md)에 있다.

## 1. 준비

- Python 3.10과 [mamba_starter/requirements.txt](../mamba_starter/requirements.txt)의 패키지가 필요하다. requirements.txt에는 Python 3.12로 적혀 있지만, 실제 실행 기록은 다음과 같다.
  - 추가 학습(CNN, inward, Column): Python 3.10.19, torch 2.13.0+cu130 (각 실행의 `config.json`)
  - 아래 재현 확인: Python 3.10.16, torch 2.7.1+cu126
- GPU는 Mamba 학습에만 쓴다. CNN 학습과 테스트 평가는 CPU에서 돈다.
- 데이터는 [README.md](README.md)의 "데이터와 실행"에 있는 명령으로 `phase2_t5/data/FashionMNIST/raw/`에 받는다.

## 2. 입력

| 입력 | 위치 | 저장소 포함 |
|---|---|---|
| Mamba `d_conv=4` 체크포인트, 5개 스캔 × seed 0·1·2 | `checkpoints/` (+ `manifest.json` 해시) | 예 |
| Mamba `d_conv=1` 체크포인트, 5개 스캔 × seed 0·1·2 | `checkpoints-dconv1/` (+ `manifest.json` 해시) | 예 |
| jeehyo가 학습한 체크포인트: CNN 20 epoch (7개 스캔), CNN 60 epoch (6개 스캔), Mamba Spiral inward·Column, 모두 seed 0·1·2 | `checkpoints-extra/` (+ `manifest.json` 해시) | 예 |

`checkpoints-extra/`는 학습 때의 `outputs/` 폴더 구조를 그대로 따른다. 각 실행의 `best.pt`, `config.json`, `summary.json`, `validation.json`, `history.json`이 들어 있다. 학습 split 인덱스를 담은 `split.json`은 `split_seed 42`로 다시 만들어지고 분석 코드가 읽지 않아서 뺐다. `best.pt`와 `config.json`에 남은 `data_root`, `out` 경로는 학습한 컴퓨터의 경로이고, 재현할 때는 쓰지 않는다. 해시는 [FINAL_PROTOCOL.md](FINAL_PROTOCOL.md) 부록과 같다(Column 6개는 프로토콜 작성 뒤에 학습해서 부록에 없다).

## 3. 재현 순서

저장소 루트에서 시작한다. 각 단계는 앞 단계의 결과를 읽으므로 순서대로 실행한다.

```bash
PY=python        # 다른 환경이면 그 python 경로. run_*.sh는 PYTHON 환경변수를 읽는다.

# 공개 체크포인트를 학습 출력 위치(phase2_t5/outputs/)에 복사한다.
# 그러면 (c)의 학습 스크립트는 끝난 실행으로 보고 건너뛴다. 재학습하려면 이 줄을 빼고 실행한다.
mkdir -p phase2_t5/outputs && cp -r phase2_t5/checkpoints-extra/t5-* phase2_t5/outputs/

cd mamba_starter

# (a) 공개 Mamba 체크포인트를 분석용 폴더(outputs/t5-mamba-validation)로 연결
#     manifest.json 해시와 저장된 검증 점수를 확인한다. 이후 단계가 이 폴더를 읽는다.
$PY import_t5_checkpoints.py

# (b) 모델 없는 신호 분석 F1–F6 (학습 split 60,000장, 약 1.5분)과 도식 F0
$PY t5_local_analysis.py
$PY t5_concept_figure.py

# (c) 추가 학습: 설정은 run_t5.sh와 같다 (14×14 t5_bilinear, 20 epoch, split/permutation seed 42)
#     체크포인트를 복사했다면 모두 "skip ... (done)"으로 끝난다.
bash ../phase2_t5/run_t5_extra.sh cnn       # 1D CNN, 6개 스캔 × seed 3개 (CPU)
bash ../phase2_t5/run_t5_extra.sh cnn60     # 보조: 최대 60 epoch, 5 epoch 개선 없으면 중단 (CPU, 약 25분)
bash ../phase2_t5/run_t5_extra.sh inward    # Mamba Spiral inward, seed 3개 (GPU, seed당 약 2시간)
bash ../phase2_t5/run_t5_extra.sh column    # Mamba Column (GPU) + CNN Column (CPU)

# (d) 검증 split 분석: 설정 확인, 예측 저장, Δ 분석, 그림 F7–F17
bash ../phase2_t5/run_on_checkpoints.sh --once
$PY t5_cnn_epochs.py                        # F7b: CNN 20 vs 60 epoch

# (e) 공식 테스트 평가 (FINAL_PROTOCOL.md를 바꾸지 않고 한 번만)
bash ../phase2_t5/run_t5_test.sh            # 체크포인트 75개 평가 (CPU), 결과마다 프로토콜 SHA-256 기록
$PY t5_test_summary.py                      # 표: results/model-test/
$PY t5_test_figures.py                      # 그림: figures/test/T1–T5
```

- `inward`는 seed 0·1·2를 GPU `0 1 0`에서, `column`은 GPU `1 1 1`에서 돌린다. GPU가 하나면 `INWARD_GPUS="0 0 0"`, `COLUMN_GPUS="0 0 0"`을 앞에 붙인다.
- `run_t5_extra.sh`, `run_t5_test.sh`는 끝난 실행을 건너뛰므로 중단된 뒤 다시 실행해도 된다.
- [RESULTS_EXPLAINED.md](RESULTS_EXPLAINED.md) 5장의 명령은 `t5_delta_analysis.py`를 (a)보다 먼저 실행한다. 새로 받은 저장소에서는 체크포인트 폴더가 아직 없어서 실패하므로 위 순서를 따른다. Δ 분석은 (d)의 `run_on_checkpoints.sh` 안에서 실행된다.

## 4. 결과 위치

| 단계 | 표 (저장소에 커밋됨) | 그림 |
|---|---|---|
| (b) 신호 분석 | `results/train-local/` | `figures/F1`–`F6`, `F0` |
| (d) 검증 분석 | `results/model-validation/`, `results/delta-analysis/` | `figures/F7`–`F17` |
| (e) 테스트 평가 | `results/model-test/` | `figures/test/T1`–`T5` |

## 5. 재현 확인 (2026-12-14)

- `checkpoints-extra/`의 체크포인트 39개가 [FINAL_PROTOCOL.md](FINAL_PROTOCOL.md) 부록의 SHA-256과 일치한다.
- `import_t5_checkpoints.py`: 공개 Mamba 체크포인트 15개의 해시와 검증 점수가 일치한다.
- 이 브랜치를 새로 클론하고 3단계의 체크포인트 복사, (a), (e)를 실행했다. 체크포인트 75개를 모두 다시 평가했고, `results/model-test/`의 7개 파일이 커밋된 것과 바이트 단위로 같았다.
- 같은 실행에서 `figures/test/` 그림 5개 중 T2–T5는 픽셀까지 같았다. T1은 픽셀 0.02%가 달랐는데, 원본은 Matplotlib 3.10.9, 재생성은 3.10.3으로 그려서 생긴 글자 렌더링 차이로 보인다.
- (c)의 재학습은 다시 돌리지 않았다. `train.py`는 seed를 고정하고 결정적 연산을 켜지만(`warn_only=True`), torch 버전이나 GPU가 다르면 재학습한 체크포인트의 수치가 조금 다를 수 있다. 공개 체크포인트를 쓰면 이 차이가 생기지 않는다.
