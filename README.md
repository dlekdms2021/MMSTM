# MMSTM

MMSTM의 목표는 골프 스윙 영상에서 8개 주요 이벤트가 발생하는 프레임을 찾는 것입니다. 이벤트 경계에서는 자세와 움직임의 변화가 미세하며, 영상의 시각적 정보와 관절 움직임이 서로 다른 단서를 제공합니다. 이를 위해 프레임과 관절 정보를 결합하고, 여러 시간 간격의 움직임을 함께 분석합니다.

## 체크포인트와 가중치

GitHub의 일반 Git 파일 크기 제한 때문에 `best.pt` 12개와 사전학습 가중치 2개는 [체크포인트 Release](https://github.com/dlekdms2021/MMSTM/releases/tag/golfdb-best-checkpoints-v1)에 원본 파일로 제공합니다. `release_assets.json`에는 각 파일의 저장 경로, 크기, SHA-256 해시가 기록되어 있습니다. Release의 `SHA256SUMS`에서도 해시를 확인할 수 있습니다.

저장소 루트에서 다음 명령으로 필요한 위치에 내려받고 해시를 확인할 수 있습니다.

```bash
python scripts/release_assets.py download
```

RGB-heavy 모델의 체크포인트만 필요하면:

```bash
python scripts/release_assets.py download --stage dual_encoder_rgb_heavy --skip-weights
```

전체 다운로드는 약 15.47 GB(14.41 GiB)입니다. 저장되는 경로는 `result/<stage>/fold_<n>/best.pt` 및 `weights/`입니다. `mobilenet_v2.pth.tar`는 모델 초기화에 사용합니다. RTMPose 가중치는 포즈 예측을 새로 생성할 때 사용하며, 이미 생성된 포즈 JSON을 읽는 학습·평가에는 필요하지 않습니다.

## 평가 결과

GolfDB 4-fold 평가에서 각 fold의 `best.pt`를 사용했습니다. 아래 PCE는 네 fold의 예측을 합친 `micro_from_predictions` 값이며, 세 설정 모두 `valid_mask=false`로 평가했습니다.

| 설정 | PCE 전체 (%) | PCE A (%) | PCE F (%) | PCE 6개 이벤트 (%) | 상세 결과 |
| --- | ---: | ---: | ---: | ---: | --- |
| RGB·Pose 동일 비중 | 85.554 | 53.929 | 49.286 | 96.869 | [4-fold 요약](result/dual_encoder/summary_eval_best.json) |
| RGB-heavy | **85.696** | **56.929** | 47.929 | 96.786 | [4-fold 요약](result/dual_encoder_rgb_heavy/summary_eval_best.json) |
| Pose-heavy | 85.214 | 53.786 | 47.643 | 96.714 | [4-fold 요약](result/dual_encoder_pose_heavy/summary_eval_best.json) |

PCE 6개 이벤트는 A와 F를 제외한 `PCE_6_no_AF`입니다. fold별 수치는 각 요약 JSON의 `folds` 항목에 있습니다.

## 추가 실험

실행 명령과 측정 범위는 [추가 실험 안내](additional_experiments/README.md)에 정리했습니다. 결과 JSON은 Git에 포함되어 있습니다. SwingNet·MSTM 측정용 가중치와 stride `{6,8,10}`의 fold별 `best.pt`는 [추가 실험 Release](https://github.com/dlekdms2021/MMSTM/releases/tag/additional-experiments-v1)에서 제공합니다. 저장소 루트에서 다음 명령으로 추가 실험에 사용한 가중치 8개를 지정된 경로에 내려받고 해시를 검증합니다. MMSTM fold 4 파일은 기존 체크포인트 Release에서 가져옵니다.

```bash
python scripts/release_assets.py --manifest additional_experiments/release_assets.json download
```

### 1. 영상당 처리 시간

GolfDB 영상 ID 8 한 개를 GPU 0에서 1회·5회·10회씩 각각 측정한 영상당 평균입니다. 모델 초기화와 체크포인트 로딩은 제외했습니다. SwingNet은 공개 split 1 모델, MSTM 재구현과 MMSTM은 각자 최고 PCE인 fold 4 모델을 사용했습니다.

| 모델·측정 방식 | 1회 (ms/영상) | 5회 (ms/영상) | 10회 (ms/영상) | 결과 JSON |
| --- | ---: | ---: | ---: | --- |
| SwingNet | 42.987 | 42.384 | 42.395 | [모델 처리 시간](additional_experiments/results/model_timing.json) |
| MSTM 재구현 | 53.601 | 52.457 | 52.199 | [모델 처리 시간](additional_experiments/results/model_timing.json) |
| MMSTM (저장된 Pose JSON) | 88.836 | 88.057 | 87.830 | [모델 처리 시간](additional_experiments/results/model_timing.json) |
| MMSTM (MP4에서 Pose 직접 추출) | 3,064.952 | 3,105.664 | 3,127.896 | [Pose 포함 직접 측정](additional_experiments/results/online_pose_timing.json) |

총 시간에는 영상 디코딩과 전처리가 포함됩니다. 마지막 행은 RTMPose 추출을 실제로 포함한 별도 파이프라인 측정입니다. 영상 ID 8은 SwingNet의 로컬 split 1 학습 목록에 포함되므로 이 표는 **처리 시간 비교**이며 정확도 비교가 아닙니다.

### 2. Motion stride `{6,8,10}` 교체

RGB-heavy 모델의 stride 세트를 `{1,2,4}`에서 `{6,8,10}`으로 바꾸고 4개 fold를 각각 250 epoch 재학습했습니다. 두 결과 모두 `valid_mask=false`로 평가했습니다.

| RGB-heavy 설정 | PCE 전체 (%) | PCE A (%) | PCE F (%) | PCE 6개 이벤트 (%) | 결과 JSON |
| --- | ---: | ---: | ---: | ---: | --- |
| 기존 `{1,2,4}` | 85.696 | 56.929 | 47.929 | 96.786 | [기준 4-fold 요약](result/dual_encoder_rgb_heavy/summary_eval_best.json) |
| 교체 `{6,8,10}` | 84.295 | 50.071 | 45.643 | 96.440 | [추가 실험 4-fold 요약](additional_experiments/results/strides_6_8_10/evaluation/summary_eval_best.json) |
| 변화 (교체 − 기존) | −1.402%p | −6.857%p | −2.286%p | −0.345%p | [비교 요약](additional_experiments/results/strides_6_8_10/comparison_no_valid_mask.json) |

## 데이터 배치와 평가 실행

GolfDB 영상·분할 파일과 포즈 예측 JSON은 저장소에 포함하지 않았습니다. 로컬에서 아래처럼 배치합니다.

```text
data/train_split_{1,2,3,4}.pkl
data/val_split_{1,2,3,4}.pkl
data/videos_160/<video_id>.mp4
videos_160_body17_rtmpose_x_384x288_whole_image/predictions/<video_id>.json
```

Python 환경에 PyTorch, torchvision, NumPy, pandas, OpenCV를 설치한 다음, 예를 들어 RGB-heavy 모델을 평가하려면:

```bash
cd code
python eval.py --stage dual_encoder_rgb_heavy --folds 1 2 3 4 --device cuda:0 --disable-valid-mask
```

평가 코드는 `result/<stage>/fold_<n>/best.pt`를 읽고 `result/<stage>/`에 결과를 저장합니다. 학습 명령은 `python code/run.py --help`에서 확인할 수 있습니다.
