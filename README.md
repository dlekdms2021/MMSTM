# MMSTM

GolfDB의 RGB 프레임과 RTMPose 관절 히트맵을 결합하여 골프 스윙의 8개 이벤트를 검출합니다. `code/`에는 학습·평가 코드가 있고, `result/`에는 세 모델 설정의 4-fold 평가 결과가 있습니다.

영상당 처리 시간 비교와 motion stride `{6,8,10}` 교체 실험은 [추가 실험 안내](additional_experiments/README.md)에 정리했습니다. 실행 스크립트와 로컬 결과는 `additional_experiments/`에 있습니다.

## 체크포인트와 가중치

GitHub의 일반 Git 파일 크기 제한 때문에 `best.pt` 12개와 사전학습 가중치 2개는 [체크포인트 Release](https://github.com/dlekdms2021/MMSTM/releases/tag/golfdb-best-checkpoints-v1)에 원본 파일로 제공합니다. `release_assets.json`에는 각 파일의 저장 경로, 크기, SHA-256 해시가 기록되어 있습니다. Release의 `SHA256SUMS`에서도 해시를 확인할 수 있습니다.

저장소 루트에서 다음 명령으로 필요한 위치에 내려받고 해시를 확인할 수 있습니다.

```bash
python scripts/release_assets.py download
```

RGB 우세 모델의 체크포인트만 필요하면:

```bash
python scripts/release_assets.py download --stage dual_encoder_rgb_heavy --skip-weights
```

전체 다운로드는 약 15.47 GB(14.41 GiB)입니다. 저장되는 경로는 `result/<stage>/fold_<n>/best.pt` 및 `weights/`입니다. `mobilenet_v2.pth.tar`는 모델 초기화에 사용합니다. RTMPose 가중치는 포즈 예측을 새로 생성할 때 사용하며, 이미 생성된 포즈 JSON을 읽는 학습·평가에는 필요하지 않습니다.

## 평가 결과

각 설정의 결과는 다음 파일에서 확인할 수 있습니다.

| 설정 | 4-fold 요약 | fold별 결과 |
| --- | --- | --- |
| RGB·Pose 동일 비중 | [요약](result/dual_encoder/summary_eval_best.json) | `result/dual_encoder/fold_<n>/eval_best_{metrics.json,predictions.csv}` |
| RGB 우세 | [요약](result/dual_encoder_rgb_heavy/summary_eval_best.json) | `result/dual_encoder_rgb_heavy/fold_<n>/eval_best_{metrics.json,predictions.csv}` |
| Pose 우세 | [요약](result/dual_encoder_pose_heavy/summary_eval_best.json) | `result/dual_encoder_pose_heavy/fold_<n>/eval_best_{metrics.json,predictions.csv}` |

요약 파일의 `micro_from_predictions`가 네 fold의 예측을 합친 지표입니다. `use_valid_mask`는 평가 설정을 나타냅니다. 보고된 값은 각 fold의 검증 영상에서 best checkpoint를 선택해 평가한 결과입니다.

## 데이터 배치와 평가 실행

GolfDB 영상·분할 파일과 포즈 예측 JSON은 저장소에 포함하지 않았습니다. 로컬에서 아래처럼 배치합니다.

```text
data/train_split_{1,2,3,4}.pkl
data/val_split_{1,2,3,4}.pkl
data/videos_160/<video_id>.mp4
videos_160_body17_rtmpose_x_384x288_whole_image/predictions/<video_id>.json
```

Python 환경에 PyTorch, torchvision, NumPy, pandas, OpenCV를 설치한 다음, 예를 들어 RGB 우세 모델을 평가하려면:

```bash
cd code
python eval.py --stage dual_encoder_rgb_heavy --folds 1 2 3 4 --device cuda:0 --disable-valid-mask
```

평가 코드는 `result/<stage>/fold_<n>/best.pt`를 읽고 `result/<stage>/`에 결과를 저장합니다. 학습 명령은 `python code/run.py --help`에서 확인할 수 있습니다.
