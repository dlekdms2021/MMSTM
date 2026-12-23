# MMSTM 추가 실험

이 폴더는 영상당 처리 시간 비교와 motion stride `{1,2,4}`를 `{6,8,10}`으로 바꾼 재학습 실험을 담습니다. 별도 표시가 없는 명령은 이 폴더에서 실행합니다. Git에는 코드와 결과 JSON만 포함합니다. 가중치와 각 fold의 `best.pt`는 [추가 실험 Release](https://github.com/dlekdms2021/MMSTM/releases/tag/additional-experiments-v1)에서 받습니다. `final.pt`, `latest.pt`, 예측 CSV와 입력 영상은 로컬에 보관합니다.

| 실험 | 결과 | JSON |
| --- | --- | --- |
| 세 모델 처리 시간 | 10회 평균: SwingNet 42.4 ms, MSTM 재구현 52.2 ms, MMSTM 87.8 ms/영상 (저장된 Pose 사용) | [model_timing.json](results/model_timing.json) |
| Pose 추출 포함 MMSTM 직접 측정 | 10회 평균 3,127.9 ms/영상 | [online_pose_timing.json](results/online_pose_timing.json) |
| stride `{6,8,10}` 교체 | 4-fold PCE 84.295%; 기준 `{1,2,4}`의 85.696% 대비 1.402%p 하락 | [comparison_no_valid_mask.json](results/strides_6_8_10/comparison_no_valid_mask.json) |

## 영상당 처리 시간

측정 영상은 GolfDB ID 8 한 개입니다. MMSTM과 MSTM은 각자 4-fold 평가에서 PCE가 가장 높은 fold 4를, SwingNet은 공개 split 1 체크포인트를 사용했습니다. 이 영상은 SwingNet의 로컬 `train_split_1.pkl`에 포함되므로 결과는 **처리 시간 비교**로만 사용합니다. 모델 초기화와 체크포인트 로딩 시간은 제외하고, 각 반복 그룹(1·5·10회)의 평균을 따로 기록합니다.

사용한 가중치 복사본은 `../weights/`의 `swingnet_split1_1800.pth.tar`, `mstm_fold4_temporal_best.pt`, `mstm_fold4_feature_final.pt`, `mmstm_rgb_heavy_fold4_best.pt`입니다. MSTM 로더에는 temporal과 feature 파일이 모두 필요합니다. MMSTM fold 4 파일은 [기존 체크포인트 Release](https://github.com/dlekdms2021/MMSTM/releases/tag/golfdb-best-checkpoints-v1)의 동일한 파일을 재사용합니다.

새 가중치와 stride 실험의 4개 `best.pt`를 내려받으려면 다음 명령을 사용합니다. 다운로드 스크립트는 파일 크기와 SHA-256을 검증하고 기존 파일이 정확히 같으면 건너뜁니다.

```bash
python ../scripts/release_assets.py --manifest release_assets.json download
```

아래 측정에는 `../data/`의 GolfDB 영상·분할 파일이 필요합니다. 저장된 Pose를 사용하는 모델 처리 시간 측정에는 `../videos_160_body17_rtmpose_x_384x288_whole_image/predictions/`의 포즈 JSON과 형제 폴더 `../../MSTM/`의 재구현 코드(`benchmark_adapter.py`)도 필요합니다. Pose를 직접 추출하는 두 명령에는 `mmpose==1.3.2`, `../weights/`의 RTMPose-X 가중치, `../../__ASRL_Thesis/data/GolfDB/_1_RTMPose/`의 추출 코드와 설정 파일이 필요합니다. RTMPose-X 가중치는 저장소 루트에서 `python scripts/release_assets.py download`를 실행해 받을 수 있습니다.

Pose 추출 시간은 기존 RTMPose 환경(`mmpose==1.3.2`)에서 측정합니다:

```bash
python pose_timing.py --stage dual_encoder_rgb_heavy --fold 4 --video-id 8 --repeats 1 5 10 \
  --device cuda:0 --batch-size 1 --output results/pose_timing.json
```

세 모델의 저장된 Pose 기반 처리 시간은 다음처럼 다시 측정합니다:

```bash
/home/malab-7/anaconda3/envs/swingnet/bin/python model_timing.py \
  --stage dual_encoder_rgb_heavy --fold 4 --video-id 8 --models swingnet mstm proposed \
  --repeats 1 5 10 --device cuda:0 \
  --swingnet-checkpoint ../weights/swingnet_split1_1800.pth.tar \
  --mstm-pythonpath ../../MSTM --mstm-factory benchmark_adapter:load_model \
  --mstm-checkpoint ../weights/mstm_fold4_temporal_best.pt \
  --mstm-interface video \
  --proposed-checkpoint ../weights/mmstm_rgb_heavy_fold4_best.pt \
  --pose-timing results/pose_timing.json --output results/model_timing.json
```

`--pose-timing`을 주면 Pose 추출 시간을 더한 추정치도 기록합니다. 원본 MP4 디코딩부터 Pose 추출과 모델 추론까지 직접 측정하려면 RTMPose와 PyTorch가 함께 설치된 환경에서 실행합니다:

```bash
python online_pose_timing.py --stage dual_encoder_rgb_heavy --fold 4 --video-id 8 \
  --repeats 1 5 10 --device cuda:0 \
  --proposed-checkpoint ../weights/mmstm_rgb_heavy_fold4_best.pt \
  --output results/online_pose_timing.json
```

기존 JSON을 보존하려면 재측정 시 `--output`에 다른 파일명을 지정하세요.

## Motion stride `{6,8,10}`

`run_stride_experiments.py`는 RGB-heavy 모델의 4개 fold를 새로 학습하고 `valid_mask=false`로 평가합니다. 기존 `{1,2,4}`와 같은 평가 설정입니다.

```bash
python run_stride_experiments.py \
  --stage dual_encoder_rgb_heavy --variants 6,8,10 --folds 1 2 3 4 \
  --epochs 250 --batch-size 4 --device cuda:0 --num-workers 4 \
  --output-root results/strides_6_8_10
```

결과는 `results/strides_6_8_10/checkpoints/fold_*/`와 `results/strides_6_8_10/evaluation/fold_*/`에 저장됩니다. 4-fold 평가 요약은 [summary_eval_best.json](results/strides_6_8_10/evaluation/summary_eval_best.json)에 있습니다. 4개 fold 모두 250 epoch 학습을 마쳤습니다. 기준 모델의 요약은 `../result/dual_encoder_rgb_heavy/summary_eval_best.json`을 참조하세요.

다운로드한 stride 가중치만 다시 평가하려면 저장소 루트에서 다음 명령을 실행합니다. `--disable-valid-mask`는 위 결과와 같은 평가 설정이며, 출력은 `/tmp/mmstm-stride-evaluation/`에 따로 저장됩니다.

```bash
python code/eval.py --stage dual_encoder_rgb_heavy --folds 1 2 3 4 \
  --run-root additional_experiments/results/strides_6_8_10/checkpoints \
  --run-root-direct --output-root /tmp/mmstm-stride-evaluation \
  --device cuda:0 --disable-valid-mask
```
