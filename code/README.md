# RGB/Pose Heatmap Fusion Ablation

RGB와 17채널 pose heatmap을 각각 MobileNetV2+CBAM encoder로 처리하고,
동일한 Motion-Gated MSTM과 event head를 사용하는 RGB/Pose fusion 비교 실험입니다.

| stage | 구성 |
|---|---|
| `dual_encoder` | D: RGB/Pose dual encoder + projected-sum fusion |
| `dual_encoder_rgb_heavy` | Fixed `1.5*RGB + 0.5*Pose` fusion |
| `dual_encoder_pose_heavy` | Fixed `0.5*RGB + 1.5*Pose` fusion |

각 단계는 같은 seed에서 공통 RGB/Pose encoder, projection, MSTM, event head의
초기값이 같도록 구성되어 있습니다.
reliability, agreement, tempo, transition mask는 포함하지 않습니다. 학습 objective는 별도 background 항이나
이벤트별 가중치 없이 Gaussian focal event loss 하나만 사용합니다.

기본 경로는 프로젝트 폴더를 기준으로 자동 설정됩니다.

- data: `<프로젝트>/data`
- pose: `<프로젝트>/videos_160_body17_rtmpose_x_384x288_whole_image`
- weights: `<프로젝트>/weights`

실행 예시:

```bash
cd code

CUDA_VISIBLE_DEVICES=0 python run.py \
  --stage dual_encoder \
  --folds 1 2 3 4 \
  --epochs 250 \
  --batch-size 8 \
  --device cuda \
  --ckpt-dir run_ablation
```

결과는 단계별로 분리됩니다.

```text
run_ablation/
  dual_encoder/fold_1..4
  dual_encoder_rgb_heavy/fold_1..4
  dual_encoder_pose_heavy/fold_1..4
```

중단된 동일 단계만 재개하려면 `--resume-latest`를 추가합니다. 다른 단계의
체크포인트는 구조 검증에서 거부됩니다.

평가 예시:

```bash
python eval.py \
  --stage dual_encoder \
  --run-root run_ablation \
  --folds 1 2 3 4 \
  --device cuda
```
