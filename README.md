# Golf Swing Event Detection via Video and Pose Feature Fusion and Motion-Based Temporal Feature Learning
#### RGB 영상과 포즈 히트맵을 결합한 골프 스윙 이벤트 검출 모델
GolfDB 공식 4-fold 분할에서 RGB·Pose 듀얼 인코더와 motion-gated MSTM을 학습하고, 8개 스윙 이벤트의 발생 프레임을 평가합니다.

## 데이터 형태

- 입력: GolfDB의 160×160 RGB 프레임과 미리 추정한 RTMPose 17관절 좌표·confidence
- 포즈 표현: 관절별 confidence-weighted Gaussian heatmap 17채널
- 출력: Address, Toe-up, Mid-backswing, Top, Mid-downswing, Impact, Mid-follow-through, Finish의 프레임별 점수
- 분할: 공식 4-fold. 각 fold의 학습 영상 1,050개, 검증 영상 350개

학습과 평가는 GolfDB만 사용합니다. GolfDB 영상, 포즈 예측, 외부 사전학습 가중치는 이 저장소에 포함하지 않습니다. 각각의 배포 조건을 확인하지 않았으므로 필요한 파일은 사용자가 별도로 확보해야 합니다.

## 데이터 준비

저장소 루트에서 아래 구조로 파일을 배치합니다. `<video_id>`는 split 파일의 `id` 값입니다.

```text
data/
├── train_split_1.pkl
├── train_split_2.pkl
├── train_split_3.pkl
├── train_split_4.pkl
├── val_split_1.pkl
├── val_split_2.pkl
├── val_split_3.pkl
├── val_split_4.pkl
└── videos_160/
    ├── <video_id>.mp4
    └── ...
videos_160_body17_rtmpose_x_384x288_whole_image/
└── predictions/
    ├── <video_id>.json
    └── ...
weights/
└── mobilenet_v2.pth.tar
```

| 경로 | 용도 | 필수 여부 |
| :-- | :-- | :-- |
| `data/train_split_<fold>.pkl`, `data/val_split_<fold>.pkl` | GolfDB 공식 4-fold 분할. 각 행에 `id`, `events`, `slow` 등의 열이 있어야 함 | 학습·평가에 필수 |
| `data/videos_160/<video_id>.mp4` | split에 포함된 각 영상의 160×160 MP4 | 학습·평가에 필수 |
| `videos_160_body17_rtmpose_x_384x288_whole_image/predictions/<video_id>.json` | 영상의 모든 프레임에 대한 RTMPose Body17 예측. 프레임별 `frame_id`, 첫 번째 `instances` 항목의 `keypoints`(17×2), `keypoint_scores`(17개)를 사용 | 학습·평가에 필수 |
| `weights/mobilenet_v2.pth.tar` | RGB·Pose 인코더 초기화에 쓰는 SwingNet MobileNetV2 가중치 | 학습·평가에 필수 |

포즈 JSON의 레코드 수와 영상 프레임 수는 같아야 합니다. `data/videos_160.zip`, `data/GolfDB.csv`, `data/golfDB.mat`, `data/golfDB.pkl`은 현재 로더가 직접 읽지 않습니다. 로컬의 RTMPose 가중치(`weights/rtmpose-x_*.pth`)도 이미 생성된 포즈 JSON을 사용하는 학습·평가에는 필요하지 않습니다. 이 저장소에는 포즈 예측을 새로 생성하는 스크립트가 없습니다.

`--data-root`와 `--pose-root`로 데이터 및 포즈 경로를 바꿀 수 있습니다. SwingNet MobileNetV2 가중치 경로는 `code/golfphase/swingnet_mobilenet_v2.py`에 고정되어 있습니다.

평가만 실행할 때는 추가로 `code/run_ablation/<stage>/fold_1..4/best.pt`가 필요합니다. 체크포인트를 포함한 대형 `run_ablation/` 출력은 Git 저장소에 포함하지 않았으며, 학습을 실행하면 생성됩니다.

## 모델 구성

1. RGB와 Pose 히트맵을 각각 MobileNetV2+CBAM 인코더에 입력
2. 각 인코더의 출력을 512차원으로 사영·정규화한 후 합산
3. 세 단계 MSTM에서 stride 1·2·4의 양방향 motion feature를 게이트로 결합
4. 프레임별 8개 이벤트 점수를 Gaussian focal loss로 학습

| 실험 단계 | RGB 가중치 | Pose 가중치 |
| :-- | --: | --: |
| `dual_encoder` | 1.0 | 1.0 |
| `dual_encoder_rgb_heavy` | 1.5 | 0.5 |
| `dual_encoder_pose_heavy` | 0.5 | 1.5 |

## 주요 학습 설정

| 항목 | 값 |
| :-- | --: |
| 시퀀스 길이 | 64 프레임 |
| MSTM 단계 / 단계별 블록 | 3 / 2 |
| 공통 특징 차원 | 512 |
| CBAM 삽입 위치 | MobileNetV2 feature 0, 17, 18 |
| Motion stride | 각 단계에서 1, 2, 4 |
| Batch size / Epochs | 8 / 250 |
| Learning rate / Weight decay | 1e-4 / 1e-2 |
| Seed | 42 |

## 실행 방법

Python 환경에 PyTorch, torchvision, NumPy, pandas, OpenCV를 설치한 뒤 `code/`에서 실행합니다.

```bash
cd code
python run.py --stage dual_encoder --folds 1 2 3 4 --epochs 250 --batch-size 8 --device cuda --ckpt-dir run_ablation
python eval.py --stage dual_encoder --run-root run_ablation --folds 1 2 3 4 --device cuda
```

다른 가중치 실험은 `--stage`를 표의 단계명으로 바꿉니다. 실행 옵션은 [상세 실험 안내](code/README.md)를 참고하세요.

## 실험 결과

GolfDB 4-fold의 fold별 best checkpoint 결과입니다. 지표는 전체 8개 이벤트의 PCE와 프레임 오차(MAE)입니다.

| 모델 | PCE | Fold 1 | Fold 2 | Fold 3 | Fold 4 | MAE (frames) |
| :-- | --: | --: | --: | --: | --: | --: |
| RGB + Pose 동일 가중치 | 85.375% | 85.107% | 85.607% | 85.821% | 84.964% | 3.176 |
| RGB 우세 | 85.571% | 85.393% | 85.857% | 85.429% | 85.607% | 2.833 |
| Pose 우세 | 85.098% | 84.964% | 85.571% | 85.286% | 84.571% | 3.237 |

전체 PCE와 MAE는 네 fold의 예측을 합친 값입니다. Best epoch는 각 fold의 검증 PCE로 선택했으며 같은 fold에서 점수를 보고하므로 독립 테스트 성능으로 해석하면 안 됩니다. 수치의 원본은 로컬 `code/run_ablation/<stage>/summary_eval_best.json`이며, Git에 포함한 간결한 결과는 [results/four_fold_metrics.json](results/four_fold_metrics.json)에 있습니다.

## 폴더 구성

- `code/golfphase/`: 인코더, MSTM, motion fusion, 손실 함수, 평가 지표
- `code/loader.py`: GolfDB 영상과 RTMPose 예측 로딩
- `code/train.py`, `code/eval.py`, `code/run.py`: 학습·평가 실행
- `code/PAPER_DRAFT_KO.md`: 방법과 실험을 설명하는 한국어 논문 초고
- `results/`: 공개 가능한 간결한 평가 결과
