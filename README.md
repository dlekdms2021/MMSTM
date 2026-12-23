# MMSTM

MMSTM aims to locate the frames of eight key events in golf swing videos. Changes in pose and motion near event boundaries can be subtle, and video frames and joint trajectories provide different cues. MMSTM combines visual and pose information and analyzes motion at multiple temporal intervals.

## Checkpoints and pretrained weights

Because of GitHub's regular Git file size limit, the 12 `best.pt` checkpoints and two pretrained weights are distributed as original files in the [checkpoint release](https://github.com/dlekdms2021/MMSTM/releases/tag/golfdb-best-checkpoints-v1). The `release_assets.json` manifest records each file's destination, size, and SHA-256 hash. The release also includes `SHA256SUMS` for verification.

From the repository root, download the files to their expected locations and verify their hashes:

```bash
python scripts/release_assets.py download
```

To download only the RGB-heavy model checkpoints:

```bash
python scripts/release_assets.py download --stage dual_encoder_rgb_heavy --skip-weights
```

The full download is approximately 15.47 GB (14.41 GiB). Files are saved under `result/<stage>/fold_<n>/best.pt` and `weights/`. The `mobilenet_v2.pth.tar` file is used to initialize the model. The RTMPose weight is needed to generate new pose predictions; training and evaluation that read existing pose JSON files do not need it.

## Evaluation results

The GolfDB 4-fold evaluation uses the `best.pt` checkpoint from each fold. The PCE values below are `micro_from_predictions` scores pooled across all four folds. All three configurations were evaluated with `valid_mask=false`.

| Configuration | Overall PCE (%) | PCE A (%) | PCE F (%) | 6-event PCE (%) | Detailed results |
| --- | ---: | ---: | ---: | ---: | --- |
| Equal RGB and pose weighting | 85.554 | 53.929 | 49.286 | 96.869 | [4-fold summary](result/dual_encoder/summary_eval_best.json) |
| RGB-heavy | **85.696** | **56.929** | 47.929 | 96.786 | [4-fold summary](result/dual_encoder_rgb_heavy/summary_eval_best.json) |
| Pose-heavy | 85.214 | 53.786 | 47.643 | 96.714 | [4-fold summary](result/dual_encoder_pose_heavy/summary_eval_best.json) |

The 6-event PCE corresponds to `PCE_6_no_AF`, which excludes events A and F. Per-fold results are available in the `folds` field of each summary JSON.

## Timing platform

The per-video processing times were measured on the following machine. All measurements used GPU 0 (`cuda:0`).

| Component | Specification |
| --- | --- |
| CPU | Intel Core i9-10980XE (18 cores, 36 threads) |
| GPU | 2 × NVIDIA RTX A5000 (24 GB VRAM each) |
| System memory | 128 GB |
| Operating system | Ubuntu 22.04.5 LTS |

## Additional experiments

The [additional experiments guide](additional_experiments/README.md) describes the commands and measurement scope. Result JSON files are tracked in Git. Weights for the SwingNet and MSTM timing measurements and the fold-specific `best.pt` checkpoints for stride `{6,8,10}` are available in the [additional experiments release](https://github.com/dlekdms2021/MMSTM/releases/tag/additional-experiments-v1). From the repository root, download and verify the eight weights used in these experiments:

```bash
python scripts/release_assets.py --manifest additional_experiments/release_assets.json download
```

The MMSTM fold 4 checkpoint is downloaded from the original checkpoint release.

### 1. Processing time per video

The measurements use the same GolfDB video, ID 8, on GPU 0. Each value is the mean processing time per video within a separate group of 1, 5, or 10 runs. Model initialization and checkpoint loading are excluded. SwingNet uses the publicly released split 1 model; the MSTM reimplementation and MMSTM use their respective fold 4 models, which achieved the highest PCE among their folds.

| Model and measurement | 1 run (ms/video) | 5 runs (ms/video) | 10 runs (ms/video) | Result JSON |
| --- | ---: | ---: | ---: | --- |
| SwingNet | 42.987 | 42.384 | 42.395 | [Model timing](additional_experiments/results/model_timing.json) |
| MSTM reimplementation | 53.601 | 52.457 | 52.199 | [Model timing](additional_experiments/results/model_timing.json) |
| MMSTM (cached pose JSON) | 88.836 | 88.057 | 87.830 | [Model timing](additional_experiments/results/model_timing.json) |
| MMSTM (pose extracted from MP4) | 3,064.952 | 3,105.664 | 3,127.896 | [Direct measurement including pose](additional_experiments/results/online_pose_timing.json) |

### 2. Motion stride replacement with `{6,8,10}`

We replaced the RGB-heavy model's stride set `{1,2,4}` with `{6,8,10}` and retrained each of the four folds for 250 epochs.

| RGB-heavy configuration | Overall PCE (%) | PCE A (%) | PCE F (%) | 6-event PCE (%) | Result JSON |
| --- | ---: | ---: | ---: | ---: | --- |
| Baseline `{1,2,4}` | 85.696 | 56.929 | 47.929 | 96.786 | [Baseline 4-fold summary](result/dual_encoder_rgb_heavy/summary_eval_best.json) |
| Replacement `{6,8,10}` | 84.295 | 50.071 | 45.643 | 96.440 | [Experiment 4-fold summary](additional_experiments/results/strides_6_8_10/evaluation/summary_eval_best.json) |
| Change (replacement − baseline) | −1.402 pp | −6.857 pp | −2.286 pp | −0.345 pp | [Comparison summary](additional_experiments/results/strides_6_8_10/comparison_no_valid_mask.json) |

## Data layout and evaluation

GolfDB videos, split files, and pose prediction JSON files are not included in this repository. Place them locally as follows:

```text
data/train_split_{1,2,3,4}.pkl
data/val_split_{1,2,3,4}.pkl
data/videos_160/<video_id>.mp4
videos_160_body17_rtmpose_x_384x288_whole_image/predictions/<video_id>.json
```

Install PyTorch, torchvision, NumPy, pandas, and OpenCV in your Python environment. For example, to evaluate the RGB-heavy model:

```bash
cd code
python eval.py --stage dual_encoder_rgb_heavy --folds 1 2 3 4 --device cuda:0 --disable-valid-mask
```

The evaluation script loads `result/<stage>/fold_<n>/best.pt` and saves results under `result/<stage>/`. Run `python code/run.py --help` from the repository root to see the training options.
