"""Directly time MP4 decode -> RTMPose-X -> RGB-heavy event inference.

Unlike model_timing.py, this path does not read cached pose JSON. The MP4
is decoded once; its BGR frames are passed to MMPose and reused for RGB input.
Model initialization, checkpoint loading, warmup and saving the input MP4 are
excluded from the timed runs.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from model_timing import prepare, predict, timed, synchronize
from pose_timing import CONFIG, WEIGHTS, create_inferencer
from common import CODE_DIR, PROJECT_DIR, best_fold, save_input_video, stage_checkpoint, validation_video
from eval import load_model_from_checkpoint
from golfphase.configs import EXPERIMENT_STAGES


def read_bgr_video(path: Path) -> np.ndarray:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {path}")
    frames = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
    finally:
        cap.release()
    if not frames:
        raise RuntimeError(f"No frames in {path}")
    return np.stack(frames)


def extract_pose_from_frames(inferencer, frames_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Run whole-image MMPose on decoded frames and keep its first instance."""
    keypoints = np.zeros((len(frames_bgr), 17, 2), dtype=np.float32)
    scores = np.zeros((len(frames_bgr), 17), dtype=np.float32)
    frame_index = 0
    for result in inferencer(
        inputs=list(frames_bgr), batch_size=1, bbox_thr=0.3,
        kpt_thr=0.3, draw_bbox=False,
    ):
        predictions = result.get("predictions", [])
        for instances in predictions:
            if frame_index >= len(frames_bgr):
                raise ValueError("RTMPose returned more frames than the decoded video")
            if instances:
                instance = instances[0]
                xy = np.asarray(instance.get("keypoints", []), dtype=np.float32)
                confidence = np.asarray(instance.get("keypoint_scores", []), dtype=np.float32)
                if xy.shape != (17, 2) or confidence.shape != (17,):
                    raise ValueError(f"Invalid RTMPose COCO-17 output at frame {frame_index}: {xy.shape}/{confidence.shape}")
                keypoints[frame_index] = xy
                scores[frame_index] = confidence
            frame_index += 1
    if frame_index != len(frames_bgr):
        raise ValueError(f"RTMPose/video frame mismatch: {frame_index} != {len(frames_bgr)}")
    return keypoints, scores


def prepare_pose(keypoints_px: np.ndarray, scores_np: np.ndarray, height: int, width: int):
    keypoints = keypoints_px.copy()
    keypoints[..., 0] /= max(width - 1, 1)
    keypoints[..., 1] /= max(height - 1, 1)
    return torch.from_numpy(keypoints), torch.from_numpy(scores_np)


def one_run(path: Path, inferencer, model, device: torch.device, seq_len: int) -> dict[str, float | int]:
    synchronize(device)
    total_start = time.perf_counter_ns()
    frames_bgr, decode_ms = timed(device, lambda: read_bgr_video(path))
    (keypoints_px, scores_np), pose_ms = timed(
        device, lambda: extract_pose_from_frames(inferencer, frames_bgr))
    video, preprocess_ms = timed(
        device, lambda: prepare(np.ascontiguousarray(frames_bgr[..., ::-1])))
    height, width = frames_bgr.shape[1:3]
    (keypoints, scores), pose_preprocess_ms = timed(
        device, lambda: prepare_pose(keypoints_px, scores_np, height, width))
    _, model_ms = timed(
        device, lambda: predict(model, "proposed", video, device, seq_len,
                                keypoints, scores, "video_mask"))
    synchronize(device)
    total_ms = (time.perf_counter_ns() - total_start) / 1e6
    return {
        "frames": len(frames_bgr),
        "decode_ms": decode_ms,
        "pose_extraction_ms": pose_ms,
        "rgb_preprocess_ms": preprocess_ms,
        "pose_preprocess_ms": pose_preprocess_ms,
        "model_ms": model_ms,
        "online_total_ms": total_ms,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=PROJECT_DIR / "data")
    parser.add_argument("--stage", choices=EXPERIMENT_STAGES, default="dual_encoder_rgb_heavy")
    parser.add_argument("--fold", type=int, help="Default: highest PCE_all fold for --stage")
    parser.add_argument("--video-id", help="Validation video ID; default is the first video in the fold")
    parser.add_argument("--repeats", type=int, nargs="+", default=[1, 5, 10])
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--proposed-checkpoint", type=Path,
                        help="Override automatic best-checkpoint lookup for stage/fold")
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).parent / "results/online_pose_timing.json")
    args = parser.parse_args()
    if any(count < 1 for count in args.repeats) or len(set(args.repeats)) != len(args.repeats):
        parser.error("--repeats must contain distinct positive integers")
    if args.warmup < 0 or args.seq_len != 64:
        parser.error("warmup must be nonnegative and seq-len must be 64")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    selected_pce = None
    if args.fold is None:
        args.fold, selected_pce = best_fold(args.stage)
        print(f"Selected {args.stage} fold {args.fold}: PCE_all={selected_pce:.6f}", flush=True)
    video_path = validation_video(args.data_root, args.fold, args.video_id)
    checkpoint = args.proposed_checkpoint or stage_checkpoint(args.stage, args.fold)
    model = load_model_from_checkpoint(checkpoint, device, args.stage)
    if model.cfg.seq_len != args.seq_len:
        raise ValueError("Checkpoint sequence length mismatch")
    legacy, inferencer = create_inferencer(args.device)
    for _ in range(args.warmup):
        one_run(video_path, inferencer, model, device, args.seq_len)
    rows = []
    fields = ("decode_ms", "pose_extraction_ms", "rgb_preprocess_ms",
              "pose_preprocess_ms", "model_ms", "online_total_ms")
    by_repeat_count = {}
    for repeat_count in args.repeats:
        group = []
        for repeat in range(repeat_count):
            row = one_run(video_path, inferencer, model, device, args.seq_len)
            row.update({"repeat_count": repeat_count, "repeat": repeat})
            rows.append(row)
            group.append(row)
            print(f"online {video_path.stem} N={repeat_count} run={repeat + 1}: {row['online_total_ms']:.1f} ms", flush=True)
        by_repeat_count[str(repeat_count)] = {
            f"mean_{field}": statistics.mean(row[field] for row in group)
            for field in fields
        }
    video_artifact = save_input_video(video_path, args.output.parent)
    result = {
        "scope": "single MP4 decode + actual whole-image RTMPose-X on decoded BGR frames + RGB/pose preprocessing + proposed model/event selection",
        "excludes": ["model initialization", "checkpoint loading", "warmup", "result writing", "input video copy"],
        "stage": args.stage, "fold": args.fold, "selected_fold_pce_all": selected_pce,
        "video_id": video_path.stem, **video_artifact,
        "device": str(device), "repeats": args.repeats, "warmup": args.warmup,
        "proposed_checkpoint": str(checkpoint),
        "pose_config": str(CONFIG), "pose_checkpoint": str(WEIGHTS),
        "pose_checkpoint_sha256": legacy.EXPECTED_CHECKPOINT_SHA256,
        "by_repeat_count": by_repeat_count, "samples": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    for count, item in by_repeat_count.items():
        print(f"Online N={count}: {item['mean_online_total_ms']:.1f} ms/video")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
