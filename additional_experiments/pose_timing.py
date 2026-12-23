"""Measure the actual whole-image RTMPose-X extraction path per GolfDB video.

Model setup and checkpoint loading happen before timing. Each timed call includes
video decoding, pose inference and MMPose postprocessing, but no visualization
or prediction-file writing. Run with the same Python environment as the legacy
RTMPose extractor (mmpose==1.3.2).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import statistics
import sys
import time
from pathlib import Path

from common import PROJECT_DIR, best_fold, save_input_video, validation_video


EXTRACTOR = PROJECT_DIR.parent / "__ASRL_Thesis/data/GolfDB/_1_RTMPose/extract_rtmpose.py"
CONFIG = EXTRACTOR.parent / "configs/rtmpose_x_384x288_coco17.py"
WEIGHTS = PROJECT_DIR / "weights/rtmpose-x_simcc-body7_pt-body7_700e-384x288-71d7b7e9_20230629.pth"


def create_inferencer(device: str):
    """Load the same pinned RTMPose-X path used by the legacy extractor."""
    if not EXTRACTOR.is_file():
        raise FileNotFoundError(EXTRACTOR)
    spec = importlib.util.spec_from_file_location("legacy_rtmpose_extract", EXTRACTOR)
    legacy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(legacy)
    if legacy.package_version("mmpose") != legacy.EXPECTED_MMPOSE_VERSION:
        raise RuntimeError(f"Requires mmpose=={legacy.EXPECTED_MMPOSE_VERSION}")
    if legacy.sha256(WEIGHTS) != legacy.EXPECTED_CHECKPOINT_SHA256:
        raise RuntimeError("RTMPose checkpoint SHA256 mismatch")
    legacy.disable_unused_transformer_heads()
    from mmpose.apis import MMPoseInferencer
    legacy.register_cspnext_without_mmcv_ops()
    legacy.enable_trusted_legacy_checkpoint_loading()
    legacy.enable_numpy2_visualization_compatibility()
    inferencer = MMPoseInferencer(
        pose2d=str(CONFIG), pose2d_weights=str(WEIGHTS),
        det_model="whole_image", device=device, show_progress=False,
    )
    return legacy, inferencer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=PROJECT_DIR / "data")
    parser.add_argument("--stage", default="dual_encoder_rgb_heavy",
                        choices=("dual_encoder", "dual_encoder_rgb_heavy", "dual_encoder_pose_heavy"),
                        help="Used to choose the highest-PCE validation fold")
    parser.add_argument("--fold", type=int, help="Default: highest PCE_all fold for --stage")
    parser.add_argument("--video-id", help="Validation video ID; default is the first video in the fold")
    parser.add_argument("--repeats", type=int, nargs="+", default=[1, 5, 10],
                        help="Separate repeat-count experiments (default: 1 5 10)")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "results/pose_timing.json")
    args = parser.parse_args()
    if any(count < 1 for count in args.repeats) or len(set(args.repeats)) != len(args.repeats) or args.warmup < 0 or args.batch_size < 1:
        parser.error("repeat counts must be distinct positive integers; batch-size positive; warmup nonnegative")
    selected_pce = None
    if args.fold is None:
        args.fold, selected_pce = best_fold(args.stage)
        print(f"Selected {args.stage} fold {args.fold}: PCE_all={selected_pce:.6f}", flush=True)
    videos = [validation_video(args.data_root, args.fold, args.video_id)]
    legacy, inferencer = create_inferencer(args.device)
    import torch

    def infer(path: Path) -> int:
        count = 0
        try:
            for result in inferencer(
                inputs=str(path), batch_size=args.batch_size,
                bbox_thr=0.3, kpt_thr=0.3, draw_bbox=False,
            ):
                # Exhaust the generator; inference is lazy.
                count += len(result.get("predictions", [])) if isinstance(result, dict) else 1
            if args.device.startswith("cuda"):
                torch.cuda.synchronize()
        finally:
            legacy.release_video_writer(inferencer)
        if count < 1:
            raise RuntimeError(f"MMPose returned no predictions for {path}")
        return count

    for _ in range(args.warmup):
        infer(videos[0])
    rows = []
    import cv2
    for path in videos:
        cap = cv2.VideoCapture(str(path))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        if frame_count < 1:
            raise RuntimeError(f"Cannot read frame count from {path}")
        for repeat_count in args.repeats:
            for repeat in range(repeat_count):
                if args.device.startswith("cuda"):
                    torch.cuda.synchronize()
                start = time.perf_counter_ns()
                infer(path)
                ms = (time.perf_counter_ns() - start) / 1e6
                rows.append({"video_id": path.stem, "repeat_count": repeat_count,
                             "repeat": repeat, "frames": frame_count, "pose_extraction_ms": ms})
                print(f"pose {path.stem} N={repeat_count} run={repeat + 1}: {ms:.1f} ms", flush=True)
    by_repeat_count = {}
    for repeat_count in args.repeats:
        per_video = {}
        for path in videos:
            values = [row["pose_extraction_ms"] for row in rows
                      if row["video_id"] == path.stem and row["repeat_count"] == repeat_count]
            per_video[path.stem] = statistics.mean(values)
        by_repeat_count[str(repeat_count)] = {
            "mean_ms_per_video": statistics.mean(per_video.values()),
            "per_video_mean_ms": per_video,
        }
    video_artifact = save_input_video(videos[0], args.output.parent)
    result = {
        "method": "RTMPose-X 384x288, whole_image, legacy MMPoseInferencer",
        "scope": "video decoding + pose inference + postprocessing; excludes model setup, visualization and JSON writing",
        "device": args.device, "fold": args.fold, "batch_size": args.batch_size,
        "stage_used_for_fold_selection": args.stage, "selected_fold_pce_all": selected_pce,
        "video_id": videos[0].stem,
        **video_artifact,
        "repeats": args.repeats, "warmup": args.warmup,
        "by_repeat_count": by_repeat_count, "samples": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    for repeat_count, item in by_repeat_count.items():
        print(f"Pose extraction N={repeat_count}: {item['mean_ms_per_video']:.1f} ms/video")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
