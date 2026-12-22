from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path
from statistics import mean
from typing import Any

from golfphase.configs import (
    EVENT_ABBR,
    EXPERIMENT_STAGES,
    HARD_EVENT_ABBR,
    MIDDLE_EVENT_ABBR,
    stage_includes,
)
from golfphase.cli import (
    format_int_csv,
    format_stride_groups,
    parse_int_csv,
    parse_stride_groups,
)
from golfphase.utils import load_json, save_json
from loader import DEFAULT_DATA_ROOT, DEFAULT_POSE_ROOT


SCRIPT_DIR = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        "Run baseline and fixed-weight RGB/Pose dual-encoder experiments."
    )
    parser.add_argument(
        "--stage",
        "--ablation-stage",
        dest="stage",
        choices=EXPERIMENT_STAGES,
        default="dual_encoder",
    )
    parser.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    parser.add_argument("--pose-root", default=str(DEFAULT_POSE_ROOT))
    parser.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4])
    parser.add_argument("--train-fraction", "--data-fraction", dest="train_fraction", type=float, default=1.0,
                        help="Reproducible fraction of each training split to use (0,1].")
    parser.add_argument("--val-fraction", type=float, default=1.0,
                        help="Validation fraction; default evaluates every validation video.")
    parser.add_argument("--subset-seed", type=int, default=42,
                        help="Seed used only for deterministic train/val subset selection.")
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=250)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--cbam-indices", type=parse_int_csv, default=parse_int_csv("0,17,18"),
                        help="Comma-separated MobileNetV2 feature indices where CBAM is inserted.")
    parser.add_argument("--pose-confidence-threshold", type=float, default=0.0)
    parser.add_argument("--pose-heatmap-batch-size", type=int, default=8)
    parser.add_argument("--pose-heatmap-sigma", type=float, default=4.0)
    parser.add_argument(
        "--motion-strides",
        type=parse_stride_groups,
        default=parse_stride_groups("1,2,4;1,2,4;1,2,4"),
        help="Semicolon-separated multi-stride groups, one per MSTM stage.",
    )
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--ckpt-dir", default=str(SCRIPT_DIR.parent / "result"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--resume-latest", action="store_true",
                        help="Resume from <ckpt-dir>/<stage>/fold_N/latest.pt when it exists.")
    return parser.parse_args()

def numeric_average(dicts: list[dict[str, Any]]) -> dict[str, float]:
    keys = sorted({key for item in dicts for key, value in item.items() if isinstance(value, (int, float))})
    return {key: float(mean(float(item[key]) for item in dicts if key in item)) for key in keys}


def summarize_prediction_csv(paths: list[Path], slow_filter: int | None = None) -> dict[str, float]:
    correct_by_event = {event: 0 for event in EVENT_ABBR}
    count_by_event = {event: 0 for event in EVENT_ABBR}
    abs_error_sum = 0.0
    abs_error_count = 0

    for path in paths:
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                event = row.get("event", "")
                correct = row.get("correct", "")
                abs_error = row.get("abs_error", "")
                slow = row.get("slow", "")
                if slow_filter is not None and slow != str(slow_filter):
                    continue
                if event not in correct_by_event or correct == "":
                    continue
                correct_by_event[event] += int(correct)
                count_by_event[event] += 1
                if abs_error != "":
                    abs_error_sum += float(abs_error)
                    abs_error_count += 1

    total_correct = sum(correct_by_event.values())
    total_count = sum(count_by_event.values())
    out: dict[str, float] = {
        "PCE_all": float(total_correct / total_count) if total_count else float("nan"),
        "MAE_frames": float(abs_error_sum / abs_error_count) if abs_error_count else float("nan"),
    }
    for event in EVENT_ABBR:
        count = count_by_event[event]
        out[f"PCE_{event}"] = float(correct_by_event[event] / count) if count else float("nan")

    hard_count = sum(count_by_event[event] for event in HARD_EVENT_ABBR)
    hard_correct = sum(correct_by_event[event] for event in HARD_EVENT_ABBR)
    middle_count = sum(count_by_event[event] for event in MIDDLE_EVENT_ABBR)
    middle_correct = sum(correct_by_event[event] for event in MIDDLE_EVENT_ABBR)
    out["PCE_A_T_F"] = float(hard_correct / hard_count) if hard_count else float("nan")
    out["PCE_6_no_AF"] = float(middle_correct / middle_count) if middle_count else float("nan")
    return out


def run_fold(args: argparse.Namespace, fold: int, run_root: Path) -> Path:
    fold_name = f"fold_{fold}"
    command = [
        sys.executable,
        str(SCRIPT_DIR / "train.py"),
        "--stage", args.stage,
        "--data-root", args.data_root,
        "--pose-root", args.pose_root,
        "--fold", str(fold),
        "--train-fraction", str(args.train_fraction),
        "--val-fraction", str(args.val_fraction),
        "--subset-seed", str(args.subset_seed),
        "--seq-len", str(args.seq_len),
        "--batch-size", str(args.batch_size),
        "--epochs", str(args.epochs),
        "--lr", str(args.lr),
        "--weight-decay", str(args.weight_decay),
        "--cbam-indices", format_int_csv(args.cbam_indices),
        "--pose-confidence-threshold", str(args.pose_confidence_threshold),
        "--pose-heatmap-batch-size", str(args.pose_heatmap_batch_size),
        "--pose-heatmap-sigma", str(args.pose_heatmap_sigma),
        "--motion-strides", format_stride_groups(args.motion_strides),
        "--num-workers", str(args.num_workers),
        "--device", args.device,
        "--ckpt-dir", str(run_root),
        "--run-name", fold_name,
        "--seed", str(args.seed),
    ]
    if not args.no_amp:
        command.append("--amp")
    latest_path = run_root / fold_name / "latest.pt"
    if args.resume_latest and latest_path.exists():
        command.extend(["--resume", str(latest_path)])

    print("\n===== Fold {} =====".format(fold), flush=True)
    print(" ".join(command), flush=True)
    subprocess.run(command, check=True)
    return run_root / fold_name


def main() -> None:
    args = parse_args()
    if args.seq_len != 64:
        raise ValueError("This paper-style MSTM experiment is fixed to seq_len=64.")
    run_root = Path(args.ckpt_dir) / args.stage
    run_root.mkdir(parents=True, exist_ok=True)

    fold_results: list[dict[str, Any]] = []
    best_logs: list[dict[str, Any]] = []
    final_logs: list[dict[str, Any]] = []
    best_prediction_paths: list[Path] = []
    final_prediction_paths: list[Path] = []

    for fold in args.folds:
        run_dir = run_fold(args, fold, run_root)
        best_metrics = load_json(run_dir / "best_metrics.json")
        final_summary = load_json(run_dir / "final_summary.json")
        best_val_logs = best_metrics.get("val_logs", {})
        final_val_logs = final_summary.get("final_val_logs", {})
        best_logs.append(best_val_logs)
        final_logs.append(final_val_logs)
        best_prediction_paths.append(run_dir / "val_predictions_best.csv")
        final_prediction_paths.append(run_dir / "val_predictions_final.csv")
        fold_results.append({
            "fold": fold,
            "run_name": run_dir.name,
            "run_dir": str(run_dir),
            "best_epoch": best_metrics.get("best_epoch"),
            "score_name": best_metrics.get("score_name"),
            "best_score": best_metrics.get("best_score"),
            "best_val_logs": best_val_logs,
            "final_val_logs": final_val_logs,
            "best_fusion_weights": best_metrics.get("fusion_weights", {}),
            "final_fusion_weights": final_summary.get("fusion_weights", {}),
            "best_checkpoint": final_summary.get("best_checkpoint"),
            "final_checkpoint": final_summary.get("final_checkpoint"),
        })

    summary = {
        "experiment": f"rgb_pose_heatmap_{args.stage}",
        "stage": args.stage,
        "components": {
            "dual_encoder": True,
            "fixed_rgb_heavy": stage_includes(args.stage, "fixed_rgb_heavy"),
            "fixed_pose_heavy": stage_includes(args.stage, "fixed_pose_heavy"),
        },
        "run_dir": str(run_root),
        "data_root": args.data_root,
        "pose_root": args.pose_root,
        "train_fraction": args.train_fraction,
        "val_fraction": args.val_fraction,
        "subset_seed": args.subset_seed,
        "folds": fold_results,
        "seq_len": args.seq_len,
        "backbone": "mobilenet_v2",
        "backbone_source": "swingnet_official",
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "lr": args.lr,
        "attention": "cbam",
        "cbam_indices": args.cbam_indices,
        "pose_confidence_threshold": args.pose_confidence_threshold,
        "pose_heatmap_batch_size": args.pose_heatmap_batch_size,
        "pose_heatmap_sigma": args.pose_heatmap_sigma,
        "motion_strides_by_stage": args.motion_strides,
        "macro_average": {
            "best": numeric_average(best_logs),
            "final": numeric_average(final_logs),
        },
        "pooled_average": {
            "best": {
                "all": summarize_prediction_csv(best_prediction_paths),
                "slow_motion": summarize_prediction_csv(best_prediction_paths, slow_filter=1),
                "real_time": summarize_prediction_csv(best_prediction_paths, slow_filter=0),
            },
            "final": {
                "all": summarize_prediction_csv(final_prediction_paths),
                "slow_motion": summarize_prediction_csv(final_prediction_paths, slow_filter=1),
                "real_time": summarize_prediction_csv(final_prediction_paths, slow_filter=0),
            },
        },
    }
    summary_path = run_root / "summary.json"
    save_json(summary, summary_path)
    print("\n===== Fold summary =====")
    print("Macro best PCE_all: {:.4f}".format(summary["macro_average"]["best"].get("PCE_all", float("nan"))))
    print("Pooled best all PCE_all: {:.4f}".format(summary["pooled_average"]["best"]["all"].get("PCE_all", float("nan"))))
    print("Pooled best slow-motion PCE_all: {:.4f}".format(summary["pooled_average"]["best"]["slow_motion"].get("PCE_all", float("nan"))))
    print("Pooled best real-time PCE_all: {:.4f}".format(summary["pooled_average"]["best"]["real_time"].get("PCE_all", float("nan"))))
    print("Saved aggregate results: {}".format(summary_path))


if __name__ == "__main__":
    main()
