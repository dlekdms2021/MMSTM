"""Train and evaluate the motion-stride set [6, 8, 10].

The default replaces the entire [1, 2, 4] set in every MSTM stage. The model
is retrained: changing strides on an existing checkpoint is not valid. Evaluation
disables valid masks by default to match the recorded [1, 2, 4] baseline.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from common import CODE_DIR, PROJECT_DIR, best_fold
sys.path.insert(0, str(CODE_DIR))
from golfphase.configs import EXPERIMENT_STAGES


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=EXPERIMENT_STAGES, default="dual_encoder_rgb_heavy",
                        help="Fusion variant to retrain for each stride set")
    parser.add_argument("--variants", nargs="+", default=["6,8,10"],
                        help="Comma-separated stride sets; default: one set 6,8,10 in every stage")
    parser.add_argument("--folds", type=int, nargs="+",
                        help="Default: the highest-PCE fold for --stage; pass 1 2 3 4 for full 4-fold")
    parser.add_argument("--data-root", type=Path, default=PROJECT_DIR / "data")
    parser.add_argument("--pose-root", type=Path, default=PROJECT_DIR / "videos_160_body17_rtmpose_x_384x288_whole_image")
    parser.add_argument("--output-root", type=Path,
                        default=Path(__file__).parent / "results/strides_6_8_10")
    parser.add_argument("--epochs", type=int, default=250)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--subset-seed", type=int, default=42)
    parser.add_argument("--train-fraction", type=float, default=1.0)
    parser.add_argument("--val-fraction", type=float, default=1.0)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--eval-valid-mask", action="store_true",
                        help="Enable valid masks during evaluation; default is disabled to match the [1,2,4] baseline")
    args = parser.parse_args()
    selected_pce = None
    if args.folds is None:
        fold, selected_pce = best_fold(args.stage)
        args.folds = [fold]
        print(f"Selected {args.stage} fold {fold}: baseline PCE_all={selected_pce:.6f}", flush=True)
    if (args.epochs < 1 or args.batch_size < 1 or not args.folds or
            any(fold not in (1, 2, 3, 4) for fold in args.folds) or
            len(set(args.folds)) != len(args.folds)):
        parser.error("epochs and batch-size must be positive; folds must be distinct values from 1, 2, 3, 4")
    if len(args.variants) != 1:
        parser.error("Use one stride set per --output-root so results have a flat folder layout")
    summary = {}
    for variant in args.variants:
        try:
            strides = [int(value) for value in variant.split(",")]
        except ValueError as error:
            parser.error(f"Invalid variant {variant!r}: {error}")
        if not strides or any(value <= 0 for value in strides) or len(set(strides)) != len(strides):
            parser.error(f"Invalid stride set: {variant!r}")
        label = "_".join(str(value) for value in strides)
        root = args.output_root
        run_root = root / "checkpoints"
        stride_groups = ";".join([",".join(map(str, strides))] * 3)
        for fold in args.folds:
            fold_dir = run_root / f"fold_{fold}"
            config_path = fold_dir / "config.json"
            if config_path.is_file():
                existing = json.loads(config_path.read_text(encoding="utf-8"))
                old_model = existing.get("model", {})
                old_args = existing.get("args", {})
                expected = {
                    "stage": args.stage, "epochs": args.epochs, "batch_size": args.batch_size,
                    "seed": args.seed, "subset_seed": args.subset_seed,
                    "train_fraction": args.train_fraction, "val_fraction": args.val_fraction,
                    "data_root": str(args.data_root), "pose_root": str(args.pose_root),
                }
                changed = [key for key, value in expected.items() if old_args.get(key) != value]
                if old_model.get("motion_strides_by_stage") != [strides] * 3 or changed:
                    raise ValueError(f"Existing run at {fold_dir} has different settings: {changed or 'strides'}. Use a new --output-root.")
            if (fold_dir / "final.pt").is_file() and (fold_dir / "best.pt").is_file():
                print(f"Skip completed {label} fold {fold}", flush=True)
                continue
            command = [
                sys.executable, str(CODE_DIR / "train.py"), "--stage", args.stage,
                "--data-root", str(args.data_root), "--pose-root", str(args.pose_root),
                "--fold", str(fold), "--motion-strides", stride_groups,
                "--epochs", str(args.epochs), "--batch-size", str(args.batch_size),
                "--num-workers", str(args.num_workers), "--device", args.device,
                "--seed", str(args.seed), "--subset-seed", str(args.subset_seed),
                "--train-fraction", str(args.train_fraction), "--val-fraction", str(args.val_fraction),
                "--ckpt-dir", str(run_root), "--run-name", f"fold_{fold}",
            ]
            if not args.no_amp:
                command.append("--amp")
            if (fold_dir / "latest.pt").is_file():
                command.extend(["--resume", str(fold_dir / "latest.pt")])
            print("Running:", " ".join(command), flush=True)
            subprocess.run(command, check=True)
        eval_dir = root / "evaluation"
        command = [
            sys.executable, str(CODE_DIR / "eval.py"), "--stage", args.stage,
            "--run-root", str(run_root), "--run-root-direct", "--output-root", str(eval_dir),
            "--data-root", str(args.data_root), "--pose-root", str(args.pose_root),
            "--folds", *map(str, args.folds), "--device", args.device,
            "--num-workers", str(args.num_workers), "--subset-seed", str(args.subset_seed),
            "--val-fraction", str(args.val_fraction),
        ]
        if not args.eval_valid_mask:
            command.append("--disable-valid-mask")
        print("Running:", " ".join(command), flush=True)
        subprocess.run(command, check=True)
        detail = json.loads((eval_dir / "summary_eval_best.json").read_text(encoding="utf-8"))
        if detail.get("use_valid_mask") != args.eval_valid_mask or [item["fold"] for item in detail["folds"]] != args.folds:
            raise ValueError(f"Evaluation settings or folds do not match the request: {eval_dir}")
        summary[label] = {
            "motion_strides_by_stage": [strides] * 3,
            "use_valid_mask": args.eval_valid_mask,
            "pooled_pce_all": detail["micro_from_predictions"].get("PCE_all"),
            "macro_pce_all": detail["macro_mean"].get("PCE_all"),
            "eval_summary": str(eval_dir / "summary_eval_best.json"),
        }
        print(f"stride {label}: pooled PCE_all={summary[label]['pooled_pce_all']:.4f}", flush=True)
    args.output_root.mkdir(parents=True, exist_ok=True)
    output = args.output_root / ("comparison.json" if args.eval_valid_mask else "comparison_no_valid_mask.json")
    output.write_text(json.dumps({"stage": args.stage, "folds": args.folds,
                                  "selected_baseline_fold_pce_all": selected_pce,
                                  "use_valid_mask": args.eval_valid_mask, "epochs": args.epochs,
                                  "train_fraction": args.train_fraction, "val_fraction": args.val_fraction,
                                  "variants": summary}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
