from __future__ import annotations

import argparse
from dataclasses import fields
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import torch
from torch.utils.data import DataLoader

from golfphase.checkpoints import validate_model_checkpoint
from golfphase.configs import (
    EVENT_ABBR,
    EXPERIMENT_STAGES,
    HARD_EVENT_ABBR,
    MIDDLE_EVENT_ABBR,
    ModelConfig,
)
from golfphase.models import GolfEventModel
from golfphase.utils import save_json, seed_everything
from loader import DEFAULT_DATA_ROOT, DEFAULT_POSE_ROOT, GolfDBFullVideoDataset, seed_worker
from train import evaluate, write_rows_csv

SCRIPT_DIR = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        "RGB/Pose Motion-Gated MSTM eval-only runner"
    )
    parser.add_argument(
        "--stage",
        choices=EXPERIMENT_STAGES,
        default="dual_encoder",
    )
    parser.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    parser.add_argument("--pose-root", default=str(DEFAULT_POSE_ROOT),
                        help="Directory containing cached RTMPose predictions/*.json.")
    parser.add_argument("--run-root", default=str(SCRIPT_DIR.parent / "result"))
    parser.add_argument("--run-root-direct", action="store_true",
                        help="Read fold_N directly under --run-root instead of --run-root/<stage>.")
    parser.add_argument("--output-root", default=None,
                        help="Evaluation output directory (contains fold_N); checkpoints load from --run-root/<stage> unless --run-root-direct is set.")
    parser.add_argument("--disable-valid-mask", action="store_true",
                        help="Disable model-internal valid masks; still discard padded-frame predictions.")
    parser.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4])
    parser.add_argument("--val-fraction", "--data-fraction", dest="val_fraction", type=float, default=1.0,
                        help="Reproducible fraction of each validation split PKL to evaluate (0,1].")
    parser.add_argument("--subset-seed", type=int, default=42,
                        help="Seed used only for deterministic validation subset selection.")
    parser.add_argument("--checkpoint", default="best.pt", choices=["best.pt", "latest.pt", "final.pt"])
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--summary-name", default=None,
                        help="Default: summary_eval_<checkpoint>.json under run-root.")
    return parser.parse_args()


def make_val_loader(
    data_root: str,
    pose_root: str,
    fold: int,
    num_workers: int,
    val_fraction: float = 1.0,
    subset_seed: int = 42,
) -> DataLoader:
    dataset = GolfDBFullVideoDataset(
        data_root=data_root,
        pose_root=pose_root,
        fold=fold,
        split="val",
        data_fraction=val_fraction,
        subset_seed=subset_seed,
    )
    print(
        f"Validation subset fold {fold}: {len(dataset)}/{dataset.full_size} "
        f"(fraction={float(val_fraction):.4f}, seed={int(subset_seed)})"
    )
    return DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
        worker_init_fn=seed_worker,
    )


def load_model_from_checkpoint(
    checkpoint_path: Path,
    device: torch.device,
    expected_stage: str,
) -> GolfEventModel:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    saved_config, state_dict, _ = validate_model_checkpoint(
        checkpoint,
        source=str(checkpoint_path),
        expected_stage=expected_stage,
    )
    valid_config_keys = {field.name for field in fields(ModelConfig)}
    model_config = {
        key: value
        for key, value in saved_config.items()
        if key in valid_config_keys
    }

    model_cfg = ModelConfig(**model_config)
    model = GolfEventModel(model_cfg)
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()
    return model


def metric_mean_std(fold_metrics: Iterable[Dict[str, float]]) -> Tuple[Dict[str, float], Dict[str, float]]:
    metrics = list(fold_metrics)
    keys = sorted({key for row in metrics for key in row})
    mean: Dict[str, float] = {}
    std: Dict[str, float] = {}
    for key in keys:
        values = torch.tensor([float(row[key]) for row in metrics if key in row], dtype=torch.float32)
        if values.numel() == 0:
            continue
        mean[key] = float(values.mean())
        std[key] = float(values.std(unbiased=False)) if values.numel() > 1 else 0.0
    return mean, std


def aggregate_prediction_rows(rows: List[Dict[str, object]]) -> Dict[str, float]:
    present = [row for row in rows if row["correct"] != ""]
    if not present:
        return {}

    out: Dict[str, float] = {}
    total_correct = sum(int(row["correct"]) for row in present)
    out["PCE_all"] = total_correct / len(present)

    for event in EVENT_ABBR:
        event_rows = [row for row in present if row["event"] == event]
        if event_rows:
            out[f"PCE_{event}"] = sum(int(row["correct"]) for row in event_rows) / len(event_rows)

    for name, events in [("PCE_A_T_F", HARD_EVENT_ABBR), ("PCE_6_no_AF", MIDDLE_EVENT_ABBR)]:
        group_rows = [row for row in present if row["event"] in events]
        if group_rows:
            out[name] = sum(int(row["correct"]) for row in group_rows) / len(group_rows)

    abs_errors = [float(row["abs_error"]) for row in present if row["abs_error"] != ""]
    if abs_errors:
        out["MAE_frames"] = sum(abs_errors) / len(abs_errors)
    return out


def main() -> None:
    args = parse_args()
    if args.seq_len != 64:
        raise ValueError("This eval is fixed to seq_len=64.")

    seed_everything(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    run_root = Path(args.run_root) if args.run_root_direct else Path(args.run_root) / args.stage
    output_root = Path(args.output_root) if args.output_root else run_root
    checkpoint_stem = Path(args.checkpoint).stem
    summary_name = args.summary_name or f"summary_eval_{checkpoint_stem}.json"

    fold_summaries: List[Dict[str, object]] = []
    all_prediction_rows: List[Dict[str, object]] = []

    print(f"Eval checkpoint: {args.checkpoint}")
    print(f"Device: {device}")
    print(f"Valid mask: {'OFF' if args.disable_valid_mask else 'ON'}")
    print(f"Output directory: {output_root}")
    for fold in args.folds:
        fold_dir = run_root / f"fold_{fold}"
        checkpoint_path = fold_dir / args.checkpoint
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Missing checkpoint: {checkpoint_path}")

        print(f"\n===== Fold {fold} =====")
        print(f"Loading {checkpoint_path}")
        model = load_model_from_checkpoint(checkpoint_path, device, args.stage)
        if int(model.cfg.seq_len) != int(args.seq_len):
            raise ValueError(
                f"Checkpoint seq_len={model.cfg.seq_len}, but --seq-len={args.seq_len}."
            )
        val_loader = make_val_loader(
            args.data_root,
            args.pose_root,
            fold,
            args.num_workers,
            val_fraction=args.val_fraction,
            subset_seed=args.subset_seed,
        )
        metrics, prediction_rows = evaluate(
            model,
            val_loader,
            device,
            args,
            collect_predictions=True,
            desc=f"Eval fold {fold}",
        )

        output_fold_dir = output_root / f"fold_{fold}"
        output_fold_dir.mkdir(parents=True, exist_ok=True)
        metrics_path = output_fold_dir / f"eval_{checkpoint_stem}_metrics.json"
        predictions_path = output_fold_dir / f"eval_{checkpoint_stem}_predictions.csv"
        save_json({
            "fold": fold,
            "checkpoint": str(checkpoint_path),
            "use_valid_mask": not args.disable_valid_mask,
            "metrics": metrics,
        }, metrics_path)
        write_rows_csv(prediction_rows, predictions_path)

        fold_summaries.append({
            "fold": fold,
            "checkpoint": str(checkpoint_path),
            "metrics": metrics,
            "metrics_json": str(metrics_path),
            "predictions_csv": str(predictions_path),
        })
        all_prediction_rows.extend(prediction_rows)
        print(f"PCE_all={metrics.get('PCE_all', float('nan')):.4f}")

    macro_mean, macro_std = metric_mean_std([row["metrics"] for row in fold_summaries])
    micro = aggregate_prediction_rows(all_prediction_rows)
    summary = {
        "stage": args.stage,
        "checkpoint": args.checkpoint,
        "run_root": str(run_root),
        "output_root": str(output_root),
        "use_valid_mask": not args.disable_valid_mask,
        "pose_root": args.pose_root,
        "val_fraction": args.val_fraction,
        "subset_seed": args.subset_seed,
        "folds": fold_summaries,
        "macro_mean": macro_mean,
        "macro_std": macro_std,
        "micro_from_predictions": micro,
    }
    summary_path = output_root / summary_name
    save_json(summary, summary_path)

    print(f"\nSaved summary: {summary_path}")
    print(f"Macro PCE_all={macro_mean.get('PCE_all', float('nan')):.4f}")
    if micro:
        print(f"Micro PCE_all={micro.get('PCE_all', float('nan')):.4f}")


if __name__ == "__main__":
    main()
