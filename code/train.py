from __future__ import annotations

import argparse
import csv
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover
    class _NoTqdm:
        def __init__(self, iterable, *args, **kwargs):
            self.iterable = iterable

        def __iter__(self):
            return iter(self.iterable)

        def set_postfix(self, *args, **kwargs):
            return None

    def tqdm(iterable, *args, **kwargs):
        return _NoTqdm(iterable)

from golfphase.batch import normalize_batch
from golfphase.checkpoints import validate_model_checkpoint
from golfphase.cli import parse_int_csv, parse_stride_groups
from golfphase.configs import EVENT_ABBR, EXPERIMENT_STAGES, get_preset
from golfphase.losses import GolfPhaseCriterion
from golfphase.metrics import pce_metrics
from golfphase.models import GolfEventModel
from golfphase.utils import save_json, seed_everything
from loader import DEFAULT_DATA_ROOT, DEFAULT_POSE_ROOT, make_loaders


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        "RGB/Pose fusion experiment runner with a Motion-Gated MSTM"
    )
    p.add_argument(
        "--stage",
        "--ablation-stage",
        dest="stage",
        choices=EXPERIMENT_STAGES,
        default="dual_encoder",
    )
    p.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    p.add_argument("--pose-root", default=str(DEFAULT_POSE_ROOT),
                   help="Directory containing cached RTMPose predictions/*.json.")
    p.add_argument("--fold", type=int, default=1)
    p.add_argument("--train-fraction", "--data-fraction", dest="train_fraction", type=float, default=1.0,
                   help="Reproducible fraction of the training split to use (0,1].")
    p.add_argument("--val-fraction", type=float, default=1.0,
                   help="Fraction of the validation split to use; default evaluates the full fold.")
    p.add_argument("--subset-seed", type=int, default=42,
                   help="Seed used only for deterministic train/val subset selection.")
    p.add_argument("--seq-len", type=int, default=64)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--epochs", type=int, default=250)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--cbam-indices", type=parse_int_csv, default=parse_int_csv("0,17,18"),
                   help="Comma-separated MobileNetV2 feature indices where CBAM is inserted.")
    p.add_argument("--pose-confidence-threshold", type=float, default=0.0,
                   help="Minimum joint confidence rendered into each joint heatmap.")
    p.add_argument("--pose-heatmap-batch-size", type=int, default=8,
                   help="Maximum number of cached-pose frames rendered per heatmap chunk.")
    p.add_argument("--pose-heatmap-sigma", type=float, default=4.0,
                   help="Gaussian sigma in RGB-image pixels for each pose joint.")
    p.add_argument(
        "--motion-strides",
        type=parse_stride_groups,
        default=parse_stride_groups("1,2,4;1,2,4;1,2,4"),
        help="Semicolon-separated multi-stride groups, one per MSTM stage.",
    )
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--ckpt-dir", default=str(Path(__file__).resolve().parent.parent / "result"))
    p.add_argument("--run-name", default=None,
                   help="Optional run folder name. Default: timestamped folder under ckpt-dir.")
    p.add_argument("--resume", default=None,
                   help="Path to latest.pt/best.pt checkpoint to continue training from.")
    return p.parse_args()


def make_model_and_criterion(args: argparse.Namespace, device: torch.device):
    if args.seq_len != 64:
        raise ValueError("This paper-style MSTM implementation is fixed to seq_len=64.")
    preset = get_preset(
        stage=args.stage,
        seq_len=args.seq_len,
        cbam_indices=args.cbam_indices,
        pose_confidence_threshold=args.pose_confidence_threshold,
        pose_heatmap_batch_size=args.pose_heatmap_batch_size,
        pose_heatmap_sigma=args.pose_heatmap_sigma,
        motion_strides_by_stage=args.motion_strides,
    )
    model_cfg = preset.model

    model = GolfEventModel(model_cfg).to(device)
    criterion = GolfPhaseCriterion(preset.loss).to(device)
    return preset, model, criterion


def average_logs(total_logs: Dict[str, float], n: int) -> Dict[str, float]:
    return {k: v / max(n, 1) for k, v in total_logs.items()}


def fusion_weight_logs(model) -> Dict[str, float]:
    weight_fn = getattr(model.fusion, "modality_weights", None)
    if weight_fn is None:
        return {}
    weights = weight_fn().detach().float().cpu()
    return {
        "fusion_weight_rgb": float(weights[0]),
        "fusion_weight_pose": float(weights[1]),
    }


def run_train_epoch(model, criterion, loader, optimizer, scaler, device, args) -> Dict[str, float]:
    model.train()
    total_logs: Dict[str, float] = {}
    n = 0
    progress = tqdm(loader, total=len(loader), desc="Train", leave=False, dynamic_ncols=True)
    for raw_batch in progress:
        batch = normalize_batch(raw_batch, device)
        optimizer.zero_grad(set_to_none=True)
        use_amp = args.amp and device.type == "cuda"
        with torch.amp.autocast("cuda", enabled=use_amp):
            outputs = model(
                batch["video"],
                valid_mask=batch.get("valid_mask"),
                pose_keypoints=batch["pose_keypoints"],
                pose_scores=batch["pose_scores"],
            )
            loss, logs = criterion(outputs, batch)
        if use_amp:
            scaler.scale(loss).backward()
            if args.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()

        for k, v in logs.items():
            total_logs[k] = total_logs.get(k, 0.0) + float(v)
        n += 1
        progress.set_postfix({k: f"{total_logs[k] / n:.4f}" for k in sorted(total_logs)})
    return average_logs(total_logs, n)


def build_prediction_rows(
    pred: torch.Tensor,
    gt: torch.Tensor,
    tolerance: torch.Tensor,
    global_start_idx: int,
    slow: Optional[torch.Tensor] = None,
    sample_indices: Optional[torch.Tensor] = None,
) -> List[Dict[str, object]]:
    """Flatten [B,8] predictions to a CSV-friendly list of rows."""
    pred_cpu = pred.detach().cpu().long()
    gt_cpu = gt.detach().cpu().long()
    tol_cpu = tolerance.detach().cpu().float().view(-1)
    slow_cpu = slow.detach().cpu().long().view(-1) if slow is not None else None
    sample_cpu = sample_indices.detach().cpu().long().view(-1) if sample_indices is not None else None
    rows: List[Dict[str, object]] = []
    bsz = pred_cpu.shape[0]
    for b in range(bsz):
        sample_idx = int(sample_cpu[b]) if sample_cpu is not None else global_start_idx + b
        slow_value = int(slow_cpu[b]) if slow_cpu is not None else ""
        for c, event_name in enumerate(EVENT_ABBR):
            gt_frame = int(gt_cpu[b, c])
            pred_frame = int(pred_cpu[b, c])
            if gt_frame < 0:
                abs_error = ""
                correct = ""
            else:
                abs_error_val = abs(pred_frame - gt_frame)
                abs_error = int(abs_error_val)
                correct = int(abs_error_val <= float(tol_cpu[b]))
            rows.append({
                "sample_idx": sample_idx,
                "slow": slow_value,
                "event": event_name,
                "pred_frame": pred_frame,
                "gt_frame": gt_frame,
                "abs_error": abs_error,
                "tolerance": float(tol_cpu[b]),
                "correct": correct,
            })
    return rows


@torch.no_grad()
def predict_full_video_event_frames(
    model,
    video: torch.Tensor,
    pose_keypoints: torch.Tensor,
    pose_scores: torch.Tensor,
    seq_len: int,
    use_valid_mask: bool = True,
) -> torch.Tensor:
    """Evaluate chunks and independently select each event on the full timeline."""
    if video.shape[0] != 1:
        raise ValueError("full-video evaluation expects batch_size=1")
    if pose_keypoints.shape[:2] != video.shape[:2] or pose_scores.shape[:2] != video.shape[:2]:
        raise ValueError("video and cached pose timelines must have identical [B,T]")
    total_len = int(video.shape[1])
    logit_chunks: List[torch.Tensor] = []

    for start in range(0, total_len, seq_len):
        end = min(start + seq_len, total_len)
        valid_len = end - start
        chunk = video[:, start:end]
        keypoint_chunk = pose_keypoints[:, start:end]
        score_chunk = pose_scores[:, start:end]
        valid_mask = torch.zeros(
            (1, seq_len), dtype=torch.bool, device=video.device
        )
        valid_mask[:, :valid_len] = True
        if valid_len < seq_len:
            pad_len = seq_len - valid_len
            repeats = (pad_len + total_len - 1) / total_len
            repeats = int(repeats)
            pad = video[:, :total_len].repeat(1, repeats, 1, 1, 1)[:, :pad_len]
            chunk = torch.cat([chunk, pad], dim=1)
            keypoint_pad = pose_keypoints[:, :total_len].repeat(1, repeats, 1, 1)[:, :pad_len]
            score_pad = pose_scores[:, :total_len].repeat(1, repeats, 1)[:, :pad_len]
            keypoint_chunk = torch.cat([keypoint_chunk, keypoint_pad], dim=1)
            score_chunk = torch.cat([score_chunk, score_pad], dim=1)
        outputs = model(
            chunk,
            valid_mask=valid_mask if use_valid_mask else None,
            pose_keypoints=keypoint_chunk,
            pose_scores=score_chunk,
        )
        logit_chunks.append(
            outputs["event_logits"][:, :valid_len, :8].detach()
        )

    full_logits = torch.cat(logit_chunks, dim=1)
    return full_logits.argmax(dim=1)


@torch.no_grad()
def evaluate(
    model,
    loader,
    device,
    args,
    collect_predictions: bool = False,
    desc: str = "Val",
) -> Tuple[Dict[str, float], List[Dict[str, object]]]:
    model.eval()
    metric_logs: Dict[str, float] = {}
    metric_counts: Dict[str, int] = {}
    prediction_rows: List[Dict[str, object]] = []
    global_sample_idx = 0

    progress = tqdm(loader, total=len(loader), desc=desc, leave=False, dynamic_ncols=True)
    for raw_batch in progress:
        batch = normalize_batch(raw_batch, device)
        bsz = int(batch["video"].shape[0])
        if bsz != 1:
            raise ValueError("full-video validation loader must use batch_size=1")

        pred = predict_full_video_event_frames(
            model,
            batch["video"],
            batch["pose_keypoints"],
            batch["pose_scores"],
            int(args.seq_len),
            use_valid_mask=not getattr(args, "disable_valid_mask", False),
        )
        metrics = pce_metrics(pred, batch["event_frames"], tolerance=batch.get("tolerance"))
        for k, v in metrics.items():
            metric_logs[k] = metric_logs.get(k, 0.0) + float(v)
            metric_counts[k] = metric_counts.get(k, 0) + 1
        if "slow" in batch:
            slow_flags = batch["slow"].long().view(-1)
            for group_name, group_value in [("slow", 1), ("real", 0)]:
                group_mask = slow_flags.eq(group_value)
                if group_mask.any():
                    group_metrics = pce_metrics(
                        pred[group_mask],
                        batch["event_frames"][group_mask],
                        tolerance=batch.get("tolerance")[group_mask] if batch.get("tolerance") is not None else None,
                    )
                    for k, v in group_metrics.items():
                        group_key = f"{k}_{group_name}"
                        metric_logs[group_key] = metric_logs.get(group_key, 0.0) + float(v)
                        metric_counts[group_key] = metric_counts.get(group_key, 0) + 1
        if collect_predictions:
            prediction_rows.extend(build_prediction_rows(
                pred,
                batch["event_frames"],
                batch["tolerance"],
                global_sample_idx,
                batch.get("slow"),
                batch.get("sample_idx"),
            ))
        progress.set_postfix({"PCE_all": f"{metrics['PCE_all']:.4f}"})
        global_sample_idx += bsz

    return {k: v / max(metric_counts.get(k, 0), 1) for k, v in metric_logs.items()}, prediction_rows


def print_epoch_summary(epoch: int, epochs: int, train_logs: Dict[str, float], val_logs: Dict[str, float], best_score: float) -> None:
    fields = [
        f"Epoch {epoch}/{epochs}",
        f"loss={train_logs.get('total', float('nan')):.4f}",
        f"PCE_all={val_logs.get('PCE_all', float('nan')):.4f}",
        f"PCE_slow={val_logs.get('PCE_all_slow', float('nan')):.4f}",
        f"PCE_real={val_logs.get('PCE_all_real', float('nan')):.4f}",
        f"MAE={val_logs.get('MAE_frames', float('nan')):.2f}",
        f"best={best_score:.4f}",
    ]
    print(" | ".join(fields))


def write_history_csv(history: List[Dict[str, object]], path: Path) -> None:
    if not history:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    # Preserve key order: epoch/time/lr first, then losses, then metrics, then extras.
    preferred = ["epoch", "elapsed_sec", "lr", "score", "best_score", "is_best"]
    keys = []
    for k in preferred:
        if any(k in row for row in history):
            keys.append(k)
    for row in history:
        for k in row.keys():
            if k not in keys:
                keys.append(k)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in history:
            writer.writerow(row)


def append_jsonl(row: Dict[str, object], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_rows_csv(rows: List[Dict[str, object]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        # Still create a file so the run directory is self-describing.
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.write("sample_idx,slow,event,pred_frame,gt_frame,abs_error,tolerance,correct\n")
        return
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def current_score(val_logs: Dict[str, float]) -> Tuple[str, float, bool]:
    """Return the checkpoint selection metric."""
    if "PCE_all" not in val_logs:
        raise KeyError("Validation did not produce PCE_all.")
    return "PCE_all", float(val_logs["PCE_all"]), True


def is_improved(score: float, best_score: Optional[float], higher_is_better: bool) -> bool:
    if best_score is None:
        return True
    if higher_is_better:
        return score > best_score
    return score < best_score


def save_checkpoint(
    path: Path,
    model,
    criterion,
    optimizer,
    scaler,
    epoch: int,
    best_score: float,
    score_name: str,
    preset,
    args: argparse.Namespace,
    train_logs: Dict[str, float],
    val_logs: Dict[str, float],
    history: List[Dict[str, object]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model": model.state_dict(),
        "criterion": criterion.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "epoch": epoch,
        "best_score": best_score,
        "score_name": score_name,
        "train_logs": train_logs,
        "val_logs": val_logs,
        "history": history,
        "fusion_weights": fusion_weight_logs(model),
        "config": preset.model.__dict__,
        "loss_config": preset.loss.__dict__,
        "args": vars(args),
    }, path)


def infer_best_epoch(history: List[Dict[str, object]], best_score: Optional[float]) -> Optional[int]:
    best_epoch: Optional[int] = None
    for row in history:
        if int(row.get("is_best", 0)):
            best_epoch = int(row["epoch"])
    if best_epoch is not None or best_score is None:
        return best_epoch
    for row in history:
        score = row.get("score")
        if isinstance(score, (int, float)) and abs(float(score) - float(best_score)) < 1e-12:
            best_epoch = int(row["epoch"])
    return best_epoch


def validate_resume_settings(checkpoint: Dict[str, object], preset, args: argparse.Namespace) -> None:
    """Reject resume runs whose model or data-selection semantics changed."""
    saved_config, _, _ = validate_model_checkpoint(
        checkpoint,
        source="Resume checkpoint",
        expected_stage=preset.model.stage,
    )
    saved_args = checkpoint.get("args", {})
    if not isinstance(saved_args, dict):
        saved_args = {}

    saved_cbam_indices = saved_config.get("cbam_indices")
    if saved_cbam_indices is None or list(saved_cbam_indices) != list(preset.model.cbam_indices):
        raise ValueError(
            "Resume checkpoint cbam_indices mismatch: "
            f"checkpoint={saved_cbam_indices}, current={preset.model.cbam_indices}."
        )
    saved_motion_strides = saved_config.get("motion_strides_by_stage")
    if [list(group) for group in saved_motion_strides] != [
        list(group) for group in preset.model.motion_strides_by_stage
    ]:
        raise ValueError(
            "Resume checkpoint motion strides mismatch: "
            f"checkpoint={saved_motion_strides}, "
            f"current={preset.model.motion_strides_by_stage}."
        )

    semantic_checks = [
        ("pose_confidence_threshold", saved_config.get("pose_confidence_threshold"), preset.model.pose_confidence_threshold),
        ("pose_heatmap_sigma", saved_config.get("pose_heatmap_sigma"), preset.model.pose_heatmap_sigma),
        ("fusion_dim", saved_config.get("fusion_dim"), preset.model.fusion_dim),
    ]
    for name, saved, current in semantic_checks:
        if saved is not None and float(saved) != float(current):
            raise ValueError(f"Resume checkpoint {name} mismatch: checkpoint={saved}, current={current}.")

    saved_loss_config = checkpoint.get("loss_config")
    if not isinstance(saved_loss_config, dict):
        raise ValueError("Resume checkpoint has no valid loss config.")
    current_loss_config = preset.loss.__dict__
    if saved_loss_config != current_loss_config:
        raise ValueError(
            "Resume checkpoint loss configuration differs from the current "
            "Gaussian-focal-only objective. Start a new run."
        )

    saved_train_fraction = saved_args.get("train_fraction", saved_args.get("data_fraction"))
    saved_val_fraction = saved_args.get("val_fraction", saved_args.get("data_fraction"))
    checks = [
        ("train_fraction", saved_train_fraction, args.train_fraction),
        ("val_fraction", saved_val_fraction, args.val_fraction),
        ("subset_seed", saved_args.get("subset_seed"), args.subset_seed),
        ("fold", saved_args.get("fold"), args.fold),
    ]
    for name, saved, current in checks:
        if saved is not None and str(saved) != str(current):
            raise ValueError(
                f"Resume checkpoint {name} mismatch: checkpoint={saved}, current={current}. "
                "Changing the evaluated subset would make best-score history incomparable."
            )


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")

    loaders = make_loaders(
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        num_workers=args.num_workers,
        data_root=args.data_root,
        pose_root=args.pose_root,
        fold=args.fold,
        augment=True,
        train_fraction=args.train_fraction,
        val_fraction=args.val_fraction,
        subset_seed=args.subset_seed,
    )
    if not isinstance(loaders, (tuple, list)) or len(loaders) != 2:
        raise ValueError("loader_fn must return (train_loader, val_loader).")
    train_loader, val_loader = loaders

    preset, model, criterion = make_model_and_criterion(args, device)
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")

    run_name = args.run_name or f"{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir = Path(args.ckpt_dir) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    save_json({
        "experiment": preset.name,
        "run_name": run_name,
        "description": preset.description,
        "model": preset.model.__dict__,
        "loss": preset.loss.__dict__,
        "args": vars(args),
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }, run_dir / "config.json")

    history: List[Dict[str, object]] = []
    history_csv = run_dir / "metrics_history.csv"
    history_jsonl = run_dir / "metrics_history.jsonl"
    best_path = run_dir / "best.pt"
    latest_path = run_dir / "latest.pt"
    final_path = run_dir / "final.pt"
    best_score: Optional[float] = None
    best_epoch: Optional[int] = None
    best_metric_name = "PCE_all"
    start_epoch = 1
    elapsed_offset = 0.0
    start_time = time.time()

    if args.resume:
        resume_path = Path(args.resume)
        if not resume_path.exists():
            raise FileNotFoundError(f"Missing resume checkpoint: {resume_path}")
        checkpoint = torch.load(resume_path, map_location=device)
        validate_resume_settings(checkpoint, preset, args)
        model.load_state_dict(checkpoint["model"], strict=True)
        criterion.load_state_dict(checkpoint["criterion"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        if checkpoint.get("scaler") is not None:
            scaler.load_state_dict(checkpoint["scaler"])
        history = list(checkpoint.get("history", []))
        best_score = float(checkpoint["best_score"]) if checkpoint.get("best_score") is not None else None
        best_metric_name = checkpoint.get("score_name", best_metric_name)
        best_epoch = infer_best_epoch(history, best_score)
        start_epoch = int(checkpoint.get("epoch", 0)) + 1
        if history:
            elapsed_offset = float(history[-1].get("elapsed_sec", 0.0))
        if start_epoch > args.epochs:
            raise ValueError(f"Checkpoint is already at epoch {start_epoch - 1}, but --epochs is {args.epochs}.")

    print(f"Experiment: {preset.name}")
    print(preset.description)
    print(f"Device: {device}")
    print(f"Run directory: {run_dir}")
    if args.resume:
        print(f"Resume checkpoint: {args.resume}")
        print(f"Starting at epoch {start_epoch}/{args.epochs}")

    for epoch in range(start_epoch, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")
        train_logs = run_train_epoch(model, criterion, train_loader, optimizer, scaler, device, args)
        val_logs, pred_rows = evaluate(model, val_loader, device, args, collect_predictions=True, desc="Val")

        score_name, score, higher_is_better = current_score(val_logs)
        best_metric_name = score_name
        improved = is_improved(score, best_score, higher_is_better)
        if improved:
            best_score = score
            best_epoch = epoch

        row: Dict[str, object] = {
            "epoch": epoch,
            "elapsed_sec": round(elapsed_offset + time.time() - start_time, 3),
            "lr": float(optimizer.param_groups[0]["lr"]),
            "score": score,
            "best_score": best_score,
            "is_best": int(improved),
        }
        row.update(train_logs)
        row.update(val_logs)
        row.update(fusion_weight_logs(model))
        history.append(row)
        write_history_csv(history, history_csv)
        append_jsonl(row, history_jsonl)

        print_epoch_summary(epoch, args.epochs, train_logs, val_logs, float(best_score))

        # Always save latest so interrupted experiments can resume/analyze the last state.
        save_checkpoint(
            latest_path, model, criterion, optimizer, scaler, epoch, float(best_score),
            best_metric_name, preset, args, train_logs, val_logs, history,
        )

        if improved:
            save_checkpoint(
                best_path, model, criterion, optimizer, scaler, epoch, float(best_score),
                best_metric_name, preset, args, train_logs, val_logs, history,
            )
            best_metrics = {
                "best_epoch": best_epoch,
                "score_name": best_metric_name,
                "best_score": best_score,
                "higher_is_better": higher_is_better,
                "train_logs": train_logs,
                "val_logs": val_logs,
                "fusion_weights": fusion_weight_logs(model),
            }
            save_json(best_metrics, run_dir / "best_metrics.json")
            write_rows_csv(pred_rows, run_dir / "val_predictions_best.csv")
            print(f"  saved best: {best_path} {best_metric_name}={best_score:.4f}")

    # Save final state and final summary, even if it is not the best epoch.
    final_val_logs, final_pred_rows = evaluate(
        model, val_loader, device, args, collect_predictions=True, desc="Final val"
    )
    save_checkpoint(
        final_path, model, criterion, optimizer, scaler, args.epochs, float(best_score),
        best_metric_name, preset, args, train_logs, final_val_logs, history,
    )
    write_rows_csv(final_pred_rows, run_dir / "val_predictions_final.csv")
    save_json({
        "experiment": preset.name,
        "run_name": run_name,
        "run_dir": str(run_dir),
        "best_epoch": best_epoch,
        "score_name": best_metric_name,
        "best_score": best_score,
        "final_val_logs": final_val_logs,
        "fusion_weights": fusion_weight_logs(model),
        "history_csv": str(history_csv),
        "history_jsonl": str(history_jsonl),
        "best_checkpoint": str(best_path),
        "latest_checkpoint": str(latest_path),
        "final_checkpoint": str(final_path),
    }, run_dir / "final_summary.json")

    print(f"Done. Best {best_metric_name}={best_score:.4f} at epoch {best_epoch}. Run saved to {run_dir}")


if __name__ == "__main__":
    main()
