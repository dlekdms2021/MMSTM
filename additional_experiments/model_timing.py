"""Time three event detectors on exactly the same GolfDB validation videos.

The proposed model uses its trained checkpoint. SwingNet loads a compatible
GolfDB state dict. Original MSTM is loaded through a user-supplied TorchScript
module or factory, since its checkpoint and code are not in this project.
"""
from __future__ import annotations

import argparse
import importlib
import json
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from common import CODE_DIR, PROJECT_DIR, best_fold, save_input_video, stage_checkpoint, validation_video

sys.path.insert(0, str(CODE_DIR))
from eval import load_model_from_checkpoint
from golfphase.configs import EXPERIMENT_STAGES, ModelConfig
from golfphase.models import MSTMEncoder, VideoBackbone
from golfphase.swingnet_mobilenet_v2 import build_swingnet_mobilenet_v2
from loader import DEFAULT_POSE_ROOT, IMAGENET_MEAN, IMAGENET_STD, load_pose_prediction, resolve_pose_prediction_dir


class SwingNet(nn.Module):
    """Official GolfDB MobileNetV2 + BiLSTM + 9-class event head layout."""

    def __init__(self, hidden: int, layers: int, bidirectional: bool):
        super().__init__()
        backbone = build_swingnet_mobilenet_v2()
        self.cnn = nn.Sequential(*list(backbone.children())[0][:19])
        self.rnn = nn.LSTM(1280, hidden, layers, batch_first=True, bidirectional=bidirectional)
        self.lin = nn.Linear(hidden * (2 if bidirectional else 1), 9)

    def forward(self, video: torch.Tensor) -> torch.Tensor:
        batch, frames, channels, height, width = video.shape
        feat = self.cnn(video.reshape(batch * frames, channels, height, width)).mean((2, 3))
        out, _ = self.rnn(feat.reshape(batch, frames, -1))
        return self.lin(out)


class IdentityMotion(nn.Module):
    def forward(self, x: torch.Tensor, valid_mask=None) -> torch.Tensor:
        return x


class ArchitectureOnlyMSTM(nn.Module):
    """RGB-only MSTM-style timing proxy, without motion gate or trained head."""

    def __init__(self):
        super().__init__()
        config = ModelConfig()
        self.backbone = VideoBackbone(config, input_channels=3)
        self.temporal = MSTMEncoder(1280, 512, 64, stages=3, blocks=2,
                                    dropout=0.1, gamma=1.5)
        self.temporal.motion_fusions = nn.ModuleList([IdentityMotion() for _ in range(3)])
        self.event_head = nn.Linear(self.temporal.out_dim, 8)

    def forward(self, video: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        return self.event_head(self.temporal(self.backbone(video), valid_mask))


def load_swingnet(path: Path, device: torch.device) -> nn.Module:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(checkpoint, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            if isinstance(checkpoint.get(key), dict):
                checkpoint = checkpoint[key]
                break
    if not isinstance(checkpoint, dict):
        raise ValueError(f"No SwingNet state dict in {path}")
    state = {}
    for key, value in checkpoint.items():
        while key.startswith(("module.", "model.")):
            key = key.split(".", 1)[1]
        state[key] = value
    if "rnn.weight_ih_l0" not in state or "lin.weight" not in state:
        raise ValueError(f"Not a compatible GolfDB SwingNet checkpoint: {path}")
    hidden = int(state["rnn.weight_ih_l0"].shape[0] // 4)
    layers = 1 + max(int(key[len("rnn.weight_ih_l"):].split("_", 1)[0]) for key in state if key.startswith("rnn.weight_ih_l") and "reverse" not in key)
    bidirectional = "rnn.weight_ih_l0_reverse" in state
    model = SwingNet(hidden, layers, bidirectional)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def load_mstm(args: argparse.Namespace, device: torch.device) -> nn.Module:
    if args.mstm_torchscript:
        return torch.jit.load(str(args.mstm_torchscript), map_location=device).eval()
    if args.mstm_factory and args.mstm_checkpoint:
        # Factory must construct and strictly load the original RGB-only MSTM.
        module_name, separator, function_name = args.mstm_factory.partition(":")
        if not separator:
            raise ValueError("--mstm-factory must be module:function")
        if args.mstm_pythonpath:
            sys.path.insert(0, str(args.mstm_pythonpath.resolve()))
        factory = getattr(importlib.import_module(module_name), function_name)
        model = factory(args.mstm_checkpoint)
        if not isinstance(model, nn.Module):
            raise TypeError("MSTM factory must return a loaded torch.nn.Module")
        return model.to(device).eval()
    raise ValueError("Supply --mstm-torchscript OR --mstm-checkpoint with --mstm-factory")


def read_video(path: Path) -> np.ndarray:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {path}")
    frames = []
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
    if not frames:
        raise RuntimeError(f"No frames in {path}")
    return np.stack(frames)


def prepare(frames: np.ndarray) -> torch.Tensor:
    video = torch.from_numpy(frames.transpose(0, 3, 1, 2).copy()).float().div_(255)
    return video.sub_(IMAGENET_MEAN[None, :, None, None]).div_(IMAGENET_STD[None, :, None, None])


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def timed(device: torch.device, function):
    synchronize(device)
    start = time.perf_counter_ns()
    result = function()
    synchronize(device)
    return result, (time.perf_counter_ns() - start) / 1e6


def unwrap_logits(output) -> torch.Tensor:
    if isinstance(output, dict):
        output = output["event_logits"]
    if isinstance(output, (tuple, list)):
        output = output[0]
    if not isinstance(output, torch.Tensor) or output.ndim != 3:
        raise ValueError("MSTM output must be [B,T,C] tensor or {'event_logits': tensor}")
    return output


@torch.inference_mode()
def predict(model: nn.Module, family: str, video: torch.Tensor, device: torch.device,
            seq_len: int, keypoints: torch.Tensor | None, scores: torch.Tensor | None,
            mstm_interface: str) -> torch.Tensor:
    total = video.shape[0]
    logits = []
    for start in range(0, total, seq_len):
        end = min(start + seq_len, total)
        valid = end - start
        chunk = video[start:end]
        if family != "swingnet" and valid < seq_len:
            pad = seq_len - valid
            repeats = (pad + total - 1) // total
            chunk = torch.cat((chunk, video.repeat(repeats, 1, 1, 1)[:pad]), 0)
        chunk = chunk.unsqueeze(0).to(device, non_blocking=False)
        if family == "swingnet":
            output = model(chunk)
        else:
            mask = torch.zeros((1, seq_len), dtype=torch.bool, device=device)
            mask[:, :valid] = True
            if family == "proposed":
                assert keypoints is not None and scores is not None
                kp = keypoints[start:end]
                sc = scores[start:end]
                if valid < seq_len:
                    pad = seq_len - valid
                    repeats = (pad + total - 1) // total
                    kp = torch.cat((kp, keypoints.repeat(repeats, 1, 1)[:pad]), 0)
                    sc = torch.cat((sc, scores.repeat(repeats, 1)[:pad]), 0)
                output = model(chunk, valid_mask=mask,
                               pose_keypoints=kp.unsqueeze(0).to(device),
                               pose_scores=sc.unsqueeze(0).to(device))
            elif mstm_interface == "video_mask":
                output = model(chunk, mask)
            else:
                output = model(chunk)
        logits.append(unwrap_logits(output)[:, :valid, :8])
    # Force actual event selection before synchronization.
    return torch.cat(logits, dim=1).argmax(dim=1).cpu()


def one_run(path: Path, family: str, model: nn.Module, device: torch.device,
            pose_dir: Path, seq_len: int, mstm_interface: str) -> dict:
    frames, decode_ms = timed(device, lambda: read_video(path))
    video, preprocess_ms = timed(device, lambda: prepare(frames))
    pose_load_ms = 0.0
    pose_preprocess_ms = 0.0
    keypoints = scores = None
    if family == "proposed":
        (keypoints_np, scores_np), pose_load_ms = timed(
            device, lambda: load_pose_prediction(pose_dir / f"{path.stem}.json", len(frames)))
        def prepare_pose():
            height, width = frames.shape[1:3]
            keypoints_np[..., 0] /= max(width - 1, 1)
            keypoints_np[..., 1] /= max(height - 1, 1)
            return torch.from_numpy(keypoints_np), torch.from_numpy(scores_np)
        (keypoints, scores), pose_preprocess_ms = timed(device, prepare_pose)
    _, model_ms = timed(device, lambda: predict(model, family, video, device, seq_len,
                                                keypoints, scores, mstm_interface))
    return {"video_id": path.stem, "frames": len(frames), "decode_ms": decode_ms,
            "preprocess_ms": preprocess_ms, "cached_pose_load_ms": pose_load_ms,
            "pose_preprocess_ms": pose_preprocess_ms,
            "model_ms": model_ms,
            "cached_total_ms": decode_ms + preprocess_ms + pose_load_ms + pose_preprocess_ms + model_ms}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=PROJECT_DIR / "data")
    parser.add_argument("--pose-root", type=Path, default=DEFAULT_POSE_ROOT)
    parser.add_argument("--fold", type=int, help="Default: highest PCE_all fold for --stage")
    parser.add_argument("--video-id", help="Validation video ID; default is the first video in the fold")
    parser.add_argument("--repeats", type=int, nargs="+", default=[1, 5, 10],
                        help="Separate repeat-count experiments (default: 1 5 10)")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--stage", choices=EXPERIMENT_STAGES, default="dual_encoder_rgb_heavy",
                        help="Fusion variant for the proposed model (default: dual_encoder_rgb_heavy)")
    parser.add_argument("--proposed-checkpoint", type=Path,
                        help="Override automatic best-checkpoint lookup for the selected stage/fold")
    parser.add_argument("--swingnet-checkpoint", type=Path)
    parser.add_argument("--mstm-torchscript", type=Path)
    parser.add_argument("--mstm-checkpoint", type=Path)
    parser.add_argument("--mstm-factory", help="module:function returning a strictly loaded original MSTM")
    parser.add_argument("--mstm-pythonpath", type=Path)
    parser.add_argument("--mstm-interface", choices=("video", "video_mask"), default="video_mask")
    parser.add_argument("--models", nargs="+", choices=("swingnet", "mstm", "proposed"),
                        default=["swingnet", "mstm", "proposed"],
                        help="Models to measure; use --models proposed when baseline checkpoints are unavailable")
    parser.add_argument("--architecture-only", action="store_true",
                        help="Use untrained SwingNet and approximate RGB-only MSTM for runtime only")
    parser.add_argument("--pose-timing", type=Path, help="Matching pose_timing.py JSON for online total estimate")
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "results/model_timing.json")
    args = parser.parse_args()
    if any(count < 1 for count in args.repeats) or len(set(args.repeats)) != len(args.repeats) or args.warmup < 0 or args.seq_len != 64:
        parser.error("repeat counts must be distinct positive integers, warmup nonnegative, seq-len 64")
    if len(set(args.models)) != len(args.models):
        parser.error("--models entries must be distinct")
    if args.pose_timing and "proposed" not in args.models:
        parser.error("--pose-timing requires --models proposed")
    if args.pose_timing and not args.pose_timing.is_file():
        parser.error(f"Pose timing file does not exist: {args.pose_timing}")
    if not args.architecture_only:
        if "swingnet" in args.models:
            if args.swingnet_checkpoint is None:
                parser.error("--swingnet-checkpoint is required for SwingNet; use --models proposed to measure only the proposed model")
            if not args.swingnet_checkpoint.is_file():
                parser.error(f"SwingNet checkpoint does not exist: {args.swingnet_checkpoint}. Replace the example path with an actual trained checkpoint, or use --models proposed")
        if "mstm" in args.models:
            if args.mstm_torchscript is not None:
                if not args.mstm_torchscript.is_file():
                    parser.error(f"MSTM TorchScript file does not exist: {args.mstm_torchscript}. Replace the example path with an actual trained model, or use --models proposed")
            elif args.mstm_factory and args.mstm_checkpoint:
                if not args.mstm_checkpoint.is_file():
                    parser.error(f"MSTM checkpoint does not exist: {args.mstm_checkpoint}")
                if args.mstm_pythonpath and not args.mstm_pythonpath.is_dir():
                    parser.error(f"MSTM Python path does not exist: {args.mstm_pythonpath}")
            else:
                parser.error("MSTM requires --mstm-torchscript or both --mstm-factory and --mstm-checkpoint; use --models proposed to measure only the proposed model")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    selected_pce = None
    if args.fold is None:
        args.fold, selected_pce = best_fold(args.stage)
        print(f"Selected {args.stage} fold {args.fold}: PCE_all={selected_pce:.6f}", flush=True)
    videos = [validation_video(args.data_root, args.fold, args.video_id)]
    pose_dir = resolve_pose_prediction_dir(args.pose_root)
    proposed_checkpoint = args.proposed_checkpoint or stage_checkpoint(args.stage, args.fold)
    if "proposed" in args.models and not proposed_checkpoint.is_file():
        parser.error(f"Proposed checkpoint does not exist: {proposed_checkpoint}")
    if args.architecture_only:
        all_models = {}
        if "swingnet" in args.models:
            all_models["swingnet"] = SwingNet(256, 1, True).to(device).eval()
        if "mstm" in args.models:
            all_models["mstm"] = ArchitectureOnlyMSTM().to(device).eval()
        if "proposed" in args.models:
            all_models["proposed"] = load_model_from_checkpoint(proposed_checkpoint, device, args.stage)
        args.mstm_interface = "video_mask"
    else:
        all_models = {}
        if "swingnet" in args.models:
            all_models["swingnet"] = load_swingnet(args.swingnet_checkpoint, device)
        if "mstm" in args.models:
            all_models["mstm"] = load_mstm(args, device)
        if "proposed" in args.models:
            all_models["proposed"] = load_model_from_checkpoint(proposed_checkpoint, device, args.stage)
    models = {name: all_models[name] for name in args.models}
    if "proposed" in models and models["proposed"].cfg.seq_len != args.seq_len:
        raise ValueError("Proposed checkpoint sequence length mismatch")
    for family, model in models.items():
        for _ in range(args.warmup):
            one_run(videos[0], family, model, device, pose_dir, args.seq_len, args.mstm_interface)
    rows = []
    for path in videos:
        for repeat_count in args.repeats:
            for repeat in range(repeat_count):
                for family, model in models.items():
                    row = one_run(path, family, model, device, pose_dir, args.seq_len, args.mstm_interface)
                    row.update({"model": family, "repeat_count": repeat_count, "repeat": repeat})
                    rows.append(row)
                    print(f"{path.stem} {family} N={repeat_count} run={repeat + 1}: {row['cached_total_ms']:.1f} ms", flush=True)
    summary = {}
    for family in models:
        by_repeat_count = {}
        for repeat_count in args.repeats:
            per_video = {}
            for path in videos:
                selected = [row for row in rows if row["model"] == family
                            and row["video_id"] == path.stem and row["repeat_count"] == repeat_count]
                per_video[path.stem] = {
                    key: statistics.mean(row[key] for row in selected)
                    for key in ("decode_ms", "preprocess_ms", "cached_pose_load_ms",
                                "pose_preprocess_ms", "model_ms", "cached_total_ms")
                }
            by_repeat_count[str(repeat_count)] = {
                "mean_ms_per_video": {key: statistics.mean(item[key] for item in per_video.values())
                                      for key in next(iter(per_video.values()))},
                "per_video_mean_ms": per_video,
            }
        summary[family] = {"by_repeat_count": by_repeat_count}
    if args.pose_timing:
        pose = json.loads(args.pose_timing.read_text(encoding="utf-8"))
        if pose["fold"] != args.fold or pose.get("video_id") != videos[0].stem:
            raise ValueError("Pose timing must use the same fold and exact video IDs")
        if set(pose.get("by_repeat_count", {})) != {str(count) for count in args.repeats}:
            raise ValueError("Pose timing must use the same repeat-count experiments")
        for repeat_count in args.repeats:
            key = str(repeat_count)
            pose_ms = pose["by_repeat_count"][key]["per_video_mean_ms"][videos[0].stem]
            item = summary["proposed"]["by_repeat_count"][key]["per_video_mean_ms"][videos[0].stem]
            summary["proposed"]["by_repeat_count"][key]["estimated_online_total_ms_per_video"] = (
                pose_ms + item["preprocess_ms"] + item["pose_preprocess_ms"] + item["model_ms"]
            )
    video_artifact = save_input_video(videos[0], args.output.parent)
    result = {
        "scope": "decode + ImageNet preprocessing + optional cached pose JSON load + pose normalization + transfer/forward/event selection; checkpoint loading excluded",
        "online_estimate_scope": "pose extraction (includes decode) + ImageNet/pose preprocessing + proposed model; excludes duplicate decode and cached JSON load",
        "device": str(device), "fold": args.fold, "video_id": videos[0].stem,
        **video_artifact,
        "video_ids": [path.stem for path in videos],
        "proposed_stage": args.stage,
        "selected_fold_pce_all": selected_pce,
        "architecture_only": args.architecture_only,
        "models": args.models,
        "repeats": args.repeats, "warmup": args.warmup,
        "checkpoints": {"swingnet": str(args.swingnet_checkpoint) if args.swingnet_checkpoint else None,
                        "mstm": str(args.mstm_torchscript or args.mstm_checkpoint) if not args.architecture_only else None,
                        "proposed": str(proposed_checkpoint)},
        "summary": summary, "samples": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    for name, item in summary.items():
        for repeat_count, group in item["by_repeat_count"].items():
            print(f"{name} N={repeat_count}: {group['mean_ms_per_video']['cached_total_ms']:.1f} ms/video (cached pipeline)")
            if name == "proposed" and args.pose_timing:
                print(f"proposed N={repeat_count} estimated online: {group['estimated_online_total_ms_per_video']:.1f} ms/video")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
