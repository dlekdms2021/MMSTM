from __future__ import annotations

from typing import Any, Dict, Mapping
import torch


def normalize_batch(batch: Any, device: torch.device) -> Dict[str, torch.Tensor]:
    """Move a GolfDB batch to device and normalize tensor dtypes.

    Expected dictionary contract:
        video:        FloatTensor [B,T,3,H,W]
        pose_keypoints: optional FloatTensor [B,T,17,2]
        pose_scores:    optional FloatTensor [B,T,17]
        event_frames: LongTensor  [B,8]
        valid_mask:   BoolTensor   [B,T]  optional, default all True
        tolerance:    FloatTensor  [B]    optional, default 1
    """
    if isinstance(batch, Mapping):
        out: Dict[str, torch.Tensor] = {str(k): v for k, v in batch.items() if torch.is_tensor(v)}
    else:
        raise TypeError(f"Unsupported batch type: {type(batch)}")

    if "video" not in out:
        raise KeyError("Batch must contain 'video' [B,T,3,H,W]")

    # Move tensors to device.
    for k in list(out.keys()):
        out[k] = out[k].to(device, non_blocking=True)

    video = out["video"]
    if video.ndim != 5:
        raise ValueError(f"batch['video'] must be [B,T,3,H,W], got {tuple(video.shape)}")
    bsz, seq_len = video.shape[:2]

    has_keypoints = "pose_keypoints" in out
    has_scores = "pose_scores" in out
    if has_keypoints != has_scores:
        raise KeyError("pose_keypoints and pose_scores must be provided together")
    if has_keypoints:
        if out["pose_keypoints"].shape != (bsz, seq_len, 17, 2):
            raise ValueError(
                "batch['pose_keypoints'] must be [B,T,17,2], "
                f"got {tuple(out['pose_keypoints'].shape)}"
            )
        if out["pose_scores"].shape != (bsz, seq_len, 17):
            raise ValueError(
                "batch['pose_scores'] must be [B,T,17], "
                f"got {tuple(out['pose_scores'].shape)}"
            )
        out["pose_keypoints"] = out["pose_keypoints"].float()
        out["pose_scores"] = out["pose_scores"].float()

    if "valid_mask" not in out:
        out["valid_mask"] = torch.ones((bsz, seq_len), dtype=torch.bool, device=device)
    else:
        out["valid_mask"] = out["valid_mask"].bool()

    if "event_frames" in out:
        out["event_frames"] = out["event_frames"].long()
    if "tolerance" not in out:
        out["tolerance"] = torch.ones((bsz,), dtype=torch.float32, device=device)
    else:
        out["tolerance"] = out["tolerance"].float()

    return out
