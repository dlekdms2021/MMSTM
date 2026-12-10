from __future__ import annotations

from typing import Dict, Optional, Sequence
import torch

from .configs import EVENT_ABBR, HARD_EVENT_ABBR, MIDDLE_EVENT_ABBR


@torch.no_grad()
def pce_metrics(
    pred_frames: torch.Tensor,
    gt_frames: torch.Tensor,
    tolerance: Optional[torch.Tensor] = None,
    event_names: Sequence[str] = EVENT_ABBR,
) -> Dict[str, float]:
    """Percentage of Correct Events with per-event details.

    gt_frames can contain -1 for missing events; those are ignored.
    tolerance is [B] or absent. If absent, tolerance=1.
    """
    device = pred_frames.device
    gt = gt_frames.to(device)
    present = gt.ge(0)
    if tolerance is None:
        tol = torch.ones((gt.shape[0], 1), device=device)
    else:
        tol = tolerance.to(device).float().view(-1, 1).clamp_min(1.0)
    correct = (pred_frames.float() - gt.float()).abs().le(tol) & present

    out: Dict[str, float] = {}
    all_den = present.float().sum().clamp_min(1.0)
    out["PCE_all"] = float(correct.float().sum().cpu() / all_den.cpu())
    for c, name in enumerate(event_names):
        den = present[:, c].float().sum().clamp_min(1.0)
        out[f"PCE_{name}"] = float(correct[:, c].float().sum().cpu() / den.cpu())
    # Common diagnostic groups.
    hard_idx = torch.tensor([EVENT_ABBR.index(event) for event in HARD_EVENT_ABBR], device=device)
    six_idx = torch.tensor([EVENT_ABBR.index(event) for event in MIDDLE_EVENT_ABBR], device=device)
    hard_present = present[:, hard_idx]
    six_present = present[:, six_idx]
    out["PCE_A_T_F"] = float(correct[:, hard_idx].float().sum().cpu() / hard_present.float().sum().clamp_min(1.0).cpu())
    out["PCE_6_no_AF"] = float(correct[:, six_idx].float().sum().cpu() / six_present.float().sum().clamp_min(1.0).cpu())
    mae = (pred_frames.float() - gt.float()).abs()
    out["MAE_frames"] = float((mae * present.float()).sum().cpu() / all_den.cpu())
    return out
