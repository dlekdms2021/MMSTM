from __future__ import annotations

from typing import Dict, Optional, Tuple
import torch
from torch import nn

from .configs import LossConfig
from .labels import gaussian_heatmaps


EPS = 1e-6


def masked_mean(x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    if mask is None:
        return x.mean()
    while mask.ndim < x.ndim:
        mask = mask.unsqueeze(-1)
    mask = mask.float()
    return (x * mask).sum() / mask.sum().clamp_min(1.0)


def gaussian_focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    valid_mask: Optional[torch.Tensor] = None,
    alpha_pos: float = 2.0,
    alpha_neg: float = 2.0,
    beta: float = 4.0,
    m: float = 0.05,
) -> torch.Tensor:
    """Improved focal loss for Gaussian event heatmaps.

    Paper-style behavior:
      - exact GT frames are positives,
      - neighboring Gaussian frames are softly discounted negatives,
      - easy negatives with p < m are suppressed.
    """
    p = torch.sigmoid(logits).clamp(EPS, 1.0 - EPS)
    pos = targets.eq(1.0)
    neg = ~pos

    pos_loss = -((1.0 - p) ** alpha_pos) * torch.log(p) * pos.float()

    pm = (p - m).clamp_min(0.0).clamp(max=1.0 - EPS)
    neg_weight = ((1.0 - targets).clamp_min(0.0) ** beta) * (pm ** alpha_neg)
    neg_loss = -neg_weight * torch.log(1.0 - pm) * neg.float()

    return masked_mean(pos_loss + neg_loss, valid_mask)


class GolfPhaseCriterion(nn.Module):
    """Gaussian focal criterion for the paper-style soft event labels."""

    def __init__(self, cfg: LossConfig):
        super().__init__()
        self.cfg = cfg

    def forward(self, outputs: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, float]]:
        logits = outputs["event_logits"]
        valid_mask = batch.get("valid_mask", None)
        event_frames = batch.get("event_frames", None)
        tolerance = batch.get("tolerance", None)

        if event_frames is None:
            raise ValueError("P2 loss requires batch['event_frames'] [B,8].")
        targets = gaussian_heatmaps(
            event_frames,
            seq_len=logits.shape[1],
            tolerance=tolerance,
            tau=self.cfg.gaussian_tau,
            k=self.cfg.gaussian_k,
            valid_mask=valid_mask,
        )
        event_loss = gaussian_focal_loss(
            logits,
            targets,
            valid_mask=valid_mask,
            alpha_pos=self.cfg.alpha_pos,
            alpha_neg=self.cfg.alpha_neg,
            beta=self.cfg.beta,
            m=self.cfg.neg_threshold_m,
        )
        value = float(event_loss.detach().cpu())
        return event_loss, {"event": value, "total": value}
