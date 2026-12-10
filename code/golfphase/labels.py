from __future__ import annotations

from typing import Optional
import torch

def gaussian_heatmaps(
    event_frames: torch.Tensor,
    seq_len: int,
    tolerance: Optional[torch.Tensor] = None,
    tau: float = 2.0,
    k: float = 2.5,
    valid_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Build event-wise 1D Gaussian soft labels.

    Args:
        event_frames: [B, 8], event index in current sequence, -1 if absent.
        seq_len: T.
        tolerance: [B] or scalar tensor. If absent, 1 is used.
        tau: radius multiplier, r = tau * tolerance.
        k: sigma denominator, sigma = r / k.
        valid_mask: optional [B,T], invalid positions are zeroed.
    Returns:
        heatmaps: [B, T, 8] in [0,1]. Exact GT event frames have value 1.
    """
    device = event_frames.device
    bsz = event_frames.shape[0]
    t = torch.arange(seq_len, device=device).view(1, seq_len, 1).float()
    centers = event_frames[:, None, :].float()  # [B,1,8]
    present = event_frames[:, None, :].ge(0)

    if tolerance is None:
        tol = torch.ones((bsz, 1, 1), device=device)
    else:
        tol = tolerance.to(device=device, dtype=torch.float32).view(bsz, 1, 1).clamp_min(1.0)

    radius = tau * tol
    sigma = (radius / max(k, 1e-6)).clamp_min(1e-6)
    dist = (t - centers).abs()
    heat = torch.exp(-(dist ** 2) / (2.0 * sigma ** 2))
    heat = heat * dist.le(radius).float() * present.float()

    # ensure exact frame value is one even when radius is tiny
    exact = dist.eq(0) & present
    heat = torch.where(exact, torch.ones_like(heat), heat)

    if valid_mask is not None:
        heat = heat * valid_mask[:, :, None].float()
    return heat.clamp_(0.0, 1.0)
