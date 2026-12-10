from __future__ import annotations

from typing import Iterable, List, Optional

import torch
from torch import nn


def shift_tokens(x: torch.Tensor, shift: int) -> torch.Tensor:
    """Shift temporal tokens with boundary replication."""
    if shift == 0:
        return x
    bsz, seq_len, _ = x.shape
    if abs(shift) >= seq_len:
        boundary = x[:, :1, :] if shift > 0 else x[:, -1:, :]
        return boundary.expand_as(x)
    if shift > 0:
        pad = x[:, :1, :].expand(bsz, shift, x.shape[-1])
        return torch.cat([pad, x[:, :-shift, :]], dim=1)
    shift = abs(shift)
    pad = x[:, -1:, :].expand(bsz, shift, x.shape[-1])
    return torch.cat([x[:, shift:, :], pad], dim=1)


class MultiStrideMotionBuilder(nn.Module):
    """Build bidirectional signed and magnitude motion features from tokens."""

    def __init__(self, strides: Iterable[int]):
        super().__init__()
        self.strides: List[int] = [int(stride) for stride in strides]
        if not self.strides:
            raise ValueError("MotionGatedFusion requires at least one stride")
        if any(stride <= 0 for stride in self.strides):
            raise ValueError("motion strides must be positive")

    @property
    def multiplier(self) -> int:
        # Per stride: previous signed, next signed, previous abs, next abs.
        return 4 * len(self.strides)

    def forward(
        self,
        x: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        motions = []
        for stride in self.strides:
            previous = shift_tokens(x, stride)
            following = shift_tokens(x, -stride)
            previous_diff = x - previous
            next_diff = following - x
            motions.extend([
                previous_diff,
                next_diff,
                previous_diff.abs(),
                next_diff.abs(),
            ])
        motion = torch.cat(motions, dim=-1)
        if valid_mask is not None:
            motion = motion * valid_mask[:, :, None].to(
                dtype=motion.dtype
            )
        return motion


class MotionGatedFusion(nn.Module):
    """Fuse tokens and multi-stride motion as x + sigmoid(g) * adapter(motion)."""

    def __init__(
        self,
        feature_dim: int,
        strides: Iterable[int],
        dropout: float = 0.1,
    ):
        super().__init__()
        self.builder = MultiStrideMotionBuilder(strides)
        motion_dim = feature_dim * self.builder.multiplier
        self.adapter = nn.Sequential(
            nn.Linear(motion_dim, feature_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feature_dim, feature_dim),
        )
        self.gate = nn.Sequential(
            nn.Linear(feature_dim + motion_dim, feature_dim),
            nn.GELU(),
            nn.Linear(feature_dim, feature_dim),
            nn.Sigmoid(),
        )
        self.norm = nn.LayerNorm(feature_dim)

    def forward(
        self,
        x: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        motion = self.builder(x, valid_mask=valid_mask)
        gate = self.gate(torch.cat([x, motion], dim=-1))
        fused = x + gate * self.adapter(motion)
        if valid_mask is not None:
            fused = fused * valid_mask[:, :, None].float()
        fused = self.norm(fused)
        if valid_mask is not None:
            fused = fused * valid_mask[:, :, None].float()
        return fused
