from __future__ import annotations

from typing import Dict, List, Optional, Sequence
import math
import torch
from torch import nn
import torch.nn.functional as F

from .configs import ModelConfig, normalize_stage, stage_includes
from .motion import MotionGatedFusion
from .swingnet_mobilenet_v2 import build_swingnet_mobilenet_v2


RGB_CHANNELS = 3
NUM_POSE_JOINTS = 17
MOBILENET_V2_FEATURE_CHANNELS = {
    0: 32,
    1: 16,
    2: 24,
    3: 24,
    4: 32,
    5: 32,
    6: 32,
    7: 64,
    8: 64,
    9: 64,
    10: 64,
    11: 96,
    12: 96,
    13: 96,
    14: 160,
    15: 160,
    16: 160,
    17: 320,
    18: 1280,
}


def apply_temporal_mask(x: torch.Tensor, valid_mask: Optional[torch.Tensor]) -> torch.Tensor:
    if valid_mask is None:
        return x
    return x * valid_mask[:, :, None].float()


def build_backbone(
    input_channels: int = 3,
    cbam_indices: Sequence[int] = (),
    cbam_reduction: int = 16,
    cbam_spatial_kernel_size: int = 7,
) -> tuple[nn.Module, int]:
    net = build_swingnet_mobilenet_v2()
    first_conv = net.features[0][0]
    if input_channels != first_conv.in_channels:
        if input_channels != NUM_POSE_JOINTS or first_conv.in_channels != RGB_CHANNELS:
            raise ValueError(
                f"MobileNetV2 input_channels must be {RGB_CHANNELS} "
                f"or {NUM_POSE_JOINTS}."
            )
        with torch.random.fork_rng(devices=[]):
            expanded_conv = nn.Conv2d(
                input_channels,
                first_conv.out_channels,
                kernel_size=first_conv.kernel_size,
                stride=first_conv.stride,
                padding=first_conv.padding,
                dilation=first_conv.dilation,
                groups=first_conv.groups,
                bias=first_conv.bias is not None,
                padding_mode=first_conv.padding_mode,
            )
        with torch.no_grad():
            # Reuse the pretrained spatial filters without treating pose as
            # disabled channels. The scale approximately preserves the input
            # variance when expanding three RGB channels to seventeen joints.
            mean_kernel = first_conv.weight.mean(dim=1, keepdim=True)
            scale = math.sqrt(RGB_CHANNELS / float(NUM_POSE_JOINTS))
            expanded_conv.weight.copy_(
                mean_kernel.repeat(1, NUM_POSE_JOINTS, 1, 1) * scale
            )
            if first_conv.bias is not None:
                expanded_conv.bias.copy_(first_conv.bias)
        net.features[0][0] = expanded_conv

    cbam_index_set = set(int(idx) for idx in cbam_indices)
    if not cbam_index_set:
        raise ValueError("cbam_indices must contain at least one MobileNetV2 feature index.")
    unknown_indices = sorted(cbam_index_set - set(MOBILENET_V2_FEATURE_CHANNELS))
    if unknown_indices:
        raise ValueError(f"Unknown MobileNetV2 feature indices for CBAM: {unknown_indices}")

    feature_layers: List[nn.Module] = []
    for idx, layer in enumerate(net.features):
        feature_layers.append(layer)
        if idx in cbam_index_set:
            feature_layers.append(CBAM(
                MOBILENET_V2_FEATURE_CHANNELS[idx],
                reduction=cbam_reduction,
                spatial_kernel_size=cbam_spatial_kernel_size,
            ))

    backbone = nn.Sequential(
        *feature_layers,
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
    )
    return backbone, 1280


class ChannelAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        hidden = max(1, channels // reduction)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = self.mlp(self.avg_pool(x)) + self.mlp(self.max_pool(x))
        return x * gate.sigmoid()


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size: int = 7):
        super().__init__()
        if kernel_size not in (3, 7):
            raise ValueError("CBAM spatial attention kernel_size must be 3 or 7.")
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = x.mean(dim=1, keepdim=True)
        max_value = x.max(dim=1, keepdim=True).values
        gate = self.conv(torch.cat([avg, max_value], dim=1))
        return x * gate.sigmoid()


class CBAM(nn.Module):
    """Convolutional Block Attention Module used in the MSTM paper backbone."""

    def __init__(self, channels: int, reduction: int = 16, spatial_kernel_size: int = 7):
        super().__init__()
        self.channel = ChannelAttention(channels, reduction=reduction)
        self.spatial = SpatialAttention(kernel_size=spatial_kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.spatial(self.channel(x))


class VideoBackbone(nn.Module):
    """Apply a 2D backbone frame-by-frame to [B,T,C,H,W]."""

    def __init__(self, cfg: ModelConfig, input_channels: int):
        super().__init__()
        if cfg.backbone_source != "swingnet_official":
            raise ValueError("backbone_source must be 'swingnet_official'.")
        self.input_channels = int(input_channels)
        self.backbone, self.out_dim = build_backbone(
            input_channels=self.input_channels,
            cbam_indices=cfg.cbam_indices,
            cbam_reduction=cfg.cbam_reduction,
            cbam_spatial_kernel_size=cfg.cbam_spatial_kernel_size,
        )

    def forward(self, video: torch.Tensor) -> torch.Tensor:
        if video.ndim != 5:
            raise ValueError(f"video must be [B,T,C,H,W], got {tuple(video.shape)}")
        bsz, seq_len, c, h, w = video.shape
        if c != self.input_channels:
            raise ValueError(f"backbone expected {self.input_channels} channels, got {c}")
        x = video.reshape(bsz * seq_len, c, h, w)
        feat = self.backbone(x)
        return feat.reshape(bsz, seq_len, -1)


class TemporalMLPBlock(nn.Module):
    """Temporal MLPFormer block with temporal token mixer and channel MLP.

    This implementation uses a fixed sequence length, matching MLPFormer-style
    training on fixed T. For variable-length full video, resample or pad to the
    configured seq_len before using this block.
    """

    def __init__(self, seq_len: int, dim: int, channel_ratio: float = 4.0, dropout: float = 0.1):
        super().__init__()
        self.seq_len = seq_len
        self.norm1 = nn.LayerNorm(dim)
        self.temporal_mlp = nn.Sequential(
            nn.Linear(seq_len, seq_len),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(seq_len, seq_len),
            nn.Dropout(dropout),
        )
        channel_hidden_dim = int(dim * channel_ratio)
        self.norm2 = nn.LayerNorm(dim)
        self.channel_mlp = nn.Sequential(
            nn.Linear(dim, channel_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(channel_hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, valid_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        if x.shape[1] != self.seq_len:
            raise ValueError(f"TemporalMLPBlock expected T={self.seq_len}, got T={x.shape[1]}")
        x = apply_temporal_mask(x, valid_mask)
        # token mixer over time dimension: [B,T,D] -> [B,D,T] -> MLP(T) -> [B,T,D]
        y = self.norm1(x).transpose(1, 2)
        y = self.temporal_mlp(y).transpose(1, 2)
        y = apply_temporal_mask(y, valid_mask)
        x = x + y
        z = self.channel_mlp(self.norm2(x))
        z = apply_temporal_mask(z, valid_mask)
        return apply_temporal_mask(x + z, valid_mask)


def downsample_mask(mask: torch.Tensor) -> torch.Tensor:
    y = F.max_pool1d(mask.float().unsqueeze(1), kernel_size=3, stride=2, padding=1)
    return y.squeeze(1).bool()


class MSTMEncoder(nn.Module):
    """Multi-scale temporal MLPFormer encoder following the paper stage layout."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        seq_len: int,
        stages: int = 3,
        blocks: int = 2,
        dropout: float = 0.1,
        gamma: float = 1.5,
        motion_strides_by_stage: Optional[List[List[int]]] = None,
    ):
        super().__init__()
        if stages < 1:
            raise ValueError("stages must be >= 1")
        if motion_strides_by_stage is None:
            motion_strides_by_stage = [
                [1, 2, 4],
                [1, 2, 4],
                [1, 2, 4],
            ]
        if len(motion_strides_by_stage) != stages:
            raise ValueError(
                "motion_strides_by_stage length must match mstm_stages"
            )
        self.seq_len = seq_len
        self.stages = stages
        self.stage_dims = [int(round(hidden_dim * (gamma ** i))) for i in range(stages)]
        self.stage_lengths = [seq_len]
        for _ in range(1, stages):
            self.stage_lengths.append((self.stage_lengths[-1] + 1) // 2)

        self.proj = nn.Linear(input_dim, self.stage_dims[0])
        # Do not advance the global RNG: shared MSTM/head parameters then receive
        # the same initialization as the non-motion ablation under the same seed.
        with torch.random.fork_rng(devices=[]):
            self.motion_fusions = nn.ModuleList([
                MotionGatedFusion(stage_dim, strides, dropout=dropout)
                for stage_dim, strides in zip(
                    self.stage_dims,
                    motion_strides_by_stage,
                )
            ])
        self.stage_blocks = nn.ModuleList()
        self.downsamplers = nn.ModuleList()
        for s, (cur_len, cur_dim) in enumerate(zip(self.stage_lengths, self.stage_dims)):
            self.stage_blocks.append(nn.ModuleList([
                TemporalMLPBlock(seq_len=cur_len, dim=cur_dim, dropout=dropout) for _ in range(blocks)
            ]))
            if s < stages - 1:
                self.downsamplers.append(
                    nn.Conv1d(self.stage_dims[s], self.stage_dims[s + 1], kernel_size=3, stride=2, padding=1)
                )
        self.stage_projectors = nn.ModuleList([
            nn.Linear(stage_dim, hidden_dim) for stage_dim in self.stage_dims
        ])
        self.last_to_previous = nn.ModuleList([
            nn.Linear(hidden_dim, hidden_dim) for _ in range(stages - 1)
        ])
        self.out_dim = hidden_dim * stages

    def project_and_upsample(self, x: torch.Tensor, projector: nn.Linear) -> torch.Tensor:
        x = projector(x)
        if x.shape[1] != self.seq_len:
            x = F.interpolate(x.transpose(1, 2), size=self.seq_len, mode="linear", align_corners=False).transpose(1, 2)
        return x

    def forward(self, x: torch.Tensor, valid_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        if x.shape[1] != self.seq_len:
            raise ValueError(f"MSTMEncoder expected fixed T={self.seq_len}, got T={x.shape[1]}")
        x = self.proj(x)
        x = apply_temporal_mask(x, valid_mask)
        stage_outputs = []
        cur = x
        cur_mask = valid_mask
        for s in range(self.stages):
            cur = self.motion_fusions[s](cur, valid_mask=cur_mask)
            for block in self.stage_blocks[s]:
                cur = block(cur, valid_mask=cur_mask)
            stage_outputs.append(cur)
            if s < self.stages - 1:
                cur = self.downsamplers[s](cur.transpose(1, 2)).transpose(1, 2)
                if cur_mask is not None:
                    cur_mask = downsample_mask(cur_mask)
                    cur = apply_temporal_mask(cur, cur_mask)

        last_up = self.project_and_upsample(stage_outputs[-1], self.stage_projectors[-1])
        last_up = apply_temporal_mask(last_up, valid_mask)
        outputs = []
        for s, stage_output in enumerate(stage_outputs):
            up = self.project_and_upsample(stage_output, self.stage_projectors[s])
            up = apply_temporal_mask(up, valid_mask)
            if s < self.stages - 1:
                up = up + self.last_to_previous[s](last_up)
                up = apply_temporal_mask(up, valid_mask)
            outputs.append(up)
        return apply_temporal_mask(torch.cat(outputs, dim=-1), valid_mask)


class DualEncoderFusion(nn.Module):
    """Plain projected-sum fusion used by the reference dual-encoder stage."""

    def __init__(self, rgb_dim: int, pose_dim: int, fusion_dim: int):
        super().__init__()
        self.rgb_projection = nn.Sequential(
            nn.Linear(rgb_dim, fusion_dim),
            nn.LayerNorm(fusion_dim),
        )
        self.pose_projection = nn.Sequential(
            nn.Linear(pose_dim, fusion_dim),
            nn.LayerNorm(fusion_dim),
        )
        self.output_norm = nn.LayerNorm(fusion_dim)

    def forward(
        self,
        rgb_features: torch.Tensor,
        pose_features: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        rgb = apply_temporal_mask(
            self.rgb_projection(rgb_features),
            valid_mask,
        )
        pose = apply_temporal_mask(
            self.pose_projection(pose_features),
            valid_mask,
        )
        return apply_temporal_mask(
            self.output_norm(rgb + pose),
            valid_mask,
        )


class FixedWeightedDualEncoderFusion(DualEncoderFusion):
    """Fuse modalities with fixed weights whose sum matches plain fusion."""

    def __init__(
        self,
        rgb_dim: int,
        pose_dim: int,
        fusion_dim: int,
        rgb_weight: float,
        pose_weight: float,
    ):
        super().__init__(rgb_dim, pose_dim, fusion_dim)
        if rgb_weight <= 0.0 or pose_weight <= 0.0:
            raise ValueError("fixed fusion weights must be positive")
        if abs((rgb_weight + pose_weight) - 2.0) > 1e-8:
            raise ValueError("fixed fusion weights must sum to 2.0")
        self.rgb_weight = float(rgb_weight)
        self.pose_weight = float(pose_weight)

    def modality_weights(self) -> torch.Tensor:
        return self.output_norm.weight.new_tensor(
            [self.rgb_weight, self.pose_weight]
        )

    def forward(
        self,
        rgb_features: torch.Tensor,
        pose_features: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        rgb = apply_temporal_mask(self.rgb_projection(rgb_features), valid_mask)
        pose = apply_temporal_mask(self.pose_projection(pose_features), valid_mask)
        return apply_temporal_mask(
            self.output_norm(
                self.rgb_weight * rgb + self.pose_weight * pose
            ),
            valid_mask,
        )


def render_pose_heatmaps(
    keypoints: torch.Tensor,
    scores: torch.Tensor,
    height: int,
    width: int,
    sigma: float,
    confidence_threshold: float,
) -> torch.Tensor:
    """Render one confidence-weighted Gaussian heatmap per body joint.

    Args:
        keypoints: Image-normalized coordinates with shape [N,17,2].
        scores: Joint confidence values with shape [N,17].
        height/width: Heatmap size, equal to the augmented RGB frame size.
    Returns:
        Joint-preserving heatmaps with shape [N,17,H,W] in [0,1]. Channel j
        always represents COCO body joint j; joints are never max-merged.
    """
    if keypoints.ndim != 3 or keypoints.shape[-2:] != (17, 2):
        raise ValueError(f"keypoints must be [N,17,2], got {tuple(keypoints.shape)}")
    if scores.shape != keypoints.shape[:-1]:
        raise ValueError(f"scores must be [N,17], got {tuple(scores.shape)}")
    if height <= 0 or width <= 0:
        raise ValueError("heatmap height and width must be positive")
    if sigma <= 0.0:
        raise ValueError("heatmap sigma must be positive")

    confidence = torch.nan_to_num(scores.float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
    coordinates = torch.nan_to_num(keypoints.float(), nan=-1.0, posinf=-1.0, neginf=-1.0)
    x = coordinates[..., 0] * max(width - 1, 1)
    y = coordinates[..., 1] * max(height - 1, 1)
    valid = (
        (confidence >= float(confidence_threshold))
        & (confidence > 0.0)
        & (x >= 0.0)
        & (x <= float(width - 1))
        & (y >= 0.0)
        & (y <= float(height - 1))
    )

    grid_x = torch.arange(width, device=keypoints.device, dtype=torch.float32).view(1, 1, 1, width)
    grid_y = torch.arange(height, device=keypoints.device, dtype=torch.float32).view(1, 1, height, 1)
    distance_squared = (
        (grid_x - x[..., None, None]).square()
        + (grid_y - y[..., None, None]).square()
    )
    gaussians = torch.exp(-distance_squared / (2.0 * float(sigma) ** 2))
    gaussians = gaussians * confidence[..., None, None]
    gaussians = torch.where(valid[..., None, None], gaussians, torch.zeros_like(gaussians))
    return gaussians.clamp_(0.0, 1.0)


class GolfEventModel(nn.Module):
    """Configurable RGB/Pose fusion model with a shared MSTM baseline."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.stage = normalize_stage(cfg.stage)
        self.rgb_backbone = VideoBackbone(cfg, input_channels=RGB_CHANNELS)
        self.pose_backbone = VideoBackbone(
            cfg, input_channels=NUM_POSE_JOINTS
        )
        fusion_kwargs = {
            "rgb_dim": self.rgb_backbone.out_dim,
            "pose_dim": self.pose_backbone.out_dim,
            "fusion_dim": cfg.fusion_dim,
        }
        if stage_includes(self.stage, "fixed_rgb_heavy"):
            self.fusion = FixedWeightedDualEncoderFusion(
                **fusion_kwargs, rgb_weight=1.5, pose_weight=0.5
            )
        elif stage_includes(self.stage, "fixed_pose_heavy"):
            self.fusion = FixedWeightedDualEncoderFusion(
                **fusion_kwargs, rgb_weight=0.5, pose_weight=1.5
            )
        else:
            self.fusion = DualEncoderFusion(**fusion_kwargs)
        self.temporal = MSTMEncoder(
            cfg.fusion_dim,
            cfg.hidden_dim,
            cfg.seq_len,
            cfg.mstm_stages,
            cfg.mstm_blocks,
            cfg.dropout,
            cfg.mstm_gamma,
            cfg.motion_strides_by_stage,
        )
        self.event_head = nn.Linear(self.temporal.out_dim, 8)

    def build_pose_heatmaps(
        self,
        video: torch.Tensor,
        pose_keypoints: Optional[torch.Tensor] = None,
        pose_scores: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Create [B,T,17,H,W] heatmaps aligned to the augmented RGB frames."""
        if video.ndim != 5 or video.shape[2] != 3:
            raise ValueError(f"video must be RGB [B,T,3,H,W], got {tuple(video.shape)}")
        bsz, seq_len, _, height, width = video.shape
        if pose_keypoints is None or pose_scores is None:
            raise ValueError(
                "cached pose_keypoints and pose_scores must both be provided"
            )
        if pose_keypoints.shape != (bsz, seq_len, 17, 2):
            raise ValueError(
                f"pose_keypoints must be [B,T,17,2], got {tuple(pose_keypoints.shape)}"
            )
        if pose_scores.shape != (bsz, seq_len, 17):
            raise ValueError(f"pose_scores must be [B,T,17], got {tuple(pose_scores.shape)}")

        flat_keypoints = pose_keypoints.reshape(bsz * seq_len, 17, 2)
        flat_scores = pose_scores.reshape(bsz * seq_len, 17)
        heatmap_chunks = []
        chunk_size = int(self.cfg.pose_heatmap_batch_size)
        for start in range(0, flat_keypoints.shape[0], chunk_size):
            heatmap_chunks.append(render_pose_heatmaps(
                flat_keypoints[start:start + chunk_size],
                flat_scores[start:start + chunk_size],
                height=height,
                width=width,
                sigma=float(self.cfg.pose_heatmap_sigma),
                confidence_threshold=float(self.cfg.pose_confidence_threshold),
            ))
        heatmaps = torch.cat(heatmap_chunks, dim=0)
        return heatmaps.reshape(
            bsz, seq_len, NUM_POSE_JOINTS, height, width
        ).to(dtype=video.dtype)

    def forward(
        self,
        video: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
        pose_keypoints: Optional[torch.Tensor] = None,
        pose_scores: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        if pose_scores is None:
            raise ValueError("pose_scores must be provided")
        effective_pose_scores = torch.nan_to_num(
            pose_scores.float(), nan=0.0, posinf=1.0, neginf=0.0
        ).clamp(0.0, 1.0)
        pose_heatmaps = self.build_pose_heatmaps(
            video,
            pose_keypoints,
            effective_pose_scores,
        )
        rgb_features = self.rgb_backbone(video)
        pose_features = self.pose_backbone(pose_heatmaps)
        fused = self.fusion(
            rgb_features, pose_features, valid_mask=valid_mask
        )
        z = self.temporal(fused, valid_mask=valid_mask)
        logits = self.event_head(z)
        logits = apply_temporal_mask(logits, valid_mask)
        return {"event_logits": logits}
