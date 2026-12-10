from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


EXPERIMENT_STAGES = (
    "dual_encoder",
    "dual_encoder_rgb_heavy",
    "dual_encoder_pose_heavy",
)
_STAGE_COMPONENTS = {
    "dual_encoder": frozenset(),
    "dual_encoder_rgb_heavy": frozenset({"fixed_rgb_heavy"}),
    "dual_encoder_pose_heavy": frozenset({"fixed_pose_heavy"}),
}


def normalize_stage(stage: str) -> str:
    normalized = str(stage).strip().lower().replace("-", "_")
    if normalized not in _STAGE_COMPONENTS:
        choices = ", ".join(EXPERIMENT_STAGES)
        raise ValueError(f"unknown stage {stage!r}; expected one of: {choices}")
    return normalized


def stage_includes(stage: str, component: str) -> bool:
    return component in _STAGE_COMPONENTS[normalize_stage(stage)]


EVENT_NAMES = [
    "Address", "Toe-up", "Mid-backswing", "Top",
    "Mid-downswing", "Impact", "Mid-follow-through", "Finish",
]
EVENT_ABBR = ["A", "TU", "MB", "T", "MD", "I", "MFT", "F"]
HARD_EVENT_ABBR = ("A", "T", "F")
MIDDLE_EVENT_ABBR = ("TU", "MB", "T", "MD", "I", "MFT")


@dataclass
class ModelConfig:
    stage: str = "dual_encoder"
    seq_len: int = 64
    backbone_source: str = "swingnet_official"
    hidden_dim: int = 512
    fusion_dim: int = 512

    cbam_indices: List[int] = field(default_factory=lambda: [0, 17, 18])
    cbam_reduction: int = 16
    cbam_spatial_kernel_size: int = 7

    pose_confidence_threshold: float = 0.0
    pose_heatmap_batch_size: int = 8
    pose_heatmap_sigma: float = 4.0
    dropout: float = 0.1
    mstm_stages: int = 3
    mstm_blocks: int = 2
    mstm_gamma: float = 1.5
    motion_strides_by_stage: List[List[int]] = field(
        default_factory=lambda: [[1, 2, 4], [1, 2, 4], [1, 2, 4]]
    )


@dataclass
class LossConfig:
    gaussian_tau: float = 2.0
    gaussian_k: float = 2.5
    alpha_pos: float = 2.0
    alpha_neg: float = 2.0
    beta: float = 4.0
    neg_threshold_m: float = 0.05


@dataclass
class ExperimentPreset:
    name: str
    description: str
    model: ModelConfig
    loss: LossConfig


def get_preset(
    stage: str = "dual_encoder",
    seq_len: int = 64,
    cbam_indices: List[int] | None = None,
    pose_confidence_threshold: float = 0.0,
    pose_heatmap_batch_size: int = 8,
    pose_heatmap_sigma: float = 4.0,
    motion_strides_by_stage: List[List[int]] | None = None,
) -> ExperimentPreset:
    """Return a dual-encoder fusion experiment preset."""
    stage = normalize_stage(stage)
    m = ModelConfig(stage=stage, seq_len=seq_len)
    if cbam_indices is not None:
        m.cbam_indices = cbam_indices
    m.pose_confidence_threshold = float(pose_confidence_threshold)
    m.pose_heatmap_batch_size = int(pose_heatmap_batch_size)
    m.pose_heatmap_sigma = float(pose_heatmap_sigma)
    if motion_strides_by_stage is not None:
        m.motion_strides_by_stage = [
            [int(stride) for stride in strides]
            for strides in motion_strides_by_stage
        ]

    if not m.cbam_indices:
        raise ValueError("cbam_indices must contain at least one MobileNetV2 feature index")
    if not (0.0 <= m.pose_confidence_threshold <= 1.0):
        raise ValueError("pose_confidence_threshold must be in [0, 1]")
    if m.pose_heatmap_batch_size <= 0:
        raise ValueError("pose_heatmap_batch_size must be positive")
    if m.pose_heatmap_sigma <= 0.0:
        raise ValueError("pose_heatmap_sigma must be positive")
    if len(m.motion_strides_by_stage) != m.mstm_stages:
        raise ValueError(
            "motion_strides_by_stage must contain one group per MSTM stage"
        )
    if any(not strides for strides in m.motion_strides_by_stage):
        raise ValueError("each MSTM stage must contain at least one motion stride")
    if any(
        stride <= 0
        for strides in m.motion_strides_by_stage
        for stride in strides
    ):
        raise ValueError("motion strides must be positive")
    if m.fusion_dim <= 0:
        raise ValueError("fusion_dim must be positive")

    descriptions = {
        "dual_encoder": "Dual encoders with projected-sum fusion",
        "dual_encoder_rgb_heavy": (
            "Dual encoders with fixed RGB/Pose weights 1.5/0.5"
        ),
        "dual_encoder_pose_heavy": (
            "Dual encoders with fixed RGB/Pose weights 0.5/1.5"
        ),
    }
    return ExperimentPreset(
        name=f"rgb_pose_heatmap_{stage}",
        description=(
            f"{descriptions[stage]}, followed by the unchanged motion-gated MSTM."
        ),
        model=m,
        loss=LossConfig(),
    )
