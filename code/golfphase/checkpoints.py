from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .configs import normalize_stage, stage_includes


_REQUIRED_DUAL_KEYS = {
    "fusion.rgb_projection.0.weight",
    "fusion.pose_projection.0.weight",
    "fusion.output_norm.weight",
}
_FORBIDDEN_PREFIXES = ("reliability_encoder.", "tempo_head.")


def validate_model_checkpoint(
    checkpoint: Mapping[str, Any],
    source: str,
    expected_stage: str | None = None,
) -> tuple[dict[str, Any], Mapping[str, Any], str]:
    """Validate the shared model/config contract of a saved checkpoint."""
    saved_config = checkpoint.get("config")
    if not isinstance(saved_config, dict):
        raise ValueError(f"{source} has no valid model config.")
    state_dict = checkpoint.get("model")
    if not isinstance(state_dict, Mapping):
        raise ValueError(f"{source} has no valid model state dict.")
    if saved_config.get("backbone_source") != "swingnet_official":
        raise ValueError(
            f"{source} was not trained with the official SwingNet MobileNetV2."
        )

    saved_stage = normalize_stage(saved_config.get("stage", "dual_encoder"))
    if expected_stage is not None:
        normalized_expected = normalize_stage(expected_stage)
        if saved_stage != normalized_expected:
            raise ValueError(
                f"{source} stage is {saved_stage}, expected {normalized_expected}."
            )

    rgb_first_conv = state_dict.get("rgb_backbone.backbone.0.0.weight")
    pose_first_conv = state_dict.get("pose_backbone.backbone.0.0.weight")
    if (
        rgb_first_conv is None
        or rgb_first_conv.ndim != 4
        or rgb_first_conv.shape[1] != 3
        or pose_first_conv is None
        or pose_first_conv.ndim != 4
        or pose_first_conv.shape[1] != 17
    ):
        raise ValueError(f"{source} is not an RGB/Pose dual-encoder checkpoint.")

    missing_dual_keys = sorted(_REQUIRED_DUAL_KEYS - set(state_dict))
    if missing_dual_keys:
        raise ValueError(
            f"{source} is missing dual-encoder modules: "
            + ", ".join(missing_dual_keys)
        )

    fixed_components = ("fixed_rgb_heavy", "fixed_pose_heavy")
    if sum(stage_includes(saved_stage, name) for name in fixed_components) > 1:
        raise ValueError(f"{source} has an invalid fixed-fusion stage.")

    if any(key.startswith(_FORBIDDEN_PREFIXES) for key in state_dict):
        raise ValueError(
            f"{source} contains excluded reliability or tempo modules."
        )

    saved_cbam_indices = saved_config.get("cbam_indices")
    cbam_spatial_keys = [
        key for key in state_dict if key.endswith(".spatial.conv.weight")
    ]
    if (
        not isinstance(saved_cbam_indices, (list, tuple))
        or not saved_cbam_indices
        or len(cbam_spatial_keys) != 2 * len(saved_cbam_indices)
    ):
        raise ValueError(f"{source} does not match the dual-encoder CBAM layout.")

    saved_motion_strides = saved_config.get("motion_strides_by_stage")
    if (
        not isinstance(saved_motion_strides, (list, tuple))
        or not saved_motion_strides
    ):
        raise ValueError(f"{source} has no valid motion-stride configuration.")
    required_motion_keys = {
        f"temporal.motion_fusions.{stage}.{branch}.0.weight"
        for stage in range(len(saved_motion_strides))
        for branch in ("adapter", "gate")
    }
    missing_motion_keys = sorted(required_motion_keys - set(state_dict))
    if missing_motion_keys:
        raise ValueError(
            f"{source} is missing MotionGatedFusion modules: "
            + ", ".join(missing_motion_keys)
        )

    return saved_config, state_dict, saved_stage
