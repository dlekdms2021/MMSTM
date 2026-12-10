from .configs import (
    EVENT_ABBR,
    EVENT_NAMES,
    HARD_EVENT_ABBR,
    MIDDLE_EVENT_ABBR,
    LossConfig,
    ModelConfig,
    get_preset,
)

__all__ = [
    "EVENT_ABBR",
    "EVENT_NAMES",
    "HARD_EVENT_ABBR",
    "MIDDLE_EVENT_ABBR",
    "get_preset",
    "ModelConfig",
    "LossConfig",
    "GolfEventModel",
    "GolfPhaseCriterion",
]


def __getattr__(name: str):
    if name == "GolfEventModel":
        from .models import GolfEventModel
        return GolfEventModel
    if name == "GolfPhaseCriterion":
        from .losses import GolfPhaseCriterion
        return GolfPhaseCriterion
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
