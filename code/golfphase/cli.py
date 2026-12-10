from __future__ import annotations

from typing import List


def parse_int_csv(value: str) -> List[int]:
    value = value.strip()
    if value.lower() in {"", "none", "off"}:
        return []
    return [int(part.strip()) for part in value.split(",") if part.strip()]


def parse_stride_groups(value: str) -> List[List[int]]:
    groups: List[List[int]] = []
    for group in value.split(";"):
        group = group.strip()
        if not group:
            continue
        strides = [int(part.strip()) for part in group.split(",") if part.strip()]
        if not strides:
            raise ValueError("each motion-stride stage must contain at least one stride")
        if any(stride <= 0 for stride in strides):
            raise ValueError("motion strides must be positive")
        groups.append(strides)
    if not groups:
        raise ValueError(
            "motion strides must contain at least one stage, "
            "e.g. 1,2,4;1,2,4;1,2,4"
        )
    return groups


def format_int_csv(values: List[int]) -> str:
    return ",".join(str(value) for value in values) if values else "none"


def format_stride_groups(groups: List[List[int]]) -> str:
    return ";".join(",".join(str(value) for value in group) for group in groups)
