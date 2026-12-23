"""Shared, deterministic GolfDB validation video selection."""
from __future__ import annotations

import json
import hashlib
import os
import shutil
import tempfile
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
CODE_DIR = PROJECT_DIR / "code"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_input_video(source: Path, result_dir: Path) -> dict[str, str]:
    """Preserve the exact MP4 used for timing next to the timing JSON files."""
    source = source.resolve()
    destination = (result_dir / "input_video" / source.name).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    source_sha256 = file_sha256(source)
    if destination.is_file():
        if file_sha256(destination) != source_sha256:
            raise ValueError(f"Different video already exists at {destination}")
    else:
        with tempfile.NamedTemporaryFile(dir=destination.parent, suffix=".mp4", delete=False) as handle:
            temporary = Path(handle.name)
        try:
            shutil.copy2(source, temporary)
            if file_sha256(temporary) != source_sha256:
                raise IOError(f"Video copy failed checksum validation: {source}")
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)
    return {
        "original_video_path": str(source),
        "saved_video_path": str(destination),
        "video_sha256": source_sha256,
    }


def best_fold(stage: str) -> tuple[int, float]:
    """Select the highest validation PCE_all among a stage's four best checkpoints."""
    summary_path = PROJECT_DIR / "result" / stage / "summary_eval_best.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    candidates = []
    for item in summary.get("folds", []):
        score = item.get("metrics", {}).get("PCE_all")
        if score is not None:
            candidates.append((float(score), int(item["fold"])))
    if not candidates:
        raise ValueError(f"No fold PCE_all values in {summary_path}")
    score, fold = max(candidates, key=lambda item: (item[0], -item[1]))
    return fold, score


def stage_checkpoint(stage: str, fold: int) -> Path:
    """Find the saved best checkpoint without copying its large weight file."""
    candidates = [
        PROJECT_DIR / "result" / stage / f"fold_{fold}" / "best.pt",
        PROJECT_DIR.parent / "work" / "mmstm_checkpoint_assets" / f"{stage}_fold_{fold}_best.pt",
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(f"No best checkpoint for {stage} fold {fold}; checked {candidates}")


def validation_video(data_root: Path, fold: int, video_id: str | None = None) -> Path:
    import pandas as pd

    split = pd.read_pickle(data_root / f"val_split_{fold}.pkl")
    ids = [str(value) for value in split["id"]]
    if not ids:
        raise ValueError(f"Fold {fold} has no validation videos")
    selected = str(video_id) if video_id is not None else ids[0]
    if selected not in ids:
        raise ValueError(f"Video {selected} is not in fold {fold} validation split")
    path = data_root / "videos_160" / f"{selected}.mp4"
    if not path.is_file():
        raise FileNotFoundError(path)
    return path
