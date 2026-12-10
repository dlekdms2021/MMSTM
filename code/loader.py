from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset


IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data"
DEFAULT_POSE_ROOT = PROJECT_ROOT / "videos_160_body17_rtmpose_x_384x288_whole_image"
COCO17_FLIP_INDEX = np.asarray(
    [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15],
    dtype=np.int64,
)


def resolve_pose_prediction_dir(pose_root: str | Path) -> Path:
    pose_root = Path(pose_root)
    prediction_dir = pose_root / "predictions"
    return prediction_dir if prediction_dir.is_dir() else pose_root


def load_pose_prediction(path: Path, expected_frames: int) -> tuple[np.ndarray, np.ndarray]:
    """Load cached whole-image RTMPose output as pixel coordinates and scores."""
    if not path.exists():
        raise FileNotFoundError(f"missing cached pose prediction: {path}")
    with path.open("r", encoding="utf-8") as handle:
        records = json.load(handle)
    if len(records) != int(expected_frames):
        raise ValueError(
            f"pose/video frame mismatch for {path}: pose={len(records)}, video={expected_frames}"
        )

    keypoints = np.zeros((expected_frames, 17, 2), dtype=np.float32)
    scores = np.zeros((expected_frames, 17), dtype=np.float32)
    for expected_id, record in enumerate(records):
        frame_id = int(record.get("frame_id", expected_id))
        if frame_id != expected_id:
            raise ValueError(
                f"non-contiguous pose frame_id in {path}: expected {expected_id}, got {frame_id}"
            )
        instances = record.get("instances") or []
        if not instances:
            continue
        instance = instances[0]
        frame_keypoints = np.asarray(instance.get("keypoints", []), dtype=np.float32)
        frame_scores = np.asarray(instance.get("keypoint_scores", []), dtype=np.float32)
        if frame_keypoints.shape != (17, 2) or frame_scores.shape != (17,):
            raise ValueError(
                f"invalid body-17 pose shape at frame {frame_id} in {path}: "
                f"keypoints={frame_keypoints.shape}, scores={frame_scores.shape}"
            )
        keypoints[frame_id] = frame_keypoints
        scores[frame_id] = frame_scores
    return keypoints, scores


def deterministic_subset(
    dataframe: pd.DataFrame,
    fraction: float,
    seed: int,
) -> pd.DataFrame:
    """Select a reproducible fraction without modifying the source split file."""
    fraction = float(fraction)
    if not 0.0 < fraction <= 1.0:
        raise ValueError(f"data_fraction must be in (0, 1], got {fraction}")

    dataframe = dataframe.reset_index(drop=False).rename(columns={"index": "_source_index"})
    if fraction == 1.0 or len(dataframe) == 0:
        return dataframe.reset_index(drop=True)

    subset_size = max(1, int(round(len(dataframe) * fraction)))
    rng = np.random.default_rng(int(seed))
    selected = np.sort(rng.choice(len(dataframe), size=subset_size, replace=False))
    return dataframe.iloc[selected].reset_index(drop=True)


def seed_worker(_worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def window_event_frames(events: np.ndarray, start: int, seq_len: int, frame_count: int) -> np.ndarray:
    event_positions = np.asarray(events[1:-1], dtype=np.int64)
    local = (event_positions - int(start)) % int(frame_count)
    present = local < seq_len
    out = np.full(8, -1, dtype=np.int64)
    out[present] = local[present]
    return out


def full_swing_tolerance(events: np.ndarray) -> int:
    event_positions = np.asarray(events[1:-1], dtype=np.int64)
    return max(round((int(event_positions[5]) - int(event_positions[0])) / 30.0), 1)


def choose_train_start(frame_count: int) -> int:
    """Choose a paper-style training start uniformly from the video timeline.

    SwingNet/MSTM use fixed-length 64-frame training sequences whose starting
    frame is randomly selected from the input video. If the sequence reaches the
    end, frames loop from the beginning of the same video.
    """
    if frame_count <= 0:
        return 0
    return int(np.random.randint(0, frame_count))


class GolfDBPaperTrainDataset(Dataset):
    def __init__(
        self,
        data_root: str | Path,
        fold: int,
        split: Literal["train"],
        seq_len: int = 64,
        augment: bool = False,
        hflip_prob: float = 0.5,
        affine_degrees: float = 5.0,
        affine_shear: float = 5.0,
        data_fraction: float = 1.0,
        subset_seed: int = 42,
        pose_root: str | Path = DEFAULT_POSE_ROOT,
    ) -> None:
        if seq_len != 64:
            raise ValueError("This paper-style MSTM implementation is intended for seq_len=64.")
        data_root = Path(data_root)
        self.seq_len = int(seq_len)
        self.augment = bool(augment)
        self.hflip_prob = float(hflip_prob)
        self.affine_degrees = float(affine_degrees)
        self.affine_shear = float(affine_shear)

        split_path = data_root / f"{split}_split_{int(fold)}.pkl"
        full_df = pd.read_pickle(split_path).reset_index(drop=True)
        self.full_size = len(full_df)
        self.df = deterministic_subset(full_df, data_fraction, subset_seed)
        self.video_dir = data_root / "videos_160"
        self.pose_dir = resolve_pose_prediction_dir(pose_root)
        self._frame_count_cache: dict[int | str, int] = {}
        self._pose_cache: dict[int | str, tuple[np.ndarray, np.ndarray]] = {}

    def __len__(self) -> int:
        return len(self.df)

    def _frame_count(self, video_id: int | str) -> int:
        if video_id in self._frame_count_cache:
            return self._frame_count_cache[video_id]
        video_path = self.video_dir / f"{video_id}.mp4"
        cap = cv2.VideoCapture(str(video_path))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        if frame_count <= 0:
            raise RuntimeError(f"failed to read frame count from {video_path}")
        self._frame_count_cache[video_id] = frame_count
        return frame_count

    def _pose(self, video_id: int | str, frame_count: int) -> tuple[np.ndarray, np.ndarray]:
        if video_id not in self._pose_cache:
            self._pose_cache[video_id] = load_pose_prediction(
                self.pose_dir / f"{video_id}.json",
                expected_frames=frame_count,
            )
        return self._pose_cache[video_id]

    def _read_contiguous_frames(self, video_id: int | str, start: int, frame_count: int, total_len: int) -> np.ndarray:
        video_path = self.video_dir / f"{video_id}.mp4"
        cap = cv2.VideoCapture(str(video_path))
        frames = []
        remaining = int(total_len)
        cursor = int(start) % int(frame_count)
        while remaining > 0:
            run_len = min(remaining, int(frame_count) - cursor)
            cap.set(cv2.CAP_PROP_POS_FRAMES, cursor)
            for offset in range(run_len):
                ok, image = cap.read()
                if not ok:
                    cap.release()
                    raise RuntimeError(f"failed to read frame {(cursor + offset) % int(frame_count)} from video {video_id}")
                frames.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            remaining -= run_len
            cursor = 0
        cap.release()

        if len(frames) != total_len:
            raise RuntimeError(f"failed to build {total_len} frames from {video_path}")
        return np.asarray(frames, dtype=np.uint8)

    def _augment(
        self,
        frames: np.ndarray,
        keypoints: np.ndarray,
        scores: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not self.augment:
            return frames, keypoints, scores

        keypoints = keypoints.copy()
        scores = scores.copy()
        height, width = frames.shape[1:3]

        if self.hflip_prob > 0.0 and np.random.random() < self.hflip_prob:
            frames = np.ascontiguousarray(frames[:, :, ::-1, :])
            keypoints[..., 0] = (width - 1) - keypoints[..., 0]
            keypoints = np.ascontiguousarray(keypoints[:, COCO17_FLIP_INDEX])
            scores = np.ascontiguousarray(scores[:, COCO17_FLIP_INDEX])

        if self.affine_degrees <= 0.0 and self.affine_shear <= 0.0:
            return frames, keypoints, scores

        center = ((width - 1) * 0.5, (height - 1) * 0.5)
        angle = np.random.uniform(-self.affine_degrees, self.affine_degrees) if self.affine_degrees > 0.0 else 0.0
        shear = np.deg2rad(np.random.uniform(-self.affine_shear, self.affine_shear)) if self.affine_shear > 0.0 else 0.0

        matrix = cv2.getRotationMatrix2D(center, angle, 1.0).astype(np.float32)
        if shear != 0.0:
            shear_matrix = np.asarray(
                [[1.0, np.tan(shear), -center[1] * np.tan(shear)], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                dtype=np.float32,
            )
            affine_matrix = np.vstack([matrix, [0.0, 0.0, 1.0]]).astype(np.float32)
            matrix = np.matmul(shear_matrix, affine_matrix)[:2]

        frames = np.asarray([
            cv2.warpAffine(
                frame,
                matrix,
                (width, height),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(0, 0, 0),
            )
            for frame in frames
        ])
        homogeneous = np.concatenate(
            [keypoints, np.ones((*keypoints.shape[:-1], 1), dtype=np.float32)],
            axis=-1,
        )
        keypoints = np.matmul(homogeneous, matrix.T).astype(np.float32, copy=False)
        return frames, keypoints, scores

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        row = self.df.loc[idx, :]
        events = row["events"].copy()
        events -= events[0]

        frame_count = self._frame_count(row["id"])
        start = choose_train_start(frame_count)

        event_frames = window_event_frames(events, start, self.seq_len, frame_count)

        frames = self._read_contiguous_frames(row["id"], start, frame_count, self.seq_len)
        all_keypoints, all_scores = self._pose(row["id"], frame_count)
        pose_indices = (start + np.arange(self.seq_len)) % frame_count
        keypoints = all_keypoints[pose_indices]
        scores = all_scores[pose_indices]
        frames, keypoints, scores = self._augment(frames, keypoints, scores)

        height, width = frames.shape[1:3]
        keypoints = keypoints.copy()
        keypoints[..., 0] /= max(width - 1, 1)
        keypoints[..., 1] /= max(height - 1, 1)

        video = torch.from_numpy(frames.transpose(0, 3, 1, 2)).float().div_(255.0)
        video = video.sub_(IMAGENET_MEAN[None, :, None, None]).div_(IMAGENET_STD[None, :, None, None])
        valid_mask = torch.ones(self.seq_len, dtype=torch.bool)

        tolerance_value = full_swing_tolerance(events)

        return {
            "video": video,
            "pose_keypoints": torch.from_numpy(keypoints).float(),
            "pose_scores": torch.from_numpy(scores).float(),
            "event_frames": torch.from_numpy(event_frames).long(),
            "valid_mask": valid_mask,
            "tolerance": torch.tensor(tolerance_value, dtype=torch.float32),
        }


class GolfDBFullVideoDataset(Dataset):
    def __init__(
        self,
        data_root: str | Path,
        fold: int,
        split: Literal["val"] = "val",
        data_fraction: float = 1.0,
        subset_seed: int = 42,
        pose_root: str | Path = DEFAULT_POSE_ROOT,
    ) -> None:
        data_root = Path(data_root)
        split_path = data_root / f"{split}_split_{int(fold)}.pkl"
        full_df = pd.read_pickle(split_path).reset_index(drop=True)
        self.full_size = len(full_df)
        self.df = deterministic_subset(full_df, data_fraction, subset_seed)
        self.video_dir = data_root / "videos_160"
        self.pose_dir = resolve_pose_prediction_dir(pose_root)
        self._pose_cache: dict[int | str, tuple[np.ndarray, np.ndarray]] = {}

    def __len__(self) -> int:
        return len(self.df)

    def _pose(self, video_id: int | str, frame_count: int) -> tuple[np.ndarray, np.ndarray]:
        if video_id not in self._pose_cache:
            self._pose_cache[video_id] = load_pose_prediction(
                self.pose_dir / f"{video_id}.json",
                expected_frames=frame_count,
            )
        return self._pose_cache[video_id]

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        row = self.df.loc[idx, :]
        events = row["events"].copy()
        events -= events[0]

        cap = cv2.VideoCapture(str(self.video_dir / f"{row['id']}.mp4"))
        frames = []
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        for pos in range(frame_count):
            ok, image = cap.read()
            if not ok:
                cap.release()
                raise RuntimeError(f"failed to read frame {pos} from video {row['id']}")
            frames.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        cap.release()

        event_frames = np.asarray(events[1:-1], dtype=np.int64)
        tolerance = full_swing_tolerance(events)

        frames_np = np.asarray(frames, dtype=np.uint8)
        keypoints, scores = self._pose(row["id"], frame_count)
        keypoints = keypoints.copy()
        height, width = frames_np.shape[1:3]
        keypoints[..., 0] /= max(width - 1, 1)
        keypoints[..., 1] /= max(height - 1, 1)
        video = torch.from_numpy(frames_np.transpose(0, 3, 1, 2)).float().div_(255.0)
        video = video.sub_(IMAGENET_MEAN[None, :, None, None]).div_(IMAGENET_STD[None, :, None, None])

        return {
            "video": video,
            "pose_keypoints": torch.from_numpy(keypoints).float(),
            "pose_scores": torch.from_numpy(scores).float(),
            "event_frames": torch.from_numpy(event_frames).long(),
            "valid_mask": torch.ones(frame_count, dtype=torch.bool),
            "tolerance": torch.tensor(tolerance, dtype=torch.float32),
            "slow": torch.tensor(int(row.get("slow", 0)), dtype=torch.long),
            "sample_idx": torch.tensor(int(row["_source_index"]), dtype=torch.long),
        }


def make_loaders(
    batch_size: int,
    seq_len: int,
    num_workers: int = 4,
    data_root: str = str(DEFAULT_DATA_ROOT),
    fold: int = 1,
    augment: bool = True,
    hflip_prob: float = 0.5,
    affine_degrees: float = 5.0,
    affine_shear: float = 5.0,
    train_fraction: float = 1.0,
    val_fraction: float = 1.0,
    subset_seed: int = 42,
    pose_root: str = str(DEFAULT_POSE_ROOT),
):
    train_ds = GolfDBPaperTrainDataset(
        data_root=data_root,
        fold=fold,
        split="train",
        seq_len=seq_len,
        augment=augment,
        hflip_prob=hflip_prob,
        affine_degrees=affine_degrees,
        affine_shear=affine_shear,
        data_fraction=train_fraction,
        subset_seed=subset_seed,
        pose_root=pose_root,
    )
    val_ds = GolfDBFullVideoDataset(
        data_root=data_root,
        fold=fold,
        split="val",
        data_fraction=val_fraction,
        subset_seed=subset_seed,
        pose_root=pose_root,
    )
    print(
        f"Data subset fold {fold}: "
        f"train {len(train_ds)}/{train_ds.full_size} "
        f"(fraction={float(train_fraction):.4f}), "
        f"val {len(val_ds)}/{val_ds.full_size} "
        f"(fraction={float(val_fraction):.4f}, seed={int(subset_seed)})"
    )
    loader_kwargs = {
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
        "persistent_workers": num_workers > 0,
        "worker_init_fn": seed_worker,
    }
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        **loader_kwargs,
    )
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, drop_last=False, **loader_kwargs)
    return train_loader, val_loader
