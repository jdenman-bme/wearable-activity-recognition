"""Load and check the UCI HAR dataset.

The dataset arrives as whitespace-separated text. ``load_partition`` parses it once and
keeps a binary copy in ``data/processed`` so later runs start quickly.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ACTIVITIES, CHANNELS, DATASET_DIR, PROCESSED_DIR, WINDOW_LENGTH

PARTITIONS = ("train", "test")
# File name stem in the dataset for each group of three channels.
_FILE_STEMS = {"total_acc": "total_acc", "body_acc": "body_acc", "gyro": "body_gyro"}


@dataclass(frozen=True)
class HARPartition:
    """One partition. Row i of every attribute describes the same 2.56 s window."""

    name: str
    features: pd.DataFrame  # the 561 supplied features, scaled to [-1, 1] by the authors
    signals: np.ndarray  # (windows, 9 channels, 128 samples); g and rad/s
    labels: np.ndarray  # activity codes 1 to 6
    participants: np.ndarray  # participant IDs 1 to 30

    def __len__(self) -> int:
        return len(self.labels)


def dataset_available(root: Path = DATASET_DIR) -> bool:
    return (Path(root) / "train" / "X_train.txt").exists()


def unique_feature_names(names: list[str]) -> list[str]:
    """Make the published feature names unique.

    42 ``bandsEnergy`` names each appear three times, because the authors left out the
    axis. The repeats come in three consecutive blocks, so they are labelled X, Y and Z
    in order. That labelling is inferred from the file order, not stated by the authors.
    """
    totals, seen, result = Counter(names), Counter(), []
    for name in names:
        if totals[name] == 1:
            result.append(name)
            continue
        if totals[name] != 3:
            raise ValueError(f"Expected 1 or 3 occurrences of {name!r}, found {totals[name]}")
        result.append(f"{name}-{'XYZ'[seen[name]]}")
        seen[name] += 1
    return result


def read_feature_names(root: Path = DATASET_DIR) -> list[str]:
    lines = (Path(root) / "features.txt").read_text().splitlines()
    return unique_feature_names([line.split(maxsplit=1)[1] for line in lines if line.strip()])


def _read_matrix(path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing. Run: python scripts/download_data.py")
    return pd.read_csv(path, sep=r"\s+", header=None).to_numpy(dtype=float)


def validate_partition(part: HARPartition) -> None:
    """Raise ValueError if the partition is inconsistent or has missing values."""
    n = len(part.labels)
    if n == 0:
        raise ValueError(f"The {part.name} partition is empty")
    if part.signals.shape != (n, len(CHANNELS), WINDOW_LENGTH):
        raise ValueError(f"Unexpected signal shape {part.signals.shape} for {n} windows")
    if len(part.features) != n or len(part.participants) != n:
        raise ValueError("Features, participants and labels have different lengths")
    unknown = set(np.unique(part.labels)) - set(ACTIVITIES)
    if unknown:
        raise ValueError(f"Unknown activity codes: {sorted(unknown)}")
    if not np.isfinite(part.signals).all() or not np.isfinite(part.features.to_numpy()).all():
        raise ValueError(f"The {part.name} partition contains missing or infinite values")


def _parse(name: str, root: Path) -> HARPartition:
    folder = root / name
    channels = [
        _read_matrix(folder / "Inertial Signals" / f"{_FILE_STEMS[sensor]}_{axis}_{name}.txt")
        for sensor in _FILE_STEMS
        for axis in "xyz"
    ]
    return HARPartition(
        name=name,
        features=pd.DataFrame(
            _read_matrix(folder / f"X_{name}.txt"), columns=read_feature_names(root)
        ),
        signals=np.stack(channels, axis=1),
        labels=_read_matrix(folder / f"y_{name}.txt").astype(int).ravel(),
        participants=_read_matrix(folder / f"subject_{name}.txt").astype(int).ravel(),
    )


def load_partition(
    name: str, root: Path = DATASET_DIR, cache_dir: Path | None = PROCESSED_DIR
) -> HARPartition:
    """Load the official ``train`` or ``test`` partition."""
    if name not in PARTITIONS:
        raise ValueError(f"Partition must be one of {PARTITIONS}, not {name!r}")
    cache = Path(cache_dir) / f"{name}.npz" if cache_dir else None
    if cache and cache.exists():
        with np.load(cache, allow_pickle=False) as data:
            part = HARPartition(
                name=name,
                features=pd.DataFrame(data["features"], columns=data["feature_names"].tolist()),
                signals=data["signals"],
                labels=data["labels"],
                participants=data["participants"],
            )
    else:
        part = _parse(name, Path(root))
        if cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez(
                cache,
                features=part.features.to_numpy(),
                feature_names=np.array(part.features.columns, dtype=str),
                signals=part.signals,
                labels=part.labels,
                participants=part.participants,
            )
    validate_partition(part)
    return part


def check_participants_disjoint(train_ids: np.ndarray, test_ids: np.ndarray) -> None:
    """Raise ValueError if any participant is in both partitions."""
    shared = sorted(int(i) for i in set(np.unique(train_ids)) & set(np.unique(test_ids)))
    if shared:
        raise ValueError(f"Participants in both partitions: {shared}")
