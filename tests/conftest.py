"""SYNTHETIC fixtures. No test in this folder needs the real dataset."""

from __future__ import annotations

import numpy as np
import pytest

from wearable_har.config import SAMPLING_RATE, WINDOW_LENGTH
from wearable_har.data_loader import _FILE_STEMS
from wearable_har.feature_extraction import extract_features

TIME = np.arange(WINDOW_LENGTH) / SAMPLING_RATE


def synthetic_signals(labels: np.ndarray, seed: int = 0) -> np.ndarray:
    """SYNTHETIC windows: activities 1-3 oscillate at different rates, 4-6 differ in tilt."""
    rng = np.random.default_rng(seed)
    gravity = {
        1: (1, 0, 0),
        2: (1, 0, 0),
        3: (1, 0, 0),
        4: (0.8, 0.6, 0),
        5: (1, 0, 0),
        6: (0, 0, 1),
    }
    signals = rng.normal(0, 0.02, (len(labels), 9, WINDOW_LENGTH))
    for i, label in enumerate(labels):
        if label <= 3:
            phase = rng.uniform(0, 2 * np.pi)
            wave = 0.3 * np.sin(2 * np.pi * (1.0 + label) * TIME + phase)
            signals[i, 3:9] += wave
        signals[i, 0:3] = signals[i, 3:6] + np.array(gravity[int(label)])[:, None]
    return signals


@pytest.fixture(scope="session")
def synthetic_data():
    """SYNTHETIC set: 6 participants with 4 windows of each of the 6 activities."""
    participants = np.repeat(np.arange(1, 7), 24)
    labels = np.tile(np.repeat(np.arange(1, 7), 4), 6)
    return extract_features(synthetic_signals(labels)), labels, participants


@pytest.fixture
def synthetic_dataset(tmp_path):
    """SYNTHETIC dataset folder in the same layout as the UCI download."""
    root = tmp_path / "UCI HAR Dataset"
    rng = np.random.default_rng(1)
    names = [f"tBodyAcc-fake{i}()" for i in range(558)] + ["fBodyAcc-bandsEnergy()-1,8"] * 3
    for split, people in (("train", (1, 3)), ("test", (2,))):
        folder = root / split / "Inertial Signals"
        folder.mkdir(parents=True)
        labels = np.tile(np.arange(1, 7), len(people))
        subjects = np.repeat(people, 6)
        signals = synthetic_signals(labels)
        np.savetxt(root / split / f"X_{split}.txt", rng.uniform(-1, 1, (len(labels), 561)))
        np.savetxt(root / split / f"y_{split}.txt", labels, fmt="%d")
        np.savetxt(root / split / f"subject_{split}.txt", subjects, fmt="%d")
        for s, stem in enumerate(_FILE_STEMS.values()):
            for a, axis in enumerate("xyz"):
                np.savetxt(folder / f"{stem}_{axis}_{split}.txt", signals[:, 3 * s + a])
    lines = [f"{i} {name}" for i, name in enumerate(names, 1)]
    (root / "features.txt").write_text("\n".join(lines) + "\n")
    return root
