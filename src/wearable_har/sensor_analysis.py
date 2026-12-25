"""Split feature columns by the sensor they were computed from."""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd

MODALITIES = ("accelerometer", "gyroscope", "combined")


def feature_modality(name: str) -> str:
    """Return ``accelerometer``, ``gyroscope`` or ``both`` for one feature name.

    Works for the supplied names (``tBodyGyro-mean()-X``) and for this project's names
    (``gyro_x_mean``). Two supplied features are angles between a gyroscope vector and
    gravity; they need both sensors. ``angle(X,gravityMean)`` and its Y and Z versions
    use only gravity, which comes from the accelerometer.
    """
    lowered = name.lower()
    gyroscope = "gyro" in lowered
    accelerometer = "acc" in lowered or "gravity" in lowered
    if gyroscope and accelerometer:
        return "both"
    if gyroscope:
        return "gyroscope"
    if accelerometer:
        return "accelerometer"
    raise ValueError(f"Cannot tell which sensor {name!r} came from")


def modality_columns(columns: Iterable[str], modality: str) -> list[str]:
    """Columns available when only the given sensor is present."""
    if modality not in MODALITIES:
        raise ValueError(f"Modality must be one of {MODALITIES}, not {modality!r}")
    names = list(columns)
    if modality == "combined":
        return names
    return [name for name in names if feature_modality(name) == modality]


def modality_counts(columns: Iterable[str]) -> pd.Series:
    return pd.Series([feature_modality(name) for name in columns]).value_counts()
