"""Time- and frequency-domain features computed directly from the signal windows.

Every feature uses one window at a time, so no information passes between windows,
participants or partitions. Definitions are in docs/signal_processing.md.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import CHANNELS, SAMPLING_RATE, WINDOW_LENGTH
from .signal_processing import as_windows, power_spectrum, sensor_axes, sensor_magnitude

SENSORS = ("total_acc", "body_acc", "gyro")
# Hz. Slow sway and stride rate; step harmonics; impacts, up to the authors' 20 Hz filter.
BANDS = {"low": (0.3, 3.0), "mid": (3.0, 8.0), "high": (8.0, 20.0)}
_TINY = 1e-12  # variance or power below this is treated as a constant signal


def _safe_divide(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    """Divide, returning 0 where the denominator is effectively zero."""
    numerator, denominator = np.broadcast_arrays(numerator, denominator)
    valid = np.abs(denominator) > _TINY
    return np.divide(numerator, denominator, out=np.zeros(numerator.shape), where=valid)


def root_mean_square(windows: np.ndarray) -> np.ndarray:
    return np.sqrt(np.mean(np.square(windows), axis=-1))


def zero_crossing_rate(windows: np.ndarray) -> np.ndarray:
    """Fraction of steps on which the mean-removed signal changes sign."""
    centred = windows - windows.mean(axis=-1, keepdims=True)
    centred = np.where(np.abs(centred) < _TINY, 0.0, centred)
    return np.mean(centred[..., 1:] * centred[..., :-1] < 0, axis=-1)


def time_features(windows: np.ndarray) -> dict[str, np.ndarray]:
    """Statistics over the last axis. Skewness and excess kurtosis are 0 if constant."""
    x = as_windows(windows)
    mean = x.mean(axis=-1)
    centred = x - mean[..., None]
    variance = np.mean(centred**2, axis=-1)
    q25, median, q75 = np.percentile(x, [25, 50, 75], axis=-1)
    fourth_ratio = _safe_divide(np.mean(centred**4, axis=-1), variance**2)
    return {
        "mean": mean,
        "std": np.sqrt(variance),
        "var": variance,
        "min": x.min(axis=-1),
        "max": x.max(axis=-1),
        "range": np.ptp(x, axis=-1),
        "median": median,
        "iqr": q75 - q25,
        "rms": root_mean_square(x),
        "mad": np.mean(np.abs(centred), axis=-1),
        "zcr": zero_crossing_rate(x),
        "skew": _safe_divide(np.mean(centred**3, axis=-1), variance**1.5),
        "kurtosis": np.where(fourth_ratio > 0, fourth_ratio - 3.0, 0.0),
    }


def frequency_features(
    windows: np.ndarray, sampling_rate: float = SAMPLING_RATE
) -> dict[str, np.ndarray]:
    """Spectral features of the mean-removed signal. All are 0 for a constant signal."""
    frequencies, density = power_spectrum(windows, sampling_rate)
    frequencies, density = frequencies[1:], density[..., 1:]  # drop the zero-frequency bin
    spacing = frequencies[1] - frequencies[0]
    energy = density.sum(axis=-1) * spacing  # approximately the signal variance
    moving = energy > _TINY
    share = _safe_divide(density, density.sum(axis=-1, keepdims=True)) * moving[..., None]
    log_share = np.log2(share, out=np.zeros_like(share), where=share > 0)
    result = {
        "dom_freq": np.where(moving, frequencies[density.argmax(axis=-1)], 0.0),
        "spec_energy": energy,
        "spec_entropy": -(share * log_share).sum(axis=-1) / np.log2(len(frequencies)),
        "spec_centroid": (share * frequencies).sum(axis=-1),
    }
    for name, (low, high) in BANDS.items():
        inside = (frequencies >= low) & (frequencies < high)
        result[f"power_{name}"] = density[..., inside].sum(axis=-1) * spacing
    return result


def axis_correlation(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pearson correlation of paired windows, or 0 if either is constant."""
    a = a - a.mean(axis=-1, keepdims=True)
    b = b - b.mean(axis=-1, keepdims=True)
    variance_a, variance_b = np.mean(a**2, axis=-1), np.mean(b**2, axis=-1)
    constant = (variance_a <= _TINY) | (variance_b <= _TINY)
    scale = np.where(constant, 1.0, np.sqrt(variance_a * variance_b))
    return np.where(constant, 0.0, np.mean(a * b, axis=-1) / scale)


def signal_magnitude_area(axes: np.ndarray) -> np.ndarray:
    """Mean over the window of |x| + |y| + |z|, for axes of shape (..., 3, samples)."""
    return np.abs(axes).sum(axis=-2).mean(axis=-1)


def extract_features(signals: np.ndarray, sampling_rate: float = SAMPLING_RATE) -> pd.DataFrame:
    """Compute 252 features for signals of shape (windows, 9, 128).

    Column names are ``<sensor>_<axis or mag>_<statistic>``.
    """
    signals = as_windows(signals)
    if signals.ndim != 3 or signals.shape[1:] != (len(CHANNELS), WINDOW_LENGTH):
        raise ValueError(
            f"Expected shape (windows, {len(CHANNELS)}, {WINDOW_LENGTH}), got {signals.shape}"
        )
    columns: dict[str, np.ndarray] = {}
    for sensor in SENSORS:
        axes = sensor_axes(signals, sensor)
        channels = {axis: axes[:, i] for i, axis in enumerate("xyz")}
        channels["mag"] = sensor_magnitude(signals, sensor)
        for axis, windows in channels.items():
            values = time_features(windows) | frequency_features(windows, sampling_rate)
            columns |= {f"{sensor}_{axis}_{name}": value for name, value in values.items()}
        columns[f"{sensor}_sma"] = signal_magnitude_area(axes)
        for first, second in ("xy", "xz", "yz"):
            columns[f"{sensor}_corr_{first}{second}"] = axis_correlation(
                channels[first], channels[second]
            )
    return pd.DataFrame(columns)
