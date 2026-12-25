"""Signal operations on windows of shape (..., samples) sampled at 50 Hz.

The dataset authors already removed noise (median filter, then a 3rd-order Butterworth
low-pass at 20 Hz), separated gravity (Butterworth low-pass at 0.3 Hz) and cut the
recordings into windows. None of that is repeated here.
"""

from __future__ import annotations

import numpy as np
from scipy import signal

from .config import CHANNELS, SAMPLING_RATE


def as_windows(values: np.ndarray, minimum_samples: int = 8) -> np.ndarray:
    """Return a float array, rejecting non-finite or very short windows."""
    array = np.asarray(values, dtype=float)
    if array.ndim == 0 or array.shape[-1] < minimum_samples:
        raise ValueError(f"Windows need at least {minimum_samples} samples")
    if not np.isfinite(array).all():
        raise ValueError("Signals contain missing or infinite values")
    return array


def vector_magnitude(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Euclidean norm sqrt(x² + y² + z²), used for both acceleration and angular velocity."""
    x, y, z = (np.asarray(v, dtype=float) for v in (x, y, z))
    if not x.shape == y.shape == z.shape:
        raise ValueError("The three axes must have the same shape")
    return np.sqrt(x**2 + y**2 + z**2)


def sensor_axes(signals: np.ndarray, sensor: str) -> np.ndarray:
    """Select the x, y, z channels of ``total_acc``, ``body_acc`` or ``gyro``."""
    try:
        start = CHANNELS.index(f"{sensor}_x")
    except ValueError:
        raise ValueError(f"Unknown sensor {sensor!r}") from None
    return signals[..., start : start + 3, :]


def sensor_magnitude(signals: np.ndarray, sensor: str) -> np.ndarray:
    axes = sensor_axes(signals, sensor)
    return vector_magnitude(axes[..., 0, :], axes[..., 1, :], axes[..., 2, :])


def gravity_component(signals: np.ndarray) -> np.ndarray:
    """Recover the authors' gravity estimate: total minus body acceleration, in g."""
    return sensor_axes(signals, "total_acc") - sensor_axes(signals, "body_acc")


def power_spectrum(
    windows: np.ndarray, sampling_rate: float = SAMPLING_RATE
) -> tuple[np.ndarray, np.ndarray]:
    """One-sided power spectral density, in signal units squared per Hz.

    The mean is removed so the spectrum describes movement and not posture. A Hann window
    limits leakage from cycles cut off at the window edges. With 128 samples at 50 Hz the
    bins are 0.39 Hz apart, and Hann widens the main lobe to about four bins.
    """
    return signal.periodogram(
        as_windows(windows), fs=sampling_rate, window="hann", detrend="constant", axis=-1
    )
