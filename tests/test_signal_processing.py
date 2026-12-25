import numpy as np
import pytest

from wearable_har.config import SAMPLING_RATE, WINDOW_LENGTH
from wearable_har.signal_processing import (
    gravity_component,
    power_spectrum,
    sensor_axes,
    sensor_magnitude,
    vector_magnitude,
)

TIME = np.arange(WINDOW_LENGTH) / SAMPLING_RATE


@pytest.fixture
def signals():
    """SYNTHETIC constant windows: total (3, 4, 12), body (1, 2, 2), gyro (2, 3, 6)."""
    levels = np.array([3, 4, 12, 1, 2, 2, 2, 3, 6], dtype=float)
    return np.tile(levels[None, :, None], (2, 1, WINDOW_LENGTH))


def test_magnitude_of_known_vectors():
    assert vector_magnitude(3, 4, 0) == 5
    np.testing.assert_allclose(vector_magnitude([1, 0], [2, 0], [2, 0]), [3, 0])


def test_acceleration_and_angular_velocity_magnitude(signals):
    np.testing.assert_allclose(sensor_magnitude(signals, "total_acc"), 13)
    np.testing.assert_allclose(sensor_magnitude(signals, "body_acc"), 3)
    np.testing.assert_allclose(sensor_magnitude(signals, "gyro"), 7)


def test_gravity_is_total_minus_body(signals):
    np.testing.assert_allclose(gravity_component(signals)[0, :, 0], [2, 2, 10])


def test_spectrum_resolution_peak_and_energy():
    amplitude, cycles = 0.5, 10
    frequency = cycles * SAMPLING_RATE / WINDOW_LENGTH  # falls exactly on a bin
    frequencies, density = power_spectrum(1 + amplitude * np.sin(2 * np.pi * frequency * TIME))
    assert frequencies[1] == pytest.approx(0.390625)
    assert frequencies[-1] == SAMPLING_RATE / 2
    assert frequencies[density.argmax()] == pytest.approx(frequency)
    # Parseval: the area under the density equals the variance, amplitude² / 2.
    assert density.sum() * frequencies[1] == pytest.approx(amplitude**2 / 2, rel=1e-6)


def test_invalid_inputs():
    with pytest.raises(ValueError, match="same shape"):
        vector_magnitude(np.ones(3), np.ones(3), np.ones(4))
    with pytest.raises(ValueError, match="Unknown sensor"):
        sensor_axes(np.ones((1, 9, 128)), "magnetometer")
    with pytest.raises(ValueError, match="missing"):
        power_spectrum(np.full(128, np.nan))
    with pytest.raises(ValueError, match="at least"):
        power_spectrum(np.ones(4))
