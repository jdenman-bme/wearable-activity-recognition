import numpy as np
import pytest
from scipy import stats

from wearable_har.config import SAMPLING_RATE, WINDOW_LENGTH
from wearable_har.feature_extraction import (
    axis_correlation,
    extract_features,
    frequency_features,
    root_mean_square,
    signal_magnitude_area,
    time_features,
)

TIME = np.arange(WINDOW_LENGTH) / SAMPLING_RATE


def test_root_mean_square():
    assert root_mean_square(np.array([3.0, -3.0, 3.0, -3.0])) == 3
    sine = 2 * np.sin(2 * np.pi * 4 * SAMPLING_RATE / WINDOW_LENGTH * TIME)
    assert root_mean_square(sine) == pytest.approx(np.sqrt(2))


def test_time_features_match_numpy_and_scipy():
    x = np.random.default_rng(0).gamma(2.0, size=WINDOW_LENGTH)
    values = time_features(x)
    expected = {
        "mean": x.mean(),
        "std": x.std(),
        "var": x.var(),
        "min": x.min(),
        "max": x.max(),
        "range": np.ptp(x),
        "median": np.median(x),
        "iqr": stats.iqr(x),
        "mad": np.abs(x - x.mean()).mean(),
        "skew": stats.skew(x),
        "kurtosis": stats.kurtosis(x),
    }
    for name, value in expected.items():
        assert values[name] == pytest.approx(value), name


def test_zero_crossing_rate_ignores_the_offset():
    alternating = np.tile([1.0, -1.0], 64) + 100
    assert time_features(alternating)["zcr"] == 1
    assert time_features(np.linspace(0, 1, 128))["zcr"] == pytest.approx(1 / 127)


def test_frequency_features_of_a_sine():
    frequency = 6 * SAMPLING_RATE / WINDOW_LENGTH  # 2.34 Hz, inside the low band
    values = frequency_features(1 + 0.4 * np.sin(2 * np.pi * frequency * TIME))
    assert values["dom_freq"] == pytest.approx(frequency)
    assert values["spec_centroid"] == pytest.approx(frequency, abs=0.01)
    assert values["spec_energy"] == pytest.approx(0.08, rel=1e-6)
    assert values["power_low"] == pytest.approx(0.08, rel=0.01)
    assert values["power_high"] < 1e-9


def test_entropy_separates_noise_from_a_tone():
    tone = frequency_features(np.sin(2 * np.pi * 5 * TIME))["spec_entropy"]
    noise = frequency_features(np.random.default_rng(0).normal(size=128))["spec_entropy"]
    assert 0 < tone < 0.4 < 0.8 < noise <= 1


@pytest.mark.parametrize("level", [0.0, 1.0, -9.81])
def test_constant_signal_gives_finite_zeros(level):
    window = np.full(WINDOW_LENGTH, level)
    values = time_features(window) | frequency_features(window)
    assert all(np.isfinite(v) for v in values.values())
    zero = set(values) - {"mean", "min", "max", "median", "rms"}
    assert all(values[name] == pytest.approx(0, abs=1e-12) for name in zero)
    assert axis_correlation(window, TIME) == 0


def test_axis_correlation_and_signal_magnitude_area():
    assert axis_correlation(TIME, 3 * TIME + 1) == pytest.approx(1)
    assert axis_correlation(TIME, -TIME) == pytest.approx(-1)
    axes = np.stack([np.full(128, 1.0), np.full(128, -2.0), np.full(128, 3.0)])
    assert signal_magnitude_area(axes) == pytest.approx(6)


def test_table_shape_names_and_values():
    signals = np.random.default_rng(0).normal(size=(5, 9, WINDOW_LENGTH))
    table = extract_features(signals)
    assert table.shape == (5, 252)
    assert table.columns.is_unique
    assert np.isfinite(table.to_numpy()).all()
    np.testing.assert_allclose(table["gyro_y_mean"], signals[:, 7].mean(axis=-1))
    # A window's features do not depend on the other windows processed with it.
    np.testing.assert_allclose(extract_features(signals[2:3]).iloc[0], table.iloc[2])


def test_invalid_signals_are_rejected():
    with pytest.raises(ValueError, match="Expected shape"):
        extract_features(np.ones((2, 6, WINDOW_LENGTH)))
    with pytest.raises(ValueError, match="missing"):
        extract_features(np.full((1, 9, WINDOW_LENGTH), np.nan))
