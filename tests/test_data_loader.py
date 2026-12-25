import dataclasses

import numpy as np
import pytest

from wearable_har.config import ACTIVITIES, WINDOW_LENGTH
from wearable_har.data_loader import (
    load_partition,
    unique_feature_names,
    validate_partition,
)


def test_loads_shapes_labels_and_participants(synthetic_dataset):
    part = load_partition("train", synthetic_dataset, cache_dir=None)
    assert part.features.shape == (12, 561)
    assert part.signals.shape == (12, 9, WINDOW_LENGTH)
    assert part.labels.tolist() == [1, 2, 3, 4, 5, 6] * 2
    assert set(part.participants) == {1, 3}


def test_channels_are_in_the_documented_order(synthetic_dataset):
    part = load_partition("train", synthetic_dataset, cache_dir=None)
    lying = part.signals[part.labels == 6]
    # The synthetic lying windows have gravity on total_acc_z, which is channel 2.
    assert lying[:, 2].mean() == pytest.approx(1.0, abs=0.02)
    assert abs(lying[:, 0].mean()) < 0.02


def test_cache_returns_the_same_data(synthetic_dataset, tmp_path):
    first = load_partition("test", synthetic_dataset, tmp_path / "cache")
    second = load_partition("test", synthetic_dataset, tmp_path / "cache")
    np.testing.assert_array_equal(first.signals, second.signals)
    assert first.features.equals(second.features)


def test_activity_label_mapping():
    assert ACTIVITIES[1] == "Walking"
    assert ACTIVITIES[4] == "Sitting"
    assert ACTIVITIES[6] == "Lying down"
    assert len(ACTIVITIES) == 6


def test_repeated_feature_names_get_axis_suffixes():
    assert unique_feature_names(["a", "b", "c", "b", "b"]) == ["a", "b-X", "c", "b-Y", "b-Z"]
    with pytest.raises(ValueError, match="occurrences"):
        unique_feature_names(["b", "b"])


def test_missing_dataset_and_bad_partition_name(tmp_path):
    with pytest.raises(FileNotFoundError, match="download_data"):
        load_partition("train", tmp_path, cache_dir=None)
    with pytest.raises(ValueError, match="Partition"):
        load_partition("validation", tmp_path, cache_dir=None)


def test_validation_rejects_missing_values_and_unknown_labels(synthetic_dataset):
    part = load_partition("train", synthetic_dataset, cache_dir=None)
    damaged = part.signals.copy()
    damaged[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="missing"):
        validate_partition(dataclasses.replace(part, signals=damaged))
    with pytest.raises(ValueError, match="Unknown activity"):
        validate_partition(dataclasses.replace(part, labels=part.labels + 1))
    with pytest.raises(ValueError, match="signal shape"):
        validate_partition(dataclasses.replace(part, signals=part.signals[:, :, :64]))
