"""Checks that no information crosses between participants or partitions."""

import ast
from pathlib import Path

import numpy as np
import pytest

from wearable_har.data_loader import check_participants_disjoint, dataset_available, load_partition
from wearable_har.models import build_pipeline
from wearable_har.training import leave_one_participant_out, make_cv, tune

ROOT = Path(__file__).resolve().parents[1]
# Participants per partition in the published dataset.
OFFICIAL_TEST_IDS = {2, 4, 9, 10, 12, 13, 18, 20, 24}


def test_overlapping_partitions_are_rejected():
    check_participants_disjoint(np.array([1, 1, 3]), np.array([2, 4]))
    with pytest.raises(ValueError, match=r"\[3\]"):
        check_participants_disjoint(np.array([1, 3]), np.array([3, 4]))


def test_folds_never_split_a_participant(synthetic_data):
    X, y, groups = synthetic_data
    held_out = []
    for train, test in make_cv(3).split(X, y, groups):
        assert not set(groups[train]) & set(groups[test])
        held_out.extend(set(groups[test]))
    assert sorted(held_out) == [1, 2, 3, 4, 5, 6]


def test_random_labels_score_at_chance_with_feature_selection(synthetic_data):
    """Selecting features outside the folds would push this well above chance."""
    X, _, groups = synthetic_data
    rng = np.random.default_rng(0)
    noise = X.copy()
    noise[:] = rng.normal(size=X.shape)
    labels = np.tile(np.arange(1, 7), len(X) // 6)
    grid = {"model__C": [1.0]}
    result = tune(noise, labels, groups, "logistic", "anova", 10, grid, n_splits=6)
    assert result.summary()["accuracy_mean"] < 0.27  # chance is 0.167


def test_leave_one_out_predicts_every_window_without_its_participant(synthetic_data):
    X, y, groups = synthetic_data
    pipeline = build_pipeline("logistic")
    predicted = leave_one_participant_out(pipeline, X, y, groups)
    manual = pipeline.fit(X[groups != 3], y[groups != 3]).predict(X[groups == 3])
    np.testing.assert_array_equal(predicted[groups == 3], manual)


def test_training_script_never_loads_the_test_partition():
    tree = ast.parse((ROOT / "scripts" / "train_models.py").read_text(encoding="utf-8"))
    loaded = [
        node.args[0].value
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "load_partition"
    ]
    assert loaded == ["train"]


@pytest.mark.skipif(not dataset_available(), reason="real dataset not downloaded")
def test_official_partitions_on_the_real_data():
    train, test = load_partition("train"), load_partition("test")
    check_participants_disjoint(train.participants, test.participants)
    assert set(test.participants) == OFFICIAL_TEST_IDS
    assert (len(train), len(test)) == (7352, 2947)
    assert len(set(train.participants) | set(test.participants)) == 30
