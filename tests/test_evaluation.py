import numpy as np
import pytest

from wearable_har.evaluation import (
    classification_metrics,
    confusion_table,
    participant_bootstrap,
    per_class_metrics,
    per_participant_metrics,
)
from wearable_har.sedentary_analysis import binary_metrics, sedentary_labels

TRUE = np.array([1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6])
PRED = np.array([1, 1, 2, 2, 3, 3, 4, 5, 5, 5, 6, 6])  # one sitting window called standing


def test_metrics_match_hand_calculation():
    scores = classification_metrics(TRUE, PRED)
    # Sitting: precision 1, recall 1/2, F1 2/3. Standing: precision 2/3, recall 1, F1 4/5.
    assert scores["accuracy"] == pytest.approx(11 / 12)
    assert scores["macro_recall"] == pytest.approx(5.5 / 6)
    assert scores["balanced_accuracy"] == pytest.approx(scores["macro_recall"])
    assert scores["macro_precision"] == pytest.approx((5 + 2 / 3) / 6)
    assert scores["macro_f1"] == pytest.approx((4 + 2 / 3 + 4 / 5) / 6)


def test_per_class_and_confusion_tables():
    per_class = per_class_metrics(TRUE, PRED).set_index("activity")
    assert per_class.loc["Sitting", "recall"] == 0.5
    assert confusion_table(TRUE, PRED).loc["Sitting", "Standing"] == 1
    np.testing.assert_allclose(confusion_table(TRUE, PRED, normalize=True).sum(axis=1), 1)


def test_per_participant_errors():
    people = np.array([1] * 6 + [2] * 6)
    table = per_participant_metrics(TRUE, PRED, people).set_index("participant")
    assert table.loc[1, "accuracy"] == 1
    assert table.loc[2, "errors"] == 1


def test_bootstrap_matches_metrics_and_is_reproducible():
    people = np.tile([1, 2], 6)
    first = participant_bootstrap(TRUE, PRED, people, n_resamples=200).set_index("metric")
    second = participant_bootstrap(TRUE, PRED, people, n_resamples=200).set_index("metric")
    assert first.equals(second)
    direct = classification_metrics(TRUE, PRED)
    for metric in ("accuracy", "macro_f1"):
        assert first.loc[metric, "estimate"] == pytest.approx(direct[metric])
        assert first.loc[metric, "ci_low"] <= direct[metric] <= first.loc[metric, "ci_high"]


def test_paired_bootstrap_of_identical_predictions_is_zero():
    people = np.tile([1, 2], 6)
    table = participant_bootstrap(TRUE, PRED, people, PRED, n_resamples=100)
    assert (table[["estimate", "ci_low", "ci_high"]] == 0).all().all()


def test_bootstrap_needs_two_participants():
    with pytest.raises(ValueError, match="two participants"):
        participant_bootstrap(TRUE, PRED, np.ones(12))


def test_sedentary_mapping():
    assert sedentary_labels([1, 2, 3, 4, 5, 6]).tolist() == [0, 0, 0, 1, 0, 1]
    with pytest.raises(ValueError, match="Unknown"):
        sedentary_labels([7])


def test_binary_metrics():
    scores = binary_metrics(
        np.array([1, 1, 1, 1, 0, 0, 0, 0]),
        np.array([1, 1, 1, 0, 0, 0, 1, 1]),
        np.array([0.9, 0.8, 0.7, 0.4, 0.1, 0.2, 0.6, 0.75]),
    )
    assert scores["sensitivity_recall"] == 0.75
    assert scores["specificity"] == 0.5
    assert scores["precision"] == pytest.approx(0.6)
    assert scores["balanced_accuracy"] == pytest.approx(0.625)
    assert scores["roc_auc"] == pytest.approx(13 / 16)  # correctly ordered pairs
