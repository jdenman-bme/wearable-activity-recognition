"""Classification metrics, per-class and per-participant tables, participant bootstrap."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

from .config import ACTIVITIES, ACTIVITY_CODES, SEED


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    macro = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    weighted = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_precision": float(macro[0]),
        "macro_recall": float(macro[1]),
        "macro_f1": float(macro[2]),
        "weighted_f1": float(weighted[2]),
    }


def per_class_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> pd.DataFrame:
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=ACTIVITY_CODES, average=None, zero_division=0
    )
    return pd.DataFrame(
        {
            "activity": [ACTIVITIES[c] for c in ACTIVITY_CODES],
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "windows": support,
        }
    )


def confusion_table(y_true: np.ndarray, y_pred: np.ndarray, normalize: bool = False):
    """Rows are true activities and columns are predictions. Normalised rows sum to 1."""
    names = [ACTIVITIES[c] for c in ACTIVITY_CODES]
    matrix = confusion_matrix(
        y_true, y_pred, labels=ACTIVITY_CODES, normalize="true" if normalize else None
    )
    return pd.DataFrame(matrix, index=pd.Index(names, name="true activity"), columns=names)


def per_participant_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, participants: np.ndarray
) -> pd.DataFrame:
    rows = []
    for person in np.unique(participants):
        mask = participants == person
        scores = classification_metrics(y_true[mask], y_pred[mask])
        rows.append(
            {
                "participant": int(person),
                "windows": int(mask.sum()),
                "errors": int((y_true[mask] != y_pred[mask]).sum()),
                "accuracy": scores["accuracy"],
                "macro_f1": scores["macro_f1"],
            }
        )
    return pd.DataFrame(rows)


def _scores_from_confusion(matrices: np.ndarray) -> dict[str, np.ndarray]:
    """Accuracy and macro F1 for an array of confusion matrices (..., classes, classes)."""
    correct = np.diagonal(matrices, axis1=-2, axis2=-1)
    f1 = 2 * correct / np.maximum(matrices.sum(-1) + matrices.sum(-2), 1)
    return {"accuracy": correct.sum(-1) / matrices.sum((-2, -1)), "macro_f1": f1.mean(-1)}


def participant_bootstrap(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    participants: np.ndarray,
    y_pred_reference: np.ndarray | None = None,
    n_resamples: int = 5000,
    seed: int = SEED,
) -> pd.DataFrame:
    """95% percentile intervals from resampling whole participants with replacement.

    Neighbouring windows share half their samples, so resampling windows would make the
    intervals too narrow. With ``y_pred_reference`` the intervals describe the paired
    difference ``y_pred`` minus ``y_pred_reference``.
    """
    classes, people = np.unique(y_true), np.unique(participants)
    if len(people) < 2:
        raise ValueError("The bootstrap needs at least two participants")

    def stacked(prediction: np.ndarray) -> np.ndarray:
        return np.stack(
            [
                confusion_matrix(
                    y_true[participants == p], prediction[participants == p], labels=classes
                )
                for p in people
            ]
        )

    draws = np.random.default_rng(seed).integers(len(people), size=(n_resamples, len(people)))

    def scores(matrices: np.ndarray) -> tuple[dict, dict]:
        return (
            _scores_from_confusion(matrices.sum(axis=0)),
            _scores_from_confusion(matrices[draws].sum(axis=1)),
        )

    observed, resampled = scores(stacked(y_pred))
    if y_pred_reference is not None:
        base_observed, base_resampled = scores(stacked(y_pred_reference))
        observed = {m: observed[m] - base_observed[m] for m in observed}
        resampled = {m: resampled[m] - base_resampled[m] for m in resampled}
    rows = []
    for metric, values in resampled.items():
        low, high = np.percentile(values, [2.5, 97.5])
        rows.append(
            {"metric": metric, "estimate": observed[metric], "ci_low": low, "ci_high": high}
        )
    return pd.DataFrame(rows)
