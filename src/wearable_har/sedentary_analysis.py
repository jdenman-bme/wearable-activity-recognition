"""Binary sedentary-posture proxy: sitting or lying (1) against everything else (0).

Sedentary behaviour is formally a waking behaviour with low energy expenditure in a
sitting, reclining or lying posture. This dataset records posture but not energy
expenditure, so the label is a proxy.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

from .config import ACTIVITIES, SEDENTARY_CODES


def sedentary_labels(activity_codes: np.ndarray) -> np.ndarray:
    codes = np.asarray(activity_codes)
    if not np.isin(codes, list(ACTIVITIES)).all():
        raise ValueError("Unknown activity code")
    return np.isin(codes, SEDENTARY_CODES).astype(int)


def sedentary_scores(pipeline: Pipeline, X) -> np.ndarray:
    """Continuous score that rises with the evidence for a sedentary posture."""
    if hasattr(pipeline, "decision_function"):
        return pipeline.decision_function(X)
    return pipeline.predict_proba(X)[:, 1]


def binary_metrics(y_true: np.ndarray, y_pred: np.ndarray, scores: np.ndarray) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "sensitivity_recall": float(tp / (tp + fn)) if tp + fn else 0.0,
        "specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "average_precision": float(average_precision_score(y_true, scores)),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
    }
