"""Grouped cross-validation and model selection. Nothing here uses the test partition."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import (
    GridSearchCV,
    LeaveOneGroupOut,
    StratifiedGroupKFold,
    cross_val_predict,
)
from sklearn.pipeline import Pipeline

from .config import SEED
from .models import MODELS, build_pipeline

SCORING = {
    "accuracy": "accuracy",
    "balanced_accuracy": "balanced_accuracy",
    "macro_precision": "precision_macro",
    "macro_recall": "recall_macro",
    "macro_f1": "f1_macro",
    "weighted_f1": "f1_weighted",
}
SELECTION_METRIC = "macro_f1"


@dataclass(frozen=True)
class TunedModel:
    pipeline: Pipeline  # refitted on all training participants with the best settings
    params: dict
    fold_scores: pd.DataFrame  # one row per fold, one column per metric

    def summary(self) -> dict:
        """Mean and sample standard deviation of each metric across folds."""
        means, deviations = self.fold_scores.mean(), self.fold_scores.std(ddof=1)
        return {
            f"{metric}_{stat}": float(values[metric])
            for metric in SCORING
            for stat, values in (("mean", means), ("std", deviations))
        }


def make_cv(n_splits: int = 5) -> StratifiedGroupKFold:
    """Folds that keep each participant whole and activity proportions similar."""
    return StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)


def tune(
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    model: str,
    reducer: str | None = None,
    k: int | None = None,
    grid: dict | None = None,
    n_splits: int = 5,
    n_jobs: int = 1,
) -> TunedModel:
    """Search the model's grid with participant-grouped folds, maximising macro F1.

    The scores belong to the best setting found, so they are slightly optimistic.
    """
    search = GridSearchCV(
        build_pipeline(model, reducer, k),
        MODELS[model].grid if grid is None else grid,
        scoring=SCORING,
        refit=SELECTION_METRIC,
        cv=make_cv(n_splits),
        n_jobs=n_jobs,
        error_score="raise",
    ).fit(X, y, groups=groups)
    folds = pd.DataFrame(
        {
            metric: [
                search.cv_results_[f"split{i}_test_{metric}"][search.best_index_]
                for i in range(n_splits)
            ]
            for metric in SCORING
        }
    )
    params = {key.removeprefix("model__"): value for key, value in search.best_params_.items()}
    return TunedModel(search.best_estimator_, params, folds)


def select_best(cv_table: pd.DataFrame, metric: str = SELECTION_METRIC) -> pd.Series:
    """Row with the highest cross-validated mean of the selection metric."""
    if cv_table.empty:
        raise ValueError("There are no cross-validation results to choose from")
    return cv_table.loc[cv_table[f"{metric}_mean"].idxmax()]


def leave_one_participant_out(
    pipeline: Pipeline, X: pd.DataFrame, y: np.ndarray, groups: np.ndarray, n_jobs: int = 1
) -> np.ndarray:
    """Predict each participant with a model fitted on all the other participants."""
    return cross_val_predict(
        clone(pipeline), X, y, groups=groups, cv=LeaveOneGroupOut(), n_jobs=n_jobs
    )


def smallest_within_one_se(table: pd.DataFrame, metric: str = SELECTION_METRIC) -> int:
    """Smallest feature count whose mean is within one standard error of the best mean.

    ``table`` needs the columns ``k``, ``<metric>_mean``, ``<metric>_std`` and ``n_folds``.
    """
    best = table.loc[table[f"{metric}_mean"].idxmax()]
    floor = best[f"{metric}_mean"] - best[f"{metric}_std"] / np.sqrt(best["n_folds"])
    return int(table.loc[table[f"{metric}_mean"] >= floor, "k"].min())
