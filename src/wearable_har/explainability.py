"""Permutation importance and SHAP values."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline

from .config import SEED


def feature_permutation_importance(
    pipeline: Pipeline, X: pd.DataFrame, y: np.ndarray, n_repeats: int = 10, n_jobs: int = 1
) -> pd.DataFrame:
    """Drop in macro F1 when one column is shuffled, with spread across repeats."""
    result = permutation_importance(
        pipeline, X, y, scoring="f1_macro", n_repeats=n_repeats, random_state=SEED, n_jobs=n_jobs
    )
    table = pd.DataFrame(
        {
            "feature": X.columns,
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
        }
    )
    return table.sort_values("importance_mean", ascending=False, ignore_index=True)


def feature_family(name: str) -> str:
    """Signal a feature was computed from, ignoring the axis and the statistic."""
    if name.startswith("angle("):
        return "angle"
    if "-" in name:  # supplied names such as tBodyAcc-mean()-X
        return name.split("-", 1)[0]
    match = re.match(r"(total_acc|body_acc|gyro)_(mag)?", name)
    if not match:
        raise ValueError(f"Unrecognised feature name {name!r}")
    return match.group(1) + ("_mag" if match.group(2) else "")


def family_permutation_importance(
    pipeline: Pipeline, X: pd.DataFrame, y: np.ndarray, n_repeats: int = 10
) -> pd.DataFrame:
    """Drop in macro F1 when all features from one signal are shuffled together.

    When correlated features carry the same information, shuffling only one of them hides
    its value because the others stand in for it. Moving the group together avoids that.
    """
    rng = np.random.default_rng(SEED)
    baseline = f1_score(y, pipeline.predict(X), average="macro")
    families = pd.Series([feature_family(c) for c in X.columns], index=X.columns)
    rows = []
    for family, members in families.groupby(families):
        drops = []
        for _ in range(n_repeats):
            shuffled = X.copy()
            shuffled[members.index] = X[members.index].to_numpy()[rng.permutation(len(X))]
            drops.append(baseline - f1_score(y, pipeline.predict(shuffled), average="macro"))
        rows.append(
            {
                "family": family,
                "n_features": len(members),
                "importance_mean": np.mean(drops),
                "importance_std": np.std(drops),
            }
        )
    return pd.DataFrame(rows).sort_values("importance_mean", ascending=False, ignore_index=True)


def shap_array(values, n_features: int, n_classes: int) -> np.ndarray:
    """Arrange multiclass SHAP output as (observations, features, classes).

    Older SHAP versions return a list with one array per class; newer ones return a single
    three-dimensional array.
    """
    array = np.stack(values, axis=-1) if isinstance(values, list) else np.asarray(values)
    if array.ndim != 3 or array.shape[1:] != (n_features, n_classes):
        raise ValueError(f"Unexpected SHAP output shape {array.shape}")
    return array


def tree_shap(pipeline: Pipeline, X: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame, np.ndarray]:
    """SHAP values for a tree pipeline.

    Returns the values (observations, features, classes), the inputs the tree model saw,
    and one base value per class.
    """
    import shap  # slow to import, so only when needed

    names, data = X.columns, X
    for _, step in pipeline.steps[:-1]:
        names, data = step.get_feature_names_out(names), np.asarray(step.transform(data))
    inputs = pd.DataFrame(np.asarray(data), columns=names, index=X.index)
    model = pipeline.steps[-1][1]
    explainer = shap.TreeExplainer(model)
    raw = explainer.shap_values(inputs.to_numpy(), check_additivity=False)
    values = shap_array(raw, inputs.shape[1], len(model.classes_))
    return values, inputs, np.ravel(explainer.expected_value)
