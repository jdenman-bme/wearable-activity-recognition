"""Permutation importance and SHAP values."""

from __future__ import annotations

import re
from collections.abc import Callable
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from .config import SEED


def model_inputs(pipeline: Pipeline, X: pd.DataFrame) -> pd.DataFrame:
    """Apply every step before the classifier and keep the column names."""
    names, data = X.columns, X
    for _, step in pipeline.steps[:-1]:
        names, data = step.get_feature_names_out(names), np.asarray(step.transform(data))
    return pd.DataFrame(np.asarray(data), columns=names, index=X.index)


def fast_predictor(model) -> Callable[[np.ndarray], np.ndarray]:
    """Return ``model.predict``, or an equivalent matrix product for a linear-kernel SVM.

    ``SVC`` compares every window with every support vector even when the kernel is linear.
    Using the weights directly gives the same predictions far sooner, which matters when
    thousands of shuffled copies must be scored.
    """
    if not (isinstance(model, SVC) and model.kernel == "linear" and len(model.classes_) > 2):
        return model.predict
    pairs = list(combinations(range(len(model.classes_)), 2))
    weights, offsets = np.asarray(model.coef_).T, model.intercept_

    def predict(data: np.ndarray) -> np.ndarray:
        margins = data @ weights + offsets  # one column per pair of classes
        votes = np.zeros((len(data), len(model.classes_)), dtype=int)
        for column, (first, second) in enumerate(pairs):
            wins = margins[:, column] > 0
            votes[:, first] += wins
            votes[:, second] += ~wins
        return model.classes_[votes.argmax(axis=1)]

    return predict


def _shuffle_importance(
    pipeline: Pipeline, X: pd.DataFrame, y: np.ndarray, groups: dict[str, list[int]], n_repeats: int
) -> pd.DataFrame:
    """Drop in macro F1 when the columns of each group are shuffled together.

    Imputation and scaling treat each column separately, so shuffling their output is the
    same as shuffling their input, and they only need to run once.
    """
    if "reduce" in pipeline.named_steps:
        raise ValueError("Importance is defined here for pipelines without feature reduction")
    data = model_inputs(pipeline, X).to_numpy()
    predict = fast_predictor(pipeline.steps[-1][1])
    rng = np.random.default_rng(SEED)
    baseline = f1_score(y, predict(data), average="macro")
    rows = []
    for name, columns in groups.items():
        drops = []
        for _ in range(n_repeats):
            shuffled = data.copy()
            shuffled[:, columns] = data[rng.permutation(len(data))][:, columns]
            drops.append(baseline - f1_score(y, predict(shuffled), average="macro"))
        rows.append((name, len(columns), np.mean(drops), np.std(drops)))
    table = pd.DataFrame(rows, columns=["name", "n_features", "importance_mean", "importance_std"])
    return table.sort_values("importance_mean", ascending=False, ignore_index=True)


def feature_permutation_importance(
    pipeline: Pipeline, X: pd.DataFrame, y: np.ndarray, n_repeats: int = 10
) -> pd.DataFrame:
    """Drop in macro F1 when one feature is shuffled, with spread across repeats."""
    names = model_inputs(pipeline, X.iloc[:1]).columns
    table = _shuffle_importance(pipeline, X, y, {n: [i] for i, n in enumerate(names)}, n_repeats)
    return table.rename(columns={"name": "feature"}).drop(columns="n_features")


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
    groups: dict[str, list[int]] = {}
    for i, name in enumerate(model_inputs(pipeline, X.iloc[:1]).columns):
        groups.setdefault(feature_family(name), []).append(i)
    table = _shuffle_importance(pipeline, X, y, groups, n_repeats)
    return table.rename(columns={"name": "family"})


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

    inputs = model_inputs(pipeline, X)
    model = pipeline.steps[-1][1]
    explainer = shap.TreeExplainer(model)
    raw = explainer.shap_values(inputs.to_numpy(), check_additivity=False)
    values = shap_array(raw, inputs.shape[1], len(model.classes_))
    return values, inputs, np.ravel(explainer.expected_value)
