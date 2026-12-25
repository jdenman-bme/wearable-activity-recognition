"""Preprocessing steps that learn from data, for use inside a scikit-learn Pipeline.

Keeping them in the pipeline means each cross-validation fold refits them on its own
training participants only.
"""

from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_selection import SelectFromModel, SelectKBest, VarianceThreshold, f_classif
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from .config import SEED

REDUCERS = ("anova", "tree", "pca")


def preprocessing_steps(scale: bool) -> list[tuple[str, object]]:
    """Median imputation, removal of constant columns and, optionally, standardisation.

    The dataset has no missing values. The imputer is there so that a missing value in new
    input is handled with training-set medians.
    """
    steps: list[tuple[str, object]] = [
        ("impute", SimpleImputer(strategy="median")),
        ("variance", VarianceThreshold()),
    ]
    if scale:
        steps.append(("scale", StandardScaler()))
    return steps


def make_reducer(method: str, k: int):
    """Keep ``k`` dimensions.

    ``anova`` ranks features one at a time by F statistic, ``tree`` ranks them by impurity
    importance in an extra-trees forest, and ``pca`` builds ``k`` new combined variables.
    """
    if k < 1:
        raise ValueError("k must be at least 1")
    if method == "anova":
        return SelectKBest(f_classif, k=k)
    if method == "tree":
        forest = ExtraTreesClassifier(n_estimators=200, min_samples_leaf=2, random_state=SEED)
        return SelectFromModel(forest, max_features=k, threshold=-np.inf)
    if method == "pca":
        return PCA(n_components=k, random_state=SEED)
    raise ValueError(f"Method must be one of {REDUCERS}, not {method!r}")
