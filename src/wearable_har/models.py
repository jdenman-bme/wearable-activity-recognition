"""The six classifiers and the small hyperparameter grids searched for each."""

from __future__ import annotations

from dataclasses import dataclass, field

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from .config import SEED
from .preprocessing import make_reducer, preprocessing_steps


@dataclass(frozen=True)
class ModelSpec:
    label: str
    estimator: object
    scale: bool  # distance- and margin-based models need features on a common scale
    grid: dict = field(default_factory=dict)


MODELS = {
    "dummy": ModelSpec("Dummy (most frequent)", DummyClassifier(strategy="most_frequent"), False),
    "logistic": ModelSpec(
        "Logistic regression",
        LogisticRegression(max_iter=3000, random_state=SEED),
        True,
        {"model__C": [0.001, 0.01, 0.1, 1.0]},
    ),
    "knn": ModelSpec(
        "K-nearest neighbors",
        KNeighborsClassifier(),
        True,
        {"model__n_neighbors": [5, 15, 31], "model__weights": ["uniform", "distance"]},
    ),
    "random_forest": ModelSpec(
        "Random forest",
        RandomForestClassifier(n_estimators=300, random_state=SEED),
        False,
        {"model__max_features": ["sqrt", 0.1], "model__min_samples_leaf": [1, 5]},
    ),
    "svm": ModelSpec(
        "Support vector machine",
        SVC(random_state=SEED),
        True,
        {"model__kernel": ["linear", "rbf"], "model__C": [0.01, 0.1, 1.0, 10.0]},
    ),
    "gradient_boosting": ModelSpec(
        "Gradient boosting",
        HistGradientBoostingClassifier(
            max_iter=150, max_features=0.3, early_stopping=False, random_state=SEED
        ),
        False,
        {"model__learning_rate": [0.05, 0.1], "model__max_leaf_nodes": [7, 31]},
    ),
}
TREE_MODELS = ("random_forest", "gradient_boosting")


def build_pipeline(name: str, reducer: str | None = None, k: int | None = None) -> Pipeline:
    """Preprocessing, optional feature reduction and classifier as one estimator."""
    if name not in MODELS:
        raise ValueError(f"Model must be one of {tuple(MODELS)}, not {name!r}")
    if (reducer is None) != (k is None):
        raise ValueError("Give both reducer and k, or neither")
    spec = MODELS[name]
    steps = preprocessing_steps(spec.scale)
    if reducer is not None:
        steps.append(("reduce", make_reducer(reducer, k)))
    steps.append(("model", spec.estimator))
    return Pipeline(steps)
