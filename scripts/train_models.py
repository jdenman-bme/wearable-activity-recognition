"""Tune and select every model using the training participants only.

Each stage is independent and can run in its own process:

    python scripts/train_models.py --stage models --jobs 4

The test partition is never loaded here. Fitted pipelines go to models/ and
cross-validation scores go to results/.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import warnings

# One thread per model fit. Must be set before NumPy loads, or parallel fits compete for cores.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import joblib
import pandas as pd

from wearable_har.config import MODELS_DIR, RESULTS_DIR
from wearable_har.data_loader import HARPartition, load_partition
from wearable_har.evaluation import per_participant_metrics
from wearable_har.feature_extraction import extract_features
from wearable_har.models import MODELS
from wearable_har.preprocessing import REDUCERS
from wearable_har.sedentary_analysis import sedentary_labels
from wearable_har.sensor_analysis import MODALITIES, modality_columns
from wearable_har.training import (
    SELECTION_METRIC,
    TunedModel,
    leave_one_participant_out,
    select_best,
    smallest_within_one_se,
    tune,
)

N_FOLDS = 5
COMPARED_MODELS = ("logistic", "random_forest", "svm")  # used for the secondary studies
FEATURE_COUNTS = (10, 25, 50, 100)
REDUCED_GRID = {"model__C": [0.01, 0.1, 1.0, 10.0]}


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def save_model(fitted: TunedModel, name: str) -> None:
    joblib.dump(fitted.pipeline, MODELS_DIR / f"{name}.joblib", compress=3)


def row(fitted: TunedModel, **labels) -> dict:
    return labels | {"params": json.dumps(fitted.params), "n_folds": N_FOLDS} | fitted.summary()


def run_models(data: HARPartition, configs: dict[str, pd.DataFrame], jobs: int) -> None:
    """Six classifiers on two feature sets, then selection of the final model."""
    rows, folds, fitted = [], [], {}
    for config, X in configs.items():
        for model in MODELS:
            result = tune(X, data.labels, data.participants, model, n_jobs=jobs)
            fitted[config, model] = result
            save_model(result, f"{config}_{model}")
            rows.append(row(result, config=config, model=model, n_features=X.shape[1]))
            folds.append(
                result.fold_scores.assign(config=config, model=model, fold=range(1, N_FOLDS + 1))
            )
            log(f"{config}/{model}: macro F1 {rows[-1]['macro_f1_mean']:.4f} {result.params}")
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS_DIR / "cv_models.csv", index=False)
    pd.concat(folds).to_csv(RESULTS_DIR / "cv_fold_scores.csv", index=False)

    best = select_best(table)
    config, model = best["config"], best["model"]
    selection = {
        "config": config,
        "model": model,
        "label": MODELS[model].label,
        "params": json.loads(best["params"]),
        "selection_metric": SELECTION_METRIC,
        "cv_macro_f1_mean": best["macro_f1_mean"],
        "cv_macro_f1_std": best["macro_f1_std"],
    }
    (RESULTS_DIR / "final_model.json").write_text(json.dumps(selection, indent=2) + "\n")
    log(f"Selected {config}/{model}")

    predicted = leave_one_participant_out(
        fitted[config, model].pipeline, configs[config], data.labels, data.participants, jobs
    )
    per_participant_metrics(data.labels, predicted, data.participants).to_csv(
        RESULTS_DIR / "leave_one_participant_out.csv", index=False
    )


def run_modalities(data: HARPartition, configs: dict[str, pd.DataFrame], jobs: int) -> None:
    """Accelerometer, gyroscope and both, with the same models, grids and folds."""
    rows = []
    for config, X in configs.items():
        for modality in MODALITIES:
            columns = modality_columns(X.columns, modality)
            results = {
                m: tune(X[columns], data.labels, data.participants, m, n_jobs=jobs)
                for m in COMPARED_MODELS
            }
            table = pd.DataFrame(
                [
                    row(r, config=config, modality=modality, model=m, n_features=len(columns))
                    for m, r in results.items()
                ]
            )
            best = select_best(table)["model"]
            table["selected"] = table["model"] == best
            save_model(results[best], f"modality_{config}_{modality}")
            rows.append(table)
            log(f"{config}/{modality}: best {best}")
    pd.concat(rows).to_csv(RESULTS_DIR / "cv_modalities.csv", index=False)


def run_feature_counts(data: HARPartition, configs: dict[str, pd.DataFrame], jobs: int) -> None:
    """Logistic regression on k features, with selection refitted inside every fold."""
    rows = []
    for config, X in configs.items():
        fitted = {}
        full = tune(X, data.labels, data.participants, "logistic", grid=REDUCED_GRID, n_jobs=jobs)
        for method in REDUCERS:
            for k in FEATURE_COUNTS:
                fitted[method, k] = tune(
                    X,
                    data.labels,
                    data.participants,
                    "logistic",
                    method,
                    k,
                    REDUCED_GRID,
                    n_jobs=jobs,
                )
                rows.append(row(fitted[method, k], config=config, method=method, k=k))
            rows.append(row(full, config=config, method=method, k=X.shape[1]))
            log(f"{config}/{method} done")
        table = pd.DataFrame(rows).query("config == @config and method == 'tree'")
        k = smallest_within_one_se(table)
        chosen = full if k == X.shape[1] else fitted["tree", k]
        save_model(chosen, f"reduced_{config}")
        log(f"{config}: smallest tree-ranked set within one standard error has k={k}")
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "cv_feature_counts.csv", index=False)


def run_sedentary(data: HARPartition, configs: dict[str, pd.DataFrame], jobs: int) -> None:
    """Binary sedentary-posture proxy."""
    target, rows, fitted = sedentary_labels(data.labels), [], {}
    for config, X in configs.items():
        for model in ("dummy", *COMPARED_MODELS):
            fitted[config, model] = tune(X, target, data.participants, model, n_jobs=jobs)
            rows.append(row(fitted[config, model], config=config, model=model))
            log(f"{config}/{model}: macro F1 {rows[-1]['macro_f1_mean']:.4f}")
    table = pd.DataFrame(rows)
    best = select_best(table)
    table["selected"] = table.index == best.name
    table.to_csv(RESULTS_DIR / "cv_sedentary.csv", index=False)
    save_model(fitted[best["config"], best["model"]], "sedentary")


STAGES = {
    "models": run_models,
    "modalities": run_modalities,
    "feature_counts": run_feature_counts,
    "sedentary": run_sedentary,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", choices=["all", *STAGES], default="all")
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = parser.parse_args()
    # scikit-learn 1.10 renames C in LogisticRegression; the old name works until 1.14.
    warnings.filterwarnings("ignore", category=FutureWarning)
    RESULTS_DIR.mkdir(exist_ok=True)
    MODELS_DIR.mkdir(exist_ok=True)
    data = load_partition("train")
    configs = {"supplied": data.features, "extracted": extract_features(data.signals)}
    # Threads share one copy of the data and libraries; worker processes would each load their own.
    with joblib.parallel_config(backend="threading"):
        for name, stage in STAGES.items():
            if args.stage in ("all", name):
                log(f"Stage: {name}")
                stage(data, configs, args.jobs)


if __name__ == "__main__":
    main()
