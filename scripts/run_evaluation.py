"""Evaluate the already selected models on the held-out test participants.

Run scripts/train_models.py first. Models, settings and feature counts were all fixed
there; this script only measures them. Stages are independent:

    python scripts/run_evaluation.py --stage explain
"""

from __future__ import annotations

import argparse
import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, precision_recall_curve, roc_curve
from sklearn.pipeline import Pipeline

from wearable_har.config import ACTIVITIES, ACTIVITY_NAMES, MODELS_DIR, RESULTS_DIR, SEED
from wearable_har.data_loader import HARPartition, check_participants_disjoint, load_partition
from wearable_har.evaluation import (
    classification_metrics,
    confusion_table,
    participant_bootstrap,
    per_class_metrics,
    per_participant_metrics,
)
from wearable_har.explainability import (
    family_permutation_importance,
    feature_permutation_importance,
    tree_shap,
)
from wearable_har.feature_extraction import extract_features
from wearable_har.models import MODELS, TREE_MODELS
from wearable_har.sedentary_analysis import binary_metrics, sedentary_labels, sedentary_scores
from wearable_har.sensor_analysis import MODALITIES
from wearable_har.signal_processing import gravity_component, vector_magnitude
from wearable_har.training import select_best

SHAP_WINDOWS_PER_ACTIVITY = 100
SHAP_FEATURES_SAVED = 30
Configs = dict[str, pd.DataFrame]


def load_model(name: str) -> Pipeline:
    """Load a pipeline written by train_models.py on this machine.

    Joblib files can run arbitrary code when opened. Never load one from someone else.
    """
    path = MODELS_DIR / f"{name}.joblib"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing. Run: python scripts/train_models.py")
    return joblib.load(path)


def predict(pipeline: Pipeline, X: pd.DataFrame) -> np.ndarray:
    return pipeline.predict(X[pipeline.feature_names_in_])


def write_json(data: dict, name: str) -> None:
    (RESULTS_DIR / name).write_text(json.dumps(data, indent=2) + "\n")


def write_csv(table: pd.DataFrame, name: str, index: bool = False) -> None:
    table.to_csv(RESULTS_DIR / name, index=index)


def final_model() -> dict:
    return json.loads((RESULTS_DIR / "final_model.json").read_text())


def summarise_dataset(train: HARPartition, test: HARPartition, _: Configs) -> None:
    """Dataset checks quoted in the documentation."""
    check_participants_disjoint(train.participants, test.participants)
    both = [train, test]
    x_train, x_test = (p.features.to_numpy() for p in both)
    lowest, highest = x_train.min(axis=0), x_train.max(axis=0)
    only_in_test = ((lowest > -0.9999) & (x_test.min(axis=0) <= -0.9999)).sum() + (
        (highest < 0.9999) & (x_test.max(axis=0) >= 0.9999)
    ).sum()
    overlap, pairs = 0, 0
    for part in both:
        same = (np.diff(part.participants) == 0) & (np.diff(part.labels) == 0)
        shared = np.isclose(part.signals[:-1, :3, 64:], part.signals[1:, :3, :64], atol=1e-6)
        overlap += int(shared.all(axis=(1, 2))[same].sum())
        pairs += int(same.sum())
    gravity = np.concatenate([gravity_component(p.signals) for p in both])
    magnitude = vector_magnitude(gravity[:, 0], gravity[:, 1], gravity[:, 2])
    per_person = pd.Series(np.concatenate([p.participants for p in both])).value_counts()
    write_json(
        {
            "windows": len(train) + len(test),
            "windows_train": len(train),
            "windows_test": len(test),
            "participants_train": sorted(int(i) for i in set(train.participants)),
            "participants_test": sorted(int(i) for i in set(test.participants)),
            "windows_per_participant_min": int(per_person.min()),
            "windows_per_participant_max": int(per_person.max()),
            "supplied_features": x_train.shape[1],
            "missing_values": int(sum(np.isnan(p.features.to_numpy()).sum() for p in both)),
            "duplicate_feature_rows": int(pd.concat([p.features for p in both]).duplicated().sum()),
            "consecutive_pairs_same_participant_activity": pairs,
            "share_of_those_pairs_overlapping_by_half": overlap / pairs,
            "mean_gravity_magnitude_g": float(magnitude.mean()),
            "supplied_feature_limits_reached_only_by_test_participants": int(only_in_test),
        },
        "dataset_summary.json",
    )
    counts = pd.DataFrame(
        {
            "activity": ACTIVITY_NAMES,
            **{p.name: np.bincount(p.labels, minlength=7)[1:] for p in both},
        }
    )
    write_csv(counts, "class_counts.csv")
    people = pd.concat(
        pd.DataFrame({"participant": p.participants, "partition": p.name, "activity": p.labels})
        for p in both
    )
    people["activity"] = people["activity"].map(ACTIVITIES)
    write_csv(
        people.value_counts()
        .rename("windows")
        .reset_index()
        .sort_values(["participant", "activity"]),
        "participant_counts.csv",
    )


def describe_postures(train: HARPartition, _: HARPartition, __: Configs) -> None:
    """Median posture features for each training participant and activity."""
    columns = ["total_acc_x_mean", "total_acc_y_mean", "total_acc_z_mean", "gyro_x_std"]
    features = extract_features(train.signals)[columns]
    keys = [train.participants, [ACTIVITIES[code] for code in train.labels]]
    medians = features.groupby(keys).median().rename_axis(["participant", "activity"])
    write_csv(medians.reset_index(), "training_posture_medians.csv")


def evaluate_models(_: HARPartition, test: HARPartition, configs: Configs) -> None:
    y, people = test.labels, test.participants
    rows = []
    for config, X in configs.items():
        for model in MODELS:
            predicted = predict(load_model(f"{config}_{model}"), X)
            scores = classification_metrics(y, predicted)
            interval = participant_bootstrap(y, predicted, people).set_index("metric")
            for metric in ("accuracy", "macro_f1"):
                for bound in ("ci_low", "ci_high"):
                    scores[f"{metric}_{bound}"] = interval.loc[metric, bound]
            rows.append({"config": config, "model": model} | scores)
    write_csv(pd.DataFrame(rows), "test_models.csv")

    chosen = final_model()
    pipeline = load_model(f"{chosen['config']}_{chosen['model']}")
    X = configs[chosen["config"]]
    predicted = predict(pipeline, X)
    table = pd.DataFrame(
        {
            "window": np.arange(len(y)),
            "participant": people,
            "actual": [ACTIVITIES[c] for c in y],
            "predicted": [ACTIVITIES[c] for c in predicted],
        }
    )
    write_csv(table, "test_predictions.csv")
    write_csv(per_class_metrics(y, predicted), "test_per_class.csv")
    write_csv(per_participant_metrics(y, predicted, people), "test_participants.csv")
    write_csv(confusion_table(y, predicted), "test_confusion.csv", index=True)
    report = classification_report(y, predicted, target_names=ACTIVITY_NAMES, digits=3)
    (RESULTS_DIR / "test_classification_report.txt").write_text(report)


def evaluate_modalities(_: HARPartition, test: HARPartition, configs: Configs) -> None:
    y, people = test.labels, test.participants
    selected = pd.read_csv(RESULTS_DIR / "cv_modalities.csv").query("selected")
    rows, differences, confusions = [], [], []
    for config, X in configs.items():
        predicted = {m: predict(load_model(f"modality_{config}_{m}"), X) for m in MODALITIES}
        for modality, prediction in predicted.items():
            model = selected.query("config == @config and modality == @modality")["model"].item()
            interval = participant_bootstrap(y, prediction, people).set_index("metric")
            scores = classification_metrics(y, prediction)
            for metric in ("accuracy", "macro_f1"):
                for bound in ("ci_low", "ci_high"):
                    scores[f"{metric}_{bound}"] = interval.loc[metric, bound]
            rows.append({"config": config, "modality": modality, "model": model} | scores)
            matrix = confusion_table(y, prediction).reset_index()
            confusions.append(matrix.assign(config=config, modality=modality))
            if modality != "combined":
                gain = participant_bootstrap(y, predicted["combined"], people, prediction)
                differences.append(
                    gain.assign(config=config, comparison=f"combined minus {modality}")
                )
    write_csv(pd.DataFrame(rows), "test_modalities.csv")
    write_csv(pd.concat(differences), "test_modality_differences.csv")
    write_csv(pd.concat(confusions), "test_modality_confusions.csv")


def evaluate_reduced(_: HARPartition, test: HARPartition, configs: Configs) -> None:
    """Score the reduced models at the feature count that cross-validation chose."""
    y, reduced = test.labels, []
    for config, X in configs.items():
        pipeline = load_model(f"reduced_{config}")
        scores = classification_metrics(y, predict(pipeline, X))
        kept = pipeline["model"].n_features_in_
        if "reduce" in pipeline.named_steps:
            names = pipeline[:-1].get_feature_names_out(X.columns)
            write_csv(pd.DataFrame({"feature": names}), f"reduced_features_{config}.csv")
        reduced.append({"config": config, "k": kept} | scores)
    write_csv(pd.DataFrame(reduced), "test_reduced_features.csv")


def evaluate_sedentary(_: HARPartition, test: HARPartition, configs: Configs) -> None:
    selected = pd.read_csv(RESULTS_DIR / "cv_sedentary.csv").query("selected").iloc[0]
    X, y = configs[selected["config"]], sedentary_labels(test.labels)
    pipeline = load_model("sedentary")
    predicted, scores = pipeline.predict(X), sedentary_scores(pipeline, X)
    metrics = binary_metrics(y, predicted, scores)
    intervals = participant_bootstrap(y, predicted, test.participants).set_index("metric")
    metrics["accuracy_ci"] = intervals.loc["accuracy", ["ci_low", "ci_high"]].tolist()
    write_json(
        {"config": selected["config"], "model": selected["model"]} | metrics,
        "test_sedentary.json",
    )
    fpr, tpr, _ = roc_curve(y, scores)
    precision, recall, _ = precision_recall_curve(y, scores)
    write_csv(pd.DataFrame({"fpr": fpr, "tpr": tpr}), "sedentary_roc.csv")
    write_csv(pd.DataFrame({"recall": recall, "precision": precision}), "sedentary_pr.csv")
    by_activity = pd.DataFrame(
        {"activity": test.labels, "called_sedentary": predicted, "windows": 1}
    )
    by_activity = by_activity.groupby("activity").sum().reset_index()
    by_activity["activity"] = by_activity["activity"].map(ACTIVITIES)
    write_csv(by_activity, "sedentary_by_activity.csv")


def explain(_: HARPartition, test: HARPartition, configs: Configs) -> None:
    chosen, y = final_model(), test.labels
    cv = pd.read_csv(RESULTS_DIR / "cv_models.csv")
    pipeline, X = load_model(f"{chosen['config']}_{chosen['model']}"), configs[chosen["config"]]
    write_csv(
        feature_permutation_importance(pipeline, X, y, n_repeats=10),
        "permutation_importance.csv",
    )
    families = []
    for config, features in configs.items():
        best = select_best(cv.query("config == @config"))["model"]
        table = family_permutation_importance(load_model(f"{config}_{best}"), features, y)
        families.append(table.assign(config=config, model=best))
    write_csv(pd.concat(families), "permutation_importance_families.csv")

    # SHAP uses the best tree model on this project's features, whose units are physical.
    tree = select_best(cv[(cv["config"] == "extracted") & cv["model"].isin(TREE_MODELS)])["model"]
    rng = np.random.default_rng(SEED)
    rows = np.sort(
        np.concatenate(
            [
                rng.choice(np.flatnonzero(y == code), SHAP_WINDOWS_PER_ACTIVITY, replace=False)
                for code in ACTIVITIES
            ]
        )
    )
    model = load_model(f"extracted_{tree}")
    values, inputs, base = tree_shap(model, configs["extracted"].iloc[rows])
    importance = pd.DataFrame(np.abs(values).mean(axis=0), columns=ACTIVITY_NAMES)
    importance.insert(0, "feature", inputs.columns)
    importance.insert(1, "mean_over_classes", importance[ACTIVITY_NAMES].mean(axis=1))
    importance = importance.sort_values("mean_over_classes", ascending=False)
    write_csv(importance, "shap_importance.csv")
    keep = importance.index[:SHAP_FEATURES_SAVED].to_numpy()
    np.savez_compressed(
        RESULTS_DIR / "shap_sample.npz",
        model=np.array(tree),
        window=rows,
        actual=y[rows],
        predicted=predict(model, configs["extracted"].iloc[rows]),
        features=np.array(inputs.columns[keep], dtype=str),
        values=values[:, keep].astype(np.float32),
        other=np.delete(values, keep, axis=1).sum(axis=1).astype(np.float32),
        inputs=inputs.to_numpy()[:, keep].astype(np.float32),
        base=base.astype(np.float32),
    )


STAGES = {
    "dataset": summarise_dataset,
    "postures": describe_postures,
    "models": evaluate_models,
    "modalities": evaluate_modalities,
    "reduced": evaluate_reduced,
    "sedentary": evaluate_sedentary,
    "explain": explain,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", choices=["all", *STAGES], default="all")
    args = parser.parse_args()
    train, test = load_partition("train"), load_partition("test")
    configs = {"supplied": test.features, "extracted": extract_features(test.signals)}
    for name, stage in STAGES.items():
        if args.stage in ("all", name):
            started = time.time()
            stage(train, test, configs)
            print(f"{name}: {time.time() - started:.0f} s", flush=True)


if __name__ == "__main__":
    main()
