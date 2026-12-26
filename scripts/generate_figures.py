"""Draw every figure in figures/ from the dataset and the tables in results/."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from wearable_har import visualization as viz
from wearable_har.config import ACTIVITIES, FIGURES_DIR, RESULTS_DIR, SEED
from wearable_har.data_loader import HARPartition, load_partition
from wearable_har.feature_extraction import extract_features
from wearable_har.signal_processing import sensor_magnitude

EXAMPLE_PARTICIPANT = 1  # a training participant
CORRELATION_FEATURES = [
    "total_acc_x_mean", "total_acc_y_mean", "total_acc_z_mean", "body_acc_x_std",
    "body_acc_y_std", "body_acc_z_std", "body_acc_mag_mean", "body_acc_mag_rms",
    "body_acc_mag_spec_entropy", "body_acc_mag_dom_freq", "gyro_x_std", "gyro_y_std",
    "gyro_z_std", "gyro_mag_mean", "gyro_mag_rms", "gyro_mag_spec_entropy",
]  # fmt: skip


def table(name: str) -> pd.DataFrame:
    path = RESULTS_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing. Run the training and evaluation scripts.")
    return pd.read_csv(path)


def save(figure, name: str) -> None:
    figure.savefig(FIGURES_DIR / f"{name}.png", dpi=300, metadata={"Software": None})
    plt.close(figure)


def typical_windows(data: HARPartition, person: int) -> dict[int, np.ndarray]:
    """For each activity, the participant's window with the median movement intensity."""
    chosen = {}
    for code in ACTIVITIES:
        rows = np.flatnonzero((data.participants == person) & (data.labels == code))
        intensity = sensor_magnitude(data.signals[rows], "body_acc").mean(axis=-1)
        chosen[code] = data.signals[rows[intensity.argsort()[len(rows) // 2]]]
    return chosen


def data_figures() -> None:
    train = load_partition("train")
    features = extract_features(train.signals)
    windows = typical_windows(train, EXAMPLE_PARTICIPANT)
    save(viz.class_distribution(table("class_counts.csv")), "01_class_distribution")
    save(viz.participant_distribution(table("participant_counts.csv")), "02_participants")
    acceleration = viz.signals_by_activity(windows, "total_acc", EXAMPLE_PARTICIPANT)
    save(acceleration, "03_acceleration_signals")
    save(viz.signals_by_activity(windows, "gyro", EXAMPLE_PARTICIPANT), "04_gyroscope_signals")
    compared = {code: windows[code] for code in (1, 3, 5)}
    save(viz.time_and_frequency(compared, EXAMPLE_PARTICIPANT), "05_time_and_frequency")
    pca = PCA(n_components=2, random_state=SEED)
    scores = pca.fit_transform(StandardScaler().fit_transform(features))
    save(viz.pca_panels(scores, train.labels, pca.explained_variance_ratio_), "06_pca")
    save(viz.correlation_heatmap(features[CORRELATION_FEATURES]), "17_feature_correlation")


def result_figures() -> None:
    chosen = json.loads((RESULTS_DIR / "final_model.json").read_text())
    folds = table("cv_fold_scores.csv")
    save(viz.cv_comparison(table("cv_models.csv"), folds), "07_cv_model_comparison")
    confusion = table("test_confusion.csv").set_index("true activity")
    title = f"Held-out test windows: {chosen['label'].lower()}"
    save(viz.confusion_figure(confusion, title), "08_test_confusion_matrix")
    save(viz.per_class_figure(table("test_per_class.csv")), "09_per_class_performance")
    save(
        viz.participant_performance(
            table("test_participants.csv"), table("leave_one_participant_out.csv")
        ),
        "10_participant_performance",
    )
    modalities = table("test_modalities.csv")
    both = viz.modality_comparison(modalities, ("accuracy", "macro_f1"))
    save(both, "11_sensor_comparison")
    confusions = table("test_modality_confusions.csv")
    save(viz.modality_confusions(confusions, "extracted"), "18_sensor_confusion_matrices")

    importance = table("permutation_importance.csv").head(20)
    save(
        viz.importance_bars(
            importance["feature"],
            importance["importance_mean"],
            importance["importance_std"],
            "Permutation importance of the final model, one feature at a time",
            "Drop in held-out macro F1 (mean ± SD over 10 shuffles)",
        ),
        "12_permutation_importance",
    )
    families = table("permutation_importance_families.csv")
    for config, name in (
        ("supplied", "19_family_importance_a"),
        ("extracted", "20_family_importance_b"),
    ):
        part = families[families["config"] == config]
        save(
            viz.importance_bars(
                part["family"],
                part["importance_mean"],
                part["importance_std"],
                f"Shuffling whole signals ({viz.CONFIG_LABELS[config]})",
                "Drop in held-out macro F1 (mean ± SD over 10 shuffles)",
            ),
            name,
        )
    save(viz.feature_count_curve(table("cv_feature_counts.csv")), "14_feature_count")
    binary = json.loads((RESULTS_DIR / "test_sedentary.json").read_text())
    save(viz.roc_figure(table("sedentary_roc.csv"), binary["roc_auc"]), "15_sedentary_roc")
    positives = binary["true_positive"] + binary["false_negative"]
    total = positives + binary["true_negative"] + binary["false_positive"]
    curve = viz.precision_recall_figure(
        table("sedentary_pr.csv"), binary["average_precision"], positives / total
    )
    save(curve, "16_sedentary_precision_recall")


def shap_figures() -> None:
    with np.load(RESULTS_DIR / "shap_sample.npz", allow_pickle=False) as data:
        sample = dict(data)
    save(viz.shap_summary(sample, 5), "13_shap_summary_standing")
    save(viz.shap_summary(sample, 3), "21_shap_summary_downstairs")
    importance = table("shap_importance.csv")
    save(viz.shap_by_class(importance), "22_shap_by_activity")
    top = importance.head(15)
    figure = viz.importance_bars(
        top["feature"],
        top["mean_over_classes"],
        None,
        "Global SHAP importance",
        "Mean |SHAP value| over activities and windows",
    )
    save(figure, "23_shap_global")
    wrong = np.flatnonzero(sample["actual"] != sample["predicted"])
    save(viz.shap_window(sample, int(wrong[0]) if len(wrong) else 0), "24_shap_one_window")


def main() -> None:
    FIGURES_DIR.mkdir(exist_ok=True)
    viz.use_style()
    data_figures()
    result_figures()
    shap_figures()
    print(f"Figures written to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
