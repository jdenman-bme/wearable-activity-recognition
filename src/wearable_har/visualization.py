"""Matplotlib figures. Every function takes data and returns a Figure."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

from .config import (
    ACTIVITIES,
    ACTIVITY_NAMES,
    AXIS_COLORS,
    BURGUNDY,
    NAVY,
    SAMPLING_RATE,
    SLATE,
    TEAL,
    WINDOW_LENGTH,
)
from .models import MODELS
from .signal_processing import power_spectrum, sensor_axes, sensor_magnitude

GRID = "#E3E6EA"
PALE = "#C9D0D9"
SEQUENTIAL = LinearSegmentedColormap.from_list("navy", ["#FFFFFF", "#9DB3CB", NAVY])
DIVERGING = LinearSegmentedColormap.from_list("div", [BURGUNDY, "#F1F1F1", NAVY])
CONFIG_COLORS = {"supplied": NAVY, "extracted": TEAL}
CONFIG_LABELS = {
    "supplied": "A: 561 supplied features",
    "extracted": "B: 252 features from this project",
}
MODALITY_LABELS = {
    "accelerometer": "Accelerometer",
    "gyroscope": "Gyroscope",
    "combined": "Both sensors",
}
SHORT_NAMES = ["Walk", "Upstairs", "Downstairs", "Sit", "Stand", "Lie"]
TIME = np.arange(WINDOW_LENGTH) / SAMPLING_RATE

STYLE = {
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": SLATE,
    "axes.labelcolor": NAVY,
    "axes.titlecolor": NAVY,
    "text.color": NAVY,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.7,
    "xtick.color": SLATE,
    "ytick.color": SLATE,
    "lines.linewidth": 1.6,
    "legend.frameon": False,
    "figure.constrained_layout.use": True,
}


def use_style() -> None:
    plt.rcParams.update(STYLE)


def class_distribution(counts: pd.DataFrame) -> Figure:
    fig, ax = plt.subplots(figsize=(7, 3.4))
    y = np.arange(len(counts))
    total = counts["train"] + counts["test"]
    ax.barh(y, counts["train"], color=NAVY, height=0.62, label="Training", edgecolor="white")
    ax.barh(
        y,
        counts["test"],
        left=counts["train"],
        color=TEAL,
        height=0.62,
        label="Test",
        edgecolor="white",
    )
    for i, n in enumerate(total):
        ax.text(n + 20, i, f"{n:,} ({n / total.sum():.0%})", va="center")
    ax.set_yticks(y, counts["activity"])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set(title="Windows per activity", xlabel="Number of 2.56 s windows", xlim=(0, 2350))
    ax.legend(loc="upper right", bbox_to_anchor=(1, 1.14), ncols=2)
    return fig


def participant_distribution(counts: pd.DataFrame) -> Figure:
    totals = counts.groupby(["participant", "partition"])["windows"].sum().reset_index()
    totals = totals.sort_values("participant")
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    for partition, color, label in (("train", NAVY, "Training"), ("test", TEAL, "Test")):
        part = totals[totals["partition"] == partition]
        ax.bar(part["participant"], part["windows"], color=color, width=0.75, label=label)
    ax.set_xticks(range(1, 31))
    ax.grid(axis="x", visible=False)
    ax.set(title="Windows per participant", xlabel="Participant ID", ylabel="Windows")
    ax.set_ylim(0, totals["windows"].max() * 1.12)
    ax.legend(loc="upper right", bbox_to_anchor=(1, 1.16), ncols=2)
    return fig


def signals_by_activity(windows: dict[int, np.ndarray], sensor: str, person: int) -> Figure:
    """One panel per activity. ``windows`` maps activity code to a (9, 128) array."""
    label = "Acceleration (g)" if sensor != "gyro" else "Angular velocity (rad/s)"
    title = {
        "total_acc": "Total acceleration, gravity included",
        "body_acc": "Body acceleration, gravity removed",
        "gyro": "Angular velocity",
    }[sensor]
    fig, axes = plt.subplots(2, 3, figsize=(8, 4.4), sharex=True, sharey=True)
    for ax, (code, window) in zip(axes.flat, windows.items(), strict=True):
        for values, (axis, color) in zip(
            sensor_axes(window, sensor), AXIS_COLORS.items(), strict=True
        ):
            ax.plot(TIME, values, color=color, label=axis.upper(), lw=1.3)
        ax.plot(
            TIME, sensor_magnitude(window, sensor), color=SLATE, lw=1, ls=":", label="Magnitude"
        )
        ax.set_title(ACTIVITIES[code])
    fig.supxlabel("Time (s)", fontsize=9)
    fig.supylabel(label, fontsize=9)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper right", ncols=4)
    fig.suptitle(
        f"{title} (participant {person})", x=0.01, ha="left", fontsize=10, fontweight="bold"
    )
    return fig


def time_and_frequency(windows: dict[int, np.ndarray], person: int) -> Figure:
    """Total acceleration magnitude in time and frequency for three activities."""
    fig, axes = plt.subplots(3, 2, figsize=(7.5, 5.4), sharex="col", sharey="col")
    for row, (code, window) in zip(axes, windows.items(), strict=True):
        magnitude = sensor_magnitude(window, "total_acc")
        frequencies, density = power_spectrum(magnitude)
        row[0].plot(TIME, magnitude, color=NAVY)
        row[0].set(title=ACTIVITIES[code], ylabel="|a| (g)")
        row[1].plot(frequencies[1:], np.maximum(density[1:], 1e-9), color=TEAL)
        row[1].set(yscale="log", ylabel="PSD (g²/Hz)", xlim=(0, 25), ylim=(1e-8, 1))
        peak = density[1:].argmax() + 1
        if density[peak] > 1e-4:  # label a peak only where there is real movement
            row[1].plot(frequencies[peak], density[peak], "o", color=BURGUNDY, ms=5)
            row[1].annotate(
                f"peak {frequencies[peak]:.1f} Hz",
                (frequencies[peak], density[peak]),
                xytext=(7, 5),
                textcoords="offset points",
            )
    axes[-1, 0].set_xlabel("Time (s)")
    axes[-1, 1].set_xlabel("Frequency (Hz), bins 0.39 Hz apart")
    fig.suptitle(
        f"Total acceleration magnitude in time and frequency (participant {person})",
        x=0.01,
        ha="left",
        fontsize=10,
        fontweight="bold",
    )
    return fig


def pca_panels(scores: np.ndarray, labels: np.ndarray, explained: np.ndarray) -> Figure:
    """One panel per activity, so six classes never compete for colour."""
    fig, axes = plt.subplots(2, 3, figsize=(8, 5), sharex=True, sharey=True)
    for ax, (code, name) in zip(axes.flat, ACTIVITIES.items(), strict=True):
        inside = labels == code
        ax.scatter(*scores[~inside].T, s=2, color=PALE, linewidths=0, rasterized=True)
        color = NAVY if code <= 3 else TEAL
        ax.scatter(*scores[inside].T, s=3, color=color, linewidths=0, rasterized=True)
        ax.set_title(name)
    fig.supxlabel(f"Component 1 ({explained[0]:.0%} of variance)", fontsize=9)
    fig.supylabel(f"Component 2 ({explained[1]:.0%} of variance)", fontsize=9)
    fig.suptitle(
        "PCA of the training windows (each activity highlighted against the rest)",
        x=0.01,
        ha="left",
        fontsize=10,
        fontweight="bold",
    )
    return fig


def correlation_heatmap(features: pd.DataFrame) -> Figure:
    matrix = features.corr()
    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(matrix, cmap=DIVERGING, vmin=-1, vmax=1)
    ax.set_xticks(range(len(matrix)), matrix.columns, rotation=90)
    ax.set_yticks(range(len(matrix)), matrix.columns)
    ax.grid(visible=False)
    ax.set_title("Correlation between selected features (training windows)")
    fig.colorbar(image, label="Pearson correlation", shrink=0.8)
    return fig


def cv_comparison(table: pd.DataFrame, folds: pd.DataFrame) -> Figure:
    """Mean ± SD across folds, with each fold as a small dot."""
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    names = [m for m in MODELS if m != "dummy"]
    for offset, (config, color) in zip((-0.16, 0.16), CONFIG_COLORS.items(), strict=True):
        part = table[table["config"] == config].set_index("model").loc[names]
        y = np.arange(len(names)) + offset
        for position, name in zip(y, names, strict=True):
            scores = folds.loc[(folds["config"] == config) & (folds["model"] == name), "macro_f1"]
            ax.scatter(scores, np.full(len(scores), position), s=9, color=color, alpha=0.4, lw=0)
        ax.errorbar(
            part["macro_f1_mean"],
            y,
            xerr=part["macro_f1_std"],
            fmt="o",
            color=color,
            ms=6,
            capsize=3,
            lw=1.4,
            label=CONFIG_LABELS[config],
        )
    ax.set_yticks(range(len(names)), [MODELS[m].label for m in names])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    dummy = table.loc[table["model"] == "dummy", "macro_f1_mean"].iloc[0]
    ax.set(
        title="Grouped cross-validation on 21 training participants",
        xlabel=f"Macro F1 (mean ± SD over 5 folds; small dots are folds; dummy = {dummy:.2f})",
    )
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.17), ncols=2)
    return fig


def share_label(share: float) -> str:
    """Whole percent, but never round an imperfect row up to 100%."""
    return f"{share:.1%}" if 0.995 <= share < 1 else f"{share:.0%}"


def _draw_confusion(ax, matrix: np.ndarray, show_y: bool = True) -> None:
    share = matrix / matrix.sum(axis=1, keepdims=True)
    ax.imshow(share, cmap=SEQUENTIAL, vmin=0, vmax=1)
    for i, j in np.ndindex(matrix.shape):
        if matrix[i, j]:
            ax.text(
                j,
                i,
                f"{matrix[i, j]}\n{share_label(share[i, j])}"
                if share[i, j] >= 0.01
                else matrix[i, j],
                ha="center",
                va="center",
                fontsize=7,
                color="white" if share[i, j] > 0.5 else NAVY,
            )
    ax.set_xticks(range(6), SHORT_NAMES, rotation=40, ha="right")
    ax.set_yticks(range(6), SHORT_NAMES if show_y else [])
    ax.grid(visible=False)
    ax.set_xlabel("Predicted")


def confusion_figure(confusion: pd.DataFrame, title: str) -> Figure:
    fig, ax = plt.subplots(figsize=(5.4, 5))
    _draw_confusion(ax, confusion.to_numpy())
    ax.set(title=title, ylabel="True activity")
    return fig


def modality_confusions(table: pd.DataFrame, config: str) -> Figure:
    fig, axes = plt.subplots(1, 3, figsize=(10, 4.7))
    for i, (ax, (modality, label)) in enumerate(zip(axes, MODALITY_LABELS.items(), strict=True)):
        part = table[(table["config"] == config) & (table["modality"] == modality)]
        _draw_confusion(ax, part[ACTIVITY_NAMES].to_numpy(), show_y=i == 0)
        ax.set_title(label)
    axes[0].set_ylabel("True activity")
    fig.suptitle(
        f"Held-out confusion by sensor ({CONFIG_LABELS[config]})",
        x=0.01,
        ha="left",
        fontsize=10,
        fontweight="bold",
    )
    return fig


def per_class_figure(table: pd.DataFrame) -> Figure:
    fig, ax = plt.subplots(figsize=(7, 3.4))
    y = np.arange(len(table))
    markers = (("precision", NAVY, "s"), ("recall", TEAL, "o"), ("f1", BURGUNDY, "D"))
    low = table[["precision", "recall", "f1"]].min(axis=1)
    high = table[["precision", "recall", "f1"]].max(axis=1)
    ax.hlines(y, low, high, color=PALE, lw=2, zorder=1)
    for metric, color, marker in markers:
        ax.scatter(table[metric], y, color=color, marker=marker, s=34, label=metric.capitalize())
    ax.set_yticks(y, table["activity"])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set(title="Held-out performance by activity (axis does not start at 0)", xlabel="Score")
    ax.set_xlim(right=1.005)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.18), ncols=3)
    return fig


def participant_performance(test: pd.DataFrame, training: pd.DataFrame) -> Figure:
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    training, test = (t.sort_values("accuracy", ignore_index=True) for t in (training, test))
    gap = len(training) + 1
    for table, start, color, label in (
        (training, 0, NAVY, "Training participants (each left out in turn)"),
        (test, gap, TEAL, "Held-out test participants"),
    ):
        x = np.arange(len(table)) + start
        ax.scatter(x, table["accuracy"], color=color, s=30, label=label)
        ax.hlines(table["accuracy"].mean(), x[0] - 0.4, x[-1] + 0.4, color=color, lw=1, ls="--")
    ids = [*training["participant"], *test["participant"]]
    ax.set_xticks([*range(len(training)), *(np.arange(len(test)) + gap)], ids)
    ax.grid(axis="x", visible=False)
    ax.set(
        title="Accuracy for each unseen participant (dashed: mean; axis does not start at 0)",
        xlabel="Participant ID, sorted within group",
        ylabel="Accuracy",
    )
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.2), ncols=2)
    return fig


def modality_comparison(table: pd.DataFrame, metrics: tuple[str, ...]) -> Figure:
    fig, axes = plt.subplots(
        1, len(metrics), figsize=(4.2 * len(metrics), 3.5), sharey=True, squeeze=False
    )
    names = {"accuracy": "Accuracy", "macro_f1": "Macro F1"}
    for ax, metric in zip(axes[0], metrics, strict=True):
        for offset, (config, color) in zip((-0.19, 0.19), CONFIG_COLORS.items(), strict=True):
            part = table[table["config"] == config].set_index("modality").loc[[*MODALITY_LABELS]]
            y = np.arange(3) + offset
            value = part[metric]
            error = [value - part[f"{metric}_ci_low"], part[f"{metric}_ci_high"] - value]
            ax.barh(y, value, color=color, height=0.34, label=CONFIG_LABELS[config])
            ax.errorbar(value, y, xerr=error, fmt="none", ecolor=SLATE, capsize=2.5, lw=1.1)
            for position, v in zip(y, value, strict=True):
                ax.text(0.02, position, f"{v:.3f}", color="white", va="center", fontsize=8)
        ax.set_yticks(range(3), MODALITY_LABELS.values())
        ax.grid(axis="y", visible=False)
        ax.set(xlabel=f"{names[metric]} on held-out participants", xlim=(0, 1), title=names[metric])
    axes[0, 0].invert_yaxis()
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower left", ncols=2)
    return fig


def importance_bars(
    names: pd.Series, mean: pd.Series, std: pd.Series, title: str, xlabel: str
) -> Figure:
    fig, ax = plt.subplots(figsize=(7, 0.26 * len(names) + 1.1))
    ax.barh(range(len(names)), mean, xerr=std, color=NAVY, height=0.62, ecolor=SLATE, capsize=2)
    ax.set_yticks(range(len(names)), names)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set(title=title, xlabel=xlabel)
    return fig


def shap_summary(sample: dict[str, np.ndarray], code: int, top: int = 12) -> Figure:
    """Beeswarm for one activity: position is the SHAP value, colour the feature value."""
    values, inputs = sample["values"][:, :, code - 1], sample["inputs"]
    order = np.abs(values).mean(axis=0).argsort()[::-1][:top]
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(7, 0.32 * top + 1.2))
    for row, column in enumerate(order):
        ranks = pd.Series(inputs[:, column]).rank(pct=True)
        points = ax.scatter(
            values[:, column],
            row + rng.uniform(-0.28, 0.28, len(values)),
            c=ranks,
            cmap=LinearSegmentedColormap.from_list("t", [TEAL, "#D9DDE2", BURGUNDY]),
            s=6,
            linewidths=0,
            vmin=0,
            vmax=1,
        )
    ax.axvline(0, color=SLATE, lw=0.8)
    ax.set_yticks(range(top), sample["features"][order])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set(
        title=f"SHAP values for “{ACTIVITIES[code]}”",
        xlabel=f"SHAP value (positive pushes the prediction towards {ACTIVITIES[code].lower()})",
    )
    bar = fig.colorbar(points, ticks=[0.02, 0.98], shrink=0.7)
    bar.ax.set_yticklabels(["Low", "High"])
    bar.set_label("Feature value (percentile)")
    return fig


def shap_by_class(importance: pd.DataFrame, top: int = 15) -> Figure:
    part = importance.head(top)
    matrix = part[ACTIVITY_NAMES].to_numpy()
    fig, ax = plt.subplots(figsize=(7, 0.3 * top + 1.4))
    image = ax.imshow(matrix, cmap=SEQUENTIAL, aspect="auto", vmin=0)
    for i, j in np.ndindex(matrix.shape):
        color = "white" if matrix[i, j] > 0.55 * matrix.max() else NAVY
        ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", fontsize=7, color=color)
    ax.set_xticks(range(6), SHORT_NAMES)
    ax.set_yticks(range(top), part["feature"])
    ax.grid(visible=False)
    ax.set_title("Mean |SHAP| by activity")
    fig.colorbar(image, label="Mean |SHAP value|", shrink=0.7)
    return fig


def shap_window(sample: dict[str, np.ndarray], index: int, top: int = 10) -> Figure:
    """Largest contributions to the predicted activity for one test window."""
    code = int(sample["predicted"][index])
    values = sample["values"][index, :, code - 1]
    order = np.abs(values).argsort()[::-1][:top]
    names = [f"{sample['features'][i]} = {sample['inputs'][index, i]:.3g}" for i in order]
    fig, ax = plt.subplots(figsize=(7, 0.3 * top + 1.2))
    colors = [NAVY if v > 0 else BURGUNDY for v in values[order]]
    ax.barh(range(top), values[order], color=colors, height=0.62)
    ax.axvline(0, color=SLATE, lw=0.8)
    ax.set_yticks(range(top), names)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    actual = ACTIVITIES[int(sample["actual"][index])]
    ax.set(
        title=f"One test window: predicted {ACTIVITIES[code].lower()}, actually {actual.lower()}",
        xlabel="SHAP value for the predicted activity (right supports it, left opposes it)",
    )
    return fig


def feature_count_curve(table: pd.DataFrame) -> Figure:
    methods = {
        "tree": ("Extra-trees ranking", NAVY, "o"),
        "anova": ("ANOVA F ranking", TEAL, "s"),
        "pca": ("PCA components", BURGUNDY, "D"),
    }
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.6), sharey=True)
    for ax, (config, title) in zip(axes, CONFIG_LABELS.items(), strict=True):
        for shift, (method, (label, color, marker)) in zip(
            (0.96, 1.0, 1.04), methods.items(), strict=True
        ):
            part = table[(table["config"] == config) & (table["method"] == method)].sort_values("k")
            ax.errorbar(
                part["k"] * shift,
                part["macro_f1_mean"],
                yerr=part["macro_f1_std"],
                color=color,
                marker=marker,
                ms=5,
                lw=1.4,
                elinewidth=0.9,
                capsize=2,
                label=label,
            )
        ticks = sorted(table.loc[table["config"] == config, "k"].unique())
        ax.set_xscale("log")
        ax.set_xticks(ticks, ticks)
        ax.minorticks_off()
        ax.set(title=title, xlabel="Number of dimensions kept (log scale)")
    axes[0].set_ylabel("Cross-validated macro F1\n(mean ± SD, 5 folds)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower left", ncols=3)
    return fig


def roc_figure(curve: pd.DataFrame, auc: float) -> Figure:
    fig, ax = plt.subplots(figsize=(4.6, 4.3))
    ax.plot(curve["fpr"], curve["tpr"], color=NAVY, lw=2, label=f"Model (AUC {auc:.3f})")
    ax.plot([0, 1], [0, 1], color=SLATE, lw=1, ls="--", label="Chance (AUC 0.5)")
    ax.set(
        title="Sedentary-posture proxy: ROC curve",
        aspect="equal",
        xlabel="False positive rate (1 − specificity)",
        ylabel="True positive rate (sensitivity)",
    )
    ax.legend(loc="lower right")
    return fig


def precision_recall_figure(curve: pd.DataFrame, ap: float, prevalence: float) -> Figure:
    fig, ax = plt.subplots(figsize=(4.6, 4.3))
    label = f"Model (average precision {ap:.3f})"
    ax.plot(curve["recall"], curve["precision"], color=NAVY, lw=2, label=label)
    ax.axhline(prevalence, color=SLATE, lw=1, ls="--", label=f"Chance ({prevalence:.2f})")
    ax.set(
        title="Sedentary-posture proxy: precision-recall",
        ylim=(0, 1.03),
        xlabel="Recall (sensitivity)",
        ylabel="Precision",
    )
    ax.legend(loc="lower left")
    return fig
