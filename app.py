"""Interactive dashboard. Run with: streamlit run app.py"""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from wearable_har.config import (
    ACTIVITIES,
    ACTIVITY_NAMES,
    AXIS_COLORS,
    BURGUNDY,
    CHANNELS,
    MODELS_DIR,
    NAVY,
    RESULTS_DIR,
    SAMPLING_RATE,
    SLATE,
    TEAL,
    WINDOW_LENGTH,
)
from wearable_har.data_loader import HARPartition, dataset_available, load_partition
from wearable_har.feature_extraction import extract_features
from wearable_har.models import MODELS
from wearable_har.signal_processing import power_spectrum, sensor_axes, sensor_magnitude
from wearable_har.visualization import share_label

SENSORS = {
    "Accelerometer: total acceleration": ("total_acc", "Acceleration (g)"),
    "Accelerometer: body acceleration (gravity removed)": ("body_acc", "Acceleration (g)"),
    "Gyroscope: angular velocity": ("gyro", "Angular velocity (rad/s)"),
}
CONFIGS = {"supplied": "A: supplied (561)", "extracted": "B: this project (252)"}
CONFIG_COLORS = {"supplied": NAVY, "extracted": TEAL}
MODALITIES = {"accelerometer": "Accelerometer", "gyroscope": "Gyroscope", "combined": "Both"}
METHODS = {"tree": "Extra-trees ranking", "anova": "ANOVA F ranking", "pca": "PCA components"}
COLORSCALE = [[0, "#FFFFFF"], [0.5, "#9DB3CB"], [1, NAVY]]
KEY_FEATURES = [
    "total_acc_x_mean", "total_acc_y_mean", "total_acc_z_mean", "body_acc_mag_rms",
    "total_acc_mag_dom_freq", "gyro_mag_rms",
]  # fmt: skip
FEATURE_UNITS = {
    "total_acc_x_mean": "g", "total_acc_y_mean": "g", "total_acc_z_mean": "g",
    "body_acc_mag_rms": "g", "total_acc_mag_dom_freq": "Hz", "gyro_mag_rms": "rad/s",
}  # fmt: skip
TIME = np.arange(WINDOW_LENGTH) / SAMPLING_RATE


# ---------- shared helpers ----------


def style(figure: go.Figure, x_title: str, y_title: str, height: int = 340) -> go.Figure:
    figure.update_layout(
        template="plotly_white",
        height=height,
        margin={"l": 10, "r": 10, "t": 30, "b": 10},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": NAVY},
        legend={"orientation": "h", "y": 1.12, "x": 0, "traceorder": "normal"},
        modebar={"bgcolor": "rgba(0,0,0,0)", "color": "#B8C2CE", "activecolor": SLATE},
        xaxis_title=x_title,
        yaxis_title=y_title,
    )
    return figure


@st.cache_data
def table(name: str) -> pd.DataFrame:
    return pd.read_csv(RESULTS_DIR / name)


@st.cache_data
def record(name: str) -> dict:
    return json.loads((RESULTS_DIR / name).read_text())


@st.cache_resource(show_spinner="Loading the dataset")
def partition(name: str) -> HARPartition:
    return load_partition(name)


@st.cache_resource(show_spinner="Loading the trained model")
def final_pipeline():
    """Load the model trained on this computer, or None. Never open a model from elsewhere."""
    chosen = record("final_model.json")
    path = MODELS_DIR / f"{chosen['config']}_{chosen['model']}.joblib"
    return joblib.load(path) if path.exists() else None


def needs_data() -> bool:
    if dataset_available():
        return False
    st.info(
        "This tab reads the sensor recordings, which are not stored in the repository. "
        "Run `python scripts/download_data.py`, then reload the page."
    )
    return True


def confusion_plot(matrix: pd.DataFrame, height: int = 430) -> go.Figure:
    counts = matrix.to_numpy()
    share = counts / counts.sum(axis=1, keepdims=True)
    figure = go.Figure(
        go.Heatmap(
            z=share, x=matrix.columns, y=matrix.index, zmin=0, zmax=1, colorscale=COLORSCALE,
            text=[[f"{n}<br>{share_label(s)}" for n, s in zip(*r, strict=True)]
                  for r in zip(counts, share, strict=True)],
            texttemplate="%{text}", colorbar={"title": "Row share", "tickformat": ".0%"},
            hovertemplate="Actual %{y}<br>Predicted %{x}<br>%{z:.1%} of actual<extra></extra>",
        )
    )  # fmt: skip
    figure.update_yaxes(autorange="reversed")
    return style(figure, "Predicted", "Actual", height)


def horizontal_bars(names, values, errors, x_title: str, height: int = 420) -> go.Figure:
    figure = go.Figure(
        go.Bar(
            x=values, y=names, orientation="h", marker_color=NAVY,
            error_x=None if errors is None else {"array": errors, "color": SLATE, "thickness": 1},
            hovertemplate="%{y}: %{x:.4f}<extra></extra>",
        )
    )  # fmt: skip
    figure.update_yaxes(autorange="reversed")
    return style(figure, x_title, "", height)


def waveform_plot(window: np.ndarray, sensor: str, unit: str, shown: list[str]) -> go.Figure:
    figure = go.Figure()
    for i, (axis, color) in enumerate(AXIS_COLORS.items()):
        if axis.upper() in shown:
            figure.add_scatter(
                x=TIME, y=sensor_axes(window, sensor)[i], name=axis.upper(), line_color=color
            )
    if "Magnitude" in shown:
        figure.add_scatter(
            x=TIME, y=sensor_magnitude(window, sensor), name="Magnitude",
            line={"color": SLATE, "dash": "dot"},
        )  # fmt: skip
    figure.update_traces(mode="lines", hovertemplate="%{y:.3f}")
    figure.update_layout(hovermode="x unified")
    return style(figure, "Time (s)", unit)


def pick_window(data: HARPartition, key: str) -> int | None:
    """Participant, activity and window selectors. Returns the row, or None if none match."""
    left, middle, right = st.columns(3)
    person = left.selectbox("Participant", np.unique(data.participants), key=f"{key}_person")
    code = middle.selectbox("Activity", ACTIVITIES, format_func=ACTIVITIES.get, key=f"{key}_code")
    rows = np.flatnonzero((data.participants == person) & (data.labels == code))
    if not len(rows):
        st.warning("This participant has no windows for that activity.")
        return None
    number = right.number_input(
        f"Window (1 to {len(rows)})", 1, len(rows), 1, key=f"{key}_window_{person}_{code}"
    )
    return int(rows[number - 1])


# ---------- tabs ----------


def overview_tab() -> None:
    data, chosen = record("dataset_summary.json"), record("final_model.json")
    tests = table("test_models.csv")
    final = tests[(tests["config"] == chosen["config"]) & (tests["model"] == chosen["model"])].iloc[
        0
    ]
    st.markdown(
        "**Objective.** Classify six physical activities from a waist-worn accelerometer and "
        "gyroscope, and find out which measurements make that possible for people the model has "
        "never seen."
    )
    people = len(data["participants_train"]) + len(data["participants_test"])
    tiles = [
        ("Participants", f"{people}"),
        ("Windows (2.56 s)", f"{data['windows']:,}"),
        ("Held-out accuracy", f"{final['accuracy']:.1%}"),
        ("Held-out balanced accuracy", f"{final['balanced_accuracy']:.1%}"),
        ("Held-out macro F1", f"{final['macro_f1']:.3f}"),
    ]
    for column, (label, value) in zip(st.columns(len(tiles)), tiles, strict=True):
        column.metric(label, value)
    st.caption(
        f"Final model: {chosen['label'].lower()} on feature set {CONFIGS[chosen['config']]}, "
        f"chosen by cross-validation on {len(data['participants_train'])} training participants. "
        f"Held-out results come from {len(data['participants_test'])} other participants; 95% "
        f"interval for accuracy {final['accuracy_ci_low']:.1%} to {final['accuracy_ci_high']:.1%}, "
        "from resampling participants."
    )
    left, right = st.columns(2)
    left.markdown(
        "**Research questions**\n"
        "1. How accurately can waist-worn motion sensors classify activity, and which features "
        "matter most?\n"
        "2. Which activities are hardest to tell apart?\n"
        "3. How do the accelerometer and gyroscope compare, and does combining them help?\n"
        "4. Can a small set of features do as well?\n"
        "5. How well do the models work for unseen people?\n"
        "6. Can the signals separate sedentary postures from other activity?"
    )
    counts = table("class_counts.csv")
    figure = go.Figure()
    for name, label, color in (("train", "Training", NAVY), ("test", "Held-out test", TEAL)):
        figure.add_bar(x=counts["activity"], y=counts[name], name=label, marker_color=color)
    figure.update_layout(barmode="stack")
    right.markdown("**Activities**")
    right.plotly_chart(style(figure, "", "Windows", 300))
    st.markdown(
        "**Sensors.** A Samsung Galaxy S II on the waist recorded triaxial acceleration (g) and "
        "triaxial angular velocity (rad/s) at 50 Hz. Data: UCI Human Activity Recognition Using "
        "Smartphones, [doi:10.24432/C54S4K](https://doi.org/10.24432/C54S4K)."
    )


def explorer_tab() -> None:
    if needs_data():
        return
    source = st.radio(
        "Recordings", ["Training participants", "Held-out test participants"], horizontal=True
    )
    data = partition("train" if source.startswith("Training") else "test")
    row = pick_window(data, "explorer")
    if row is None:
        return
    left, right = st.columns(2)
    sensor, unit = SENSORS[left.selectbox("Signal", SENSORS)]
    choices = ["X", "Y", "Z", "Magnitude"]
    shown = right.multiselect("Show", choices, default=choices)
    window = data.signals[row]
    st.plotly_chart(waveform_plot(window, sensor, unit, shown))

    figure = go.Figure()
    for i, (axis, color) in enumerate(AXIS_COLORS.items()):
        if axis.upper() in shown:
            frequencies, density = power_spectrum(sensor_axes(window, sensor)[i])
            figure.add_scatter(
                x=frequencies[1:], y=density[1:], name=axis.upper(), line_color=color
            )
    if "Magnitude" in shown:
        frequencies, density = power_spectrum(sensor_magnitude(window, sensor))
        figure.add_scatter(
            x=frequencies[1:], y=density[1:], name="Magnitude",
            line={"color": SLATE, "dash": "dot"},
        )  # fmt: skip
    figure.update_traces(mode="lines", hovertemplate="%{y:.2e}")
    figure.update_layout(hovermode="x unified")
    squared = "g²/Hz" if sensor != "gyro" else "(rad/s)²/Hz"
    st.plotly_chart(style(figure, "Frequency (Hz)", f"PSD ({squared})", 300))
    st.caption(
        "PSD is power spectral density. The mean is removed before it is computed. A 2.56 s "
        "window gives bins 0.39 Hz apart, so nearby walking cadences cannot be separated. The "
        "dataset authors had already removed content above 20 Hz."
    )


def prediction_tab() -> None:
    if needs_data():
        return
    pipeline = final_pipeline()
    if pipeline is None:
        st.info("No trained model found. Run `python scripts/train_models.py`, then reload.")
        return
    source = st.radio(
        "Choose a window from",
        ["Held-out test participants (never used in training)", "Training participants"],
        horizontal=True,
    )
    held_out = source.startswith("Held-out")
    data = partition("test" if held_out else "train")
    row = pick_window(data, "prediction")
    if row is None:
        return
    if not held_out:
        st.warning("The model was fitted on this window, so a correct answer here proves little.")
    window = data.signals[row : row + 1]
    own_features = extract_features(window)
    supplied = record("final_model.json")["config"] == "supplied"
    inputs = data.features.iloc[[row]] if supplied else own_features
    predicted, actual = int(pipeline.predict(inputs)[0]), int(data.labels[row])
    left, middle, right = st.columns(3)
    left.metric("Predicted", ACTIVITIES[predicted])
    middle.metric("Actual", ACTIVITIES[actual])
    right.metric("Result", "Correct" if predicted == actual else "Incorrect")

    left, right = st.columns(2)
    if hasattr(pipeline, "predict_proba"):
        scores, title = pipeline.predict_proba(inputs)[0], "Model probability"
        left.markdown("**Class probabilities**")
        right_note = "Probabilities come straight from the model and were not calibrated."
    else:
        scores, title = pipeline.decision_function(inputs)[0], "Decision score (not a probability)"
        left.markdown("**Class scores**")
        right_note = "This model gives scores that rank the activities. They are not probabilities."
    figure = go.Figure(
        go.Bar(
            x=scores, y=ACTIVITY_NAMES, orientation="h",
            hovertemplate="%{y}: %{x:.3f}<extra></extra>",
            marker_color=[NAVY if c == predicted else "#B8C2CE" for c in ACTIVITIES],
        )
    )  # fmt: skip
    figure.update_yaxes(autorange="reversed")
    left.plotly_chart(style(figure, title, "", 300))
    left.caption(right_note)
    right.markdown("**Selected feature values**")
    right.dataframe(
        pd.DataFrame(
            {
                "Feature": KEY_FEATURES,
                "Value": own_features[KEY_FEATURES].iloc[0].round(3).to_numpy(),
                "Unit": [FEATURE_UNITS[name] for name in KEY_FEATURES],
            }
        ),
        hide_index=True,
    )
    right.caption("Computed by this project from the window's signals, in physical units.")
    every = ["X", "Y", "Z", "Magnitude"]
    left, right = st.columns(2)
    left.plotly_chart(waveform_plot(window[0], "total_acc", "Acceleration (g)", every))
    right.plotly_chart(waveform_plot(window[0], "gyro", "Angular velocity (rad/s)", every))
    st.caption(
        "File upload is left out on purpose. The model expects signals filtered, gravity-separated "
        f"and windowed exactly as in this dataset ({len(CHANNELS)} channels, {WINDOW_LENGTH} "
        "samples at 50 Hz, phone on the waist). Other recordings would give answers that look "
        "valid but are not."
    )


def comparison_tab() -> None:
    cv, test = table("cv_models.csv"), table("test_models.csv")
    merged = cv.merge(test, on=["config", "model"])
    st.subheader("Six classifiers, two feature sets")
    shown = pd.DataFrame(
        {
            "Features": merged["config"].map(CONFIGS),
            "Model": merged["model"].map(lambda m: MODELS[m].label),
            "CV accuracy": merged["accuracy_mean"],
            "CV macro F1": merged["macro_f1_mean"],
            "CV macro F1 SD": merged["macro_f1_std"],
            "Test accuracy": merged["accuracy"],
            "Test balanced accuracy": merged["balanced_accuracy"],
            "Test macro F1": merged["macro_f1"],
        }
    ).sort_values("CV macro F1", ascending=False)
    st.dataframe(
        shown, hide_index=True,
        column_config={c: st.column_config.NumberColumn(format="%.3f") for c in shown.columns[2:]},
    )  # fmt: skip
    st.caption(
        "CV is five-fold cross-validation that keeps each training participant in one fold. The "
        "model was chosen on CV macro F1; test columns were computed afterwards."
    )
    figure = go.Figure()
    for config, label in CONFIGS.items():
        part = cv[(cv["config"] == config) & (cv["model"] != "dummy")]
        figure.add_scatter(
            x=part["macro_f1_mean"], y=[MODELS[m].label for m in part["model"]], name=label,
            mode="markers", marker={"color": CONFIG_COLORS[config], "size": 11},
            error_x={"array": part["macro_f1_std"], "thickness": 1.5},
            hovertemplate="%{y}: %{x:.3f}",
        )  # fmt: skip
    st.plotly_chart(style(figure, "Cross-validated macro F1 (mean ± SD across folds)", "", 330))

    st.subheader("Final model on held-out participants")
    left, right = st.columns([3, 2])
    left.plotly_chart(confusion_plot(table("test_confusion.csv").set_index("true activity")))
    right.dataframe(
        table("test_per_class.csv"), hide_index=True,
        column_config={
            c: st.column_config.NumberColumn(c.capitalize(), format="%.3f")
            for c in ("precision", "recall", "f1")
        },
    )  # fmt: skip
    people = table("test_participants.csv").sort_values("accuracy")
    figure = go.Figure(
        go.Bar(
            x=[f"P{p}" for p in people["participant"]], y=people["accuracy"], marker_color=NAVY,
            customdata=people[["errors", "windows"]],
            hovertemplate="%{x}: %{y:.1%}<br>%{customdata[0]} errors in %{customdata[1]} windows"
            "<extra></extra>",
        )
    )  # fmt: skip
    figure.update_yaxes(tickformat=".0%", range=[0, 1])
    st.markdown("**Accuracy for each held-out participant**")
    st.plotly_chart(style(figure, "Participant", "Accuracy", 300))


@st.cache_data
def shap_sample() -> dict[str, np.ndarray]:
    with np.load(RESULTS_DIR / "shap_sample.npz", allow_pickle=False) as data:
        return dict(data)


def explain_tab() -> None:
    st.caption(
        "These methods describe what the models rely on. They do not show that a feature causes "
        "an activity, and correlated features share or hide each other's importance."
    )
    st.subheader("Permutation importance (final model)")
    left, right = st.columns(2)
    single = table("permutation_importance.csv").head(15)
    left.markdown("**One feature shuffled at a time**")
    left.plotly_chart(
        horizontal_bars(
            single["feature"], single["importance_mean"], single["importance_std"],
            "Drop in held-out macro F1",
        )
    )  # fmt: skip
    families = table("permutation_importance_families.csv")
    config = right.selectbox("Whole signals shuffled together", CONFIGS, format_func=CONFIGS.get)
    part = families[families["config"] == config]
    right.plotly_chart(
        horizontal_bars(
            part["family"], part["importance_mean"], part["importance_std"],
            "Drop in held-out macro F1", 380,
        )
    )  # fmt: skip

    sample = shap_sample()
    st.subheader(f"SHAP values ({MODELS[str(sample['model'])].label.lower()}, feature set B)")
    importance = table("shap_importance.csv")
    activity = st.selectbox("Explain", ["All activities", *ACTIVITY_NAMES])
    column = "mean_over_classes" if activity == "All activities" else activity
    top = importance.sort_values(column, ascending=False).head(15)
    st.plotly_chart(horizontal_bars(top["feature"], top[column], None, "Mean |SHAP value|"))

    st.markdown("**One prediction explained**")
    left, right = st.columns(2)
    code = left.selectbox("Actual activity", ACTIVITIES, format_func=ACTIVITIES.get)
    wrong = right.toggle("Only windows the model got wrong")
    mask = sample["actual"] == code
    if wrong:
        mask &= sample["actual"] != sample["predicted"]
    rows = np.flatnonzero(mask)
    if not len(rows):
        st.info("The explained sample has no errors for this activity.")
    else:
        index = st.selectbox(
            "Held-out window", rows, format_func=lambda i: f"Test window {sample['window'][i]}"
        )
        predicted = int(sample["predicted"][index])
        values = sample["values"][index, :, predicted - 1]
        order = np.abs(values).argsort()[::-1][:12]
        figure = go.Figure(
            go.Bar(
                x=values[order], orientation="h",
                y=[f"{sample['features'][i]} = {sample['inputs'][index, i]:.3g}" for i in order],
                marker_color=[NAVY if v > 0 else BURGUNDY for v in values[order]],
                hovertemplate="%{y}<br>SHAP %{x:.3f}<extra></extra>",
            )
        )  # fmt: skip
        figure.update_yaxes(autorange="reversed")
        st.markdown(f"Predicted: **{ACTIVITIES[predicted]}**. Actual: **{ACTIVITIES[code]}**.")
        st.plotly_chart(style(figure, f"SHAP value for {ACTIVITIES[predicted].lower()}", ""))
        st.caption("Bars to the right support the prediction; bars to the left oppose it.")
    st.subheader("What the features mean physically")
    st.markdown(
        "- **`total_acc_*` levels (posture).** At rest the accelerometer measures gravity, so the "
        "mean on each axis shows how the phone, and so the trunk, is tilted. Lying down moves "
        "gravity off the x axis.\n"
        "- **`body_acc_*` spread and energy (movement intensity).** Foot strikes and trunk motion "
        "raise these when walking, most of all when going downstairs.\n"
        "- **`gyro_*` (trunk rotation).** Rotation differs between level walking and stairs. When "
        "still, people sway more standing than sitting, and the gyroscope picks that up.\n"
        "- **Frequency features (rhythm).** Repeated steps put power at the step rate and its "
        "multiples."
    )


def sensors_tab() -> None:
    st.subheader("Accelerometer, gyroscope or both")
    results = table("test_modalities.csv")
    figure = go.Figure()
    metric = st.radio(
        "Metric", ["macro_f1", "accuracy"], horizontal=True,
        format_func={"macro_f1": "Macro F1", "accuracy": "Accuracy"}.get,
    )  # fmt: skip
    for config, label in CONFIGS.items():
        part = results[results["config"] == config]
        figure.add_bar(
            x=part["modality"].map(MODALITIES), y=part[metric], name=label,
            marker_color=CONFIG_COLORS[config], hovertemplate="%{y:.3f}",
            error_y={
                "array": part[f"{metric}_ci_high"] - part[metric],
                "arrayminus": part[metric] - part[f"{metric}_ci_low"],
                "color": SLATE,
            },
        )  # fmt: skip
    figure.update_yaxes(range=[0, 1])
    st.plotly_chart(style(figure, "", "Score on held-out participants"))
    st.caption("Error bars are 95% intervals from resampling the nine held-out participants.")
    gains = table("test_modality_differences.csv")
    gains["config"] = gains["config"].map(CONFIGS)
    gains["metric"] = gains["metric"].map({"accuracy": "Accuracy", "macro_f1": "Macro F1"})
    gains = gains[["config", "comparison", "metric", "estimate", "ci_low", "ci_high"]]
    gains.columns = ["Features", "Comparison", "Metric", "Difference", "95% low", "95% high"]
    st.dataframe(
        gains,
        hide_index=True,
        column_config={
            c: st.column_config.NumberColumn(format="%.3f")
            for c in ("Difference", "95% low", "95% high")
        },
    )
    left, right = st.columns(2)
    config = left.selectbox("Features", CONFIGS, format_func=CONFIGS.get, key="sensor_config")
    modality = right.selectbox("Sensor", MODALITIES, format_func=MODALITIES.get)
    matrices = table("test_modality_confusions.csv")
    chosen = matrices[(matrices["config"] == config) & (matrices["modality"] == modality)]
    st.plotly_chart(confusion_plot(chosen.set_index("true activity")[ACTIVITY_NAMES]))

    st.subheader("How many features are needed?")
    counts = table("cv_feature_counts.csv")
    config = st.radio("Feature set", CONFIGS, format_func=CONFIGS.get, horizontal=True)
    figure = go.Figure()
    for (method, label), color in zip(METHODS.items(), (NAVY, TEAL, BURGUNDY), strict=True):
        part = counts[(counts["config"] == config) & (counts["method"] == method)].sort_values("k")
        figure.add_scatter(
            x=part["k"], y=part["macro_f1_mean"], name=label, line_color=color,
            error_y={"array": part["macro_f1_std"], "thickness": 1}, mode="lines+markers",
            hovertemplate="%{x} dimensions: %{y:.3f}",
        )  # fmt: skip
    figure.update_xaxes(type="log", tickvals=sorted(counts["k"].unique()))
    st.plotly_chart(style(figure, "Dimensions kept (log scale)", "Cross-validated macro F1"))
    st.caption("Logistic regression, training participants only. Selection is refitted per fold.")

    if dataset_available():
        st.subheader("Feature distributions")
        name = st.selectbox("Feature", table("shap_importance.csv")["feature"].head(20))
        data = partition("train")
        values = training_features()[name]
        figure = go.Figure()
        for code, activity in ACTIVITIES.items():
            figure.add_box(
                x=values[data.labels == code], name=activity, boxpoints=False,
                marker_color=NAVY if code <= 3 else TEAL,
            )  # fmt: skip
        figure.update_layout(showlegend=False)
        figure.update_yaxes(autorange="reversed")
        st.plotly_chart(style(figure, f"{name} (training participants)", "", 380))


@st.cache_data(show_spinner="Extracting features")
def training_features() -> pd.DataFrame:
    return extract_features(partition("train").signals)


def sedentary_tab() -> None:
    result = record("test_sedentary.json")
    st.markdown(
        "**Sedentary-posture proxy:** sitting and lying down against standing and walking. "
        "Sedentary behavior is formally *waking* behavior at 1.5 METs or less while sitting, "
        "reclining or lying. This dataset has posture labels but no energy expenditure, so these "
        "results do not measure sedentary behavior itself. Standing counts as non-sedentary, "
        "which does not make it moderate or vigorous activity."
    )
    tiles = {
        "Accuracy": "accuracy",
        "Balanced accuracy": "balanced_accuracy",
        "Precision": "precision",
        "Sensitivity (recall)": "sensitivity_recall",
        "Specificity": "specificity",
        "F1": "f1",
        "ROC AUC": "roc_auc",
    }
    for column, (label, key) in zip(st.columns(len(tiles)), tiles.items(), strict=True):
        column.metric(label, f"{result[key]:.3f}")
    st.caption(
        f"{MODELS[result['model']].label}, feature set {CONFIGS[result['config']]}, "
        "held-out participants."
    )
    names = ["Not sedentary", "Sedentary posture"]
    matrix = pd.DataFrame(
        [
            [result["true_negative"], result["false_positive"]],
            [result["false_negative"], result["true_positive"]],
        ],
        index=names,
        columns=names,
    )
    roc, pr = table("sedentary_roc.csv"), table("sedentary_pr.csv")
    one, two, three = st.columns(3)
    one.markdown("**Confusion matrix**")
    one.plotly_chart(confusion_plot(matrix, 340))
    figure = go.Figure()
    figure.add_scatter(x=roc["fpr"], y=roc["tpr"], name="Model", line_color=NAVY)
    figure.add_scatter(x=[0, 1], y=[0, 1], name="Chance", line={"color": SLATE, "dash": "dash"})
    two.markdown("**ROC curve**")
    two.plotly_chart(
        style(figure, "False positive rate", "True positive rate"),
        config={"displayModeBar": False},
    )
    positives = result["true_positive"] + result["false_negative"]
    share = positives / matrix.to_numpy().sum()
    figure = go.Figure()
    figure.add_scatter(x=pr["recall"], y=pr["precision"], name="Model", line_color=NAVY)
    figure.add_scatter(
        x=[0, 1], y=[share, share], name="Chance", line={"color": SLATE, "dash": "dash"}
    )
    figure.update_yaxes(range=[0, 1.03])
    three.markdown("**Precision-recall curve**")
    three.plotly_chart(style(figure, "Recall", "Precision"), config={"displayModeBar": False})
    st.markdown("**Where the errors come from**")
    detail = table("sedentary_by_activity.csv")
    detail["Share"] = detail["called_sedentary"] / detail["windows"]
    detail = detail.rename(
        columns={
            "activity": "Actual activity",
            "called_sedentary": "Called sedentary",
            "windows": "Windows",
        }
    )
    st.dataframe(
        detail, hide_index=True,
        column_config={"Share": st.column_config.NumberColumn(format="percent")},
    )  # fmt: skip
    st.markdown(
        "**Where this could be useful, after validation in the target setting:** sedentary "
        "behavior research, activity monitoring, rehabilitation progress, sit-stand patterns at "
        "work, and remote monitoring. Each would need testing on free-living data with a "
        "reference such as a thigh-worn posture sensor or measured energy expenditure."
    )


def methods_tab() -> None:
    data = record("dataset_summary.json")
    st.markdown(
        f"""
**Data.** {data["windows"]:,} windows from 30 adults aged 19 to 48. The authors removed noise with a
median filter and a third-order 20 Hz low-pass Butterworth filter, separated gravity with a 0.3 Hz
low-pass filter, and cut the recordings into 128-sample windows overlapping by 50%. This project
does not repeat those steps.

**Features.** Set A is the 561 supplied features, scaled to [-1, 1] by the authors. Set B is 252
features computed here from the windows, in physical units.

**Known issue with set A.** {data["supplied_feature_limits_reached_only_by_test_participants"]} of
the scaling limits in set A are reached only by test participants, so the authors scaled training
and test data together. The effect is probably small, but it cannot be undone. Set B is not
affected.

**Models.** Dummy baseline, logistic regression, k-nearest neighbors, random forest, support vector
machine and gradient boosting. Imputation, scaling and feature selection sit inside each pipeline.

**Validation.** Training and test sets share no participants. Tuning and selection use five folds
that keep each training participant whole. The test set is used once, after selection. Neighboring
windows share half their samples, so a random split would place near-copies on both sides.

**Metrics.** Macro F1 averages the six activities equally. Intervals come from resampling
participants, because windows from one person are not independent.

**Explanations.** Permutation importance measures the score lost when a feature is shuffled. SHAP
splits one prediction into contributions from each feature. Neither shows causation.

**Limitations**
- Thirty adults, six scripted activities, one phone model, worn at the waist.
- Results may not carry over to wrist devices, free-living behavior, older adults or patients.
- Nine test participants give wide uncertainty about new people.
- High accuracy here does not show clinical usefulness. Nothing was run on wearable hardware.

**References**
- Anguita D, et al. A public domain dataset for human activity recognition using smartphones.
  ESANN 2013.
- Reyes-Ortiz J, et al. [doi:10.24432/C54S4K](https://doi.org/10.24432/C54S4K)
- Bulling A, et al. 2014. [doi:10.1145/2499621](https://doi.org/10.1145/2499621)
- Lundberg SM, et al. 2020. [doi:10.1038/s42256-019-0138-9](https://doi.org/10.1038/s42256-019-0138-9)
- Tremblay MS, et al. 2017. [doi:10.1186/s12966-017-0525-8](https://doi.org/10.1186/s12966-017-0525-8)
"""
    )


TABS = {
    "Overview": overview_tab,
    "Sensor explorer": explorer_tab,
    "Activity prediction": prediction_tab,
    "Model comparison": comparison_tab,
    "Explainable AI": explain_tab,
    "Sensors and features": sensors_tab,
    "Sedentary behavior": sedentary_tab,
    "Methods and limitations": methods_tab,
}


def main() -> None:
    st.set_page_config(page_title="Wearable Activity Recognition", layout="wide")
    st.title("Wearable Activity Recognition")
    st.caption(
        "Biomedical signal processing and machine learning for human physical activity "
        "classification. For education and research. Not for clinical use."
    )
    for tab, draw in zip(st.tabs(list(TABS)), TABS.values(), strict=True):
        with tab:
            draw()


main()
