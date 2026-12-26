import numpy as np
import pandas as pd
import pytest
from sklearn.svm import SVC

from wearable_har.explainability import (
    family_permutation_importance,
    fast_predictor,
    feature_family,
    shap_array,
    tree_shap,
)
from wearable_har.models import MODELS, build_pipeline
from wearable_har.preprocessing import make_reducer
from wearable_har.sensor_analysis import feature_modality, modality_columns
from wearable_har.training import select_best, smallest_within_one_se, tune


@pytest.mark.parametrize("name", MODELS)
def test_output_dimensions_and_reproducibility(name, synthetic_data):
    X, y, _ = synthetic_data
    first = build_pipeline(name).fit(X, y).predict(X)
    second = build_pipeline(name).fit(X, y).predict(X)
    assert first.shape == y.shape
    assert set(first) <= set(range(1, 7))
    np.testing.assert_array_equal(first, second)


def test_real_models_beat_the_dummy_on_easy_synthetic_data(synthetic_data):
    X, y, groups = synthetic_data
    dummy = tune(X, y, groups, "dummy", n_splits=3).summary()
    logistic = tune(X, y, groups, "logistic", n_splits=3).summary()
    assert dummy["accuracy_mean"] == pytest.approx(1 / 6)
    assert logistic["accuracy_mean"] > 0.9


def test_scaling_is_learned_from_the_fitted_data_only(synthetic_data):
    X, y, _ = synthetic_data
    pipeline = build_pipeline("logistic").fit(X[:100], y[:100])
    kept = pipeline["variance"].get_support()
    np.testing.assert_allclose(pipeline["scale"].mean_, X[:100].mean().to_numpy()[kept])


def test_missing_value_is_filled_with_the_training_median(synthetic_data):
    X, y, _ = synthetic_data
    pipeline = build_pipeline("logistic").fit(X, y)
    damaged = X.iloc[:1].copy()
    damaged["gyro_x_mean"] = np.nan
    filled = pipeline["impute"].transform(damaged)[0, X.columns.get_loc("gyro_x_mean")]
    assert filled == pytest.approx(X["gyro_x_mean"].median())
    assert pipeline.predict(damaged).shape == (1,)


@pytest.mark.parametrize("method", ["anova", "tree", "pca"])
def test_reducers_keep_exactly_k_dimensions(method, synthetic_data):
    X, y, _ = synthetic_data
    pipeline = build_pipeline("logistic", method, 10).fit(X, y)
    assert pipeline["model"].n_features_in_ == 10


def test_invalid_model_settings():
    with pytest.raises(ValueError, match="Model must be"):
        build_pipeline("perceptron")
    with pytest.raises(ValueError, match="both reducer and k"):
        build_pipeline("logistic", reducer="anova")
    with pytest.raises(ValueError, match="Method must be"):
        make_reducer("umap", 5)


def test_selection_rules():
    table = pd.DataFrame(
        {
            "k": [10, 50, 100],
            "macro_f1_mean": [0.80, 0.94, 0.95],
            "macro_f1_std": [0.03, 0.03, 0.03],
            "n_folds": 5,
        }
    )
    assert select_best(table)["k"] == 100
    assert smallest_within_one_se(table) == 50  # floor is 0.95 - 0.03 / sqrt(5) = 0.937


@pytest.mark.parametrize(
    ("name", "modality"),
    [
        ("tBodyAcc-mean()-X", "accelerometer"),
        ("tBodyGyroJerk-std()-Z", "gyroscope"),
        ("angle(tBodyGyroMean,gravityMean)", "both"),
        ("angle(X,gravityMean)", "accelerometer"),
        ("total_acc_x_mean", "accelerometer"),
        ("gyro_mag_rms", "gyroscope"),
    ],
)
def test_feature_modality(name, modality):
    assert feature_modality(name) == modality


def test_modality_columns_do_not_mix_sensors(synthetic_data):
    X, _, _ = synthetic_data
    accelerometer = modality_columns(X.columns, "accelerometer")
    gyroscope = modality_columns(X.columns, "gyroscope")
    assert len(accelerometer) == 168
    assert len(gyroscope) == 84
    assert not set(accelerometer) & set(gyroscope)


def test_shap_output_layouts():
    layers = [np.full((4, 3), c) for c in range(6)]
    assert shap_array(layers, 3, 6).shape == (4, 3, 6)
    assert shap_array(np.zeros((4, 3, 6)), 3, 6).shape == (4, 3, 6)
    with pytest.raises(ValueError, match="Unexpected SHAP"):
        shap_array(np.zeros((4, 3)), 3, 6)


@pytest.mark.parametrize("name", ["random_forest", "gradient_boosting"])
def test_shap_values_add_up_to_the_model_output(name, synthetic_data):
    X, y, _ = synthetic_data
    pipeline = build_pipeline(name).fit(X, y)
    sample = X.iloc[::12]
    values, inputs, base = tree_shap(pipeline, sample)
    model = pipeline["model"]
    data = inputs.to_numpy()
    if name == "random_forest":
        output = model.predict_proba(data)
    else:
        output = model.decision_function(data)
    np.testing.assert_allclose(values.sum(axis=1) + base, output, atol=1e-3)


def test_family_importance_finds_the_informative_signal(synthetic_data):
    X, y, _ = synthetic_data
    assert feature_family("tBodyAccJerk-mean()-X") == "tBodyAccJerk"
    assert feature_family("gyro_mag_rms") == "gyro_mag"
    table = family_permutation_importance(build_pipeline("logistic").fit(X, y), X, y, n_repeats=3)
    assert set(table["family"]) == {
        "total_acc",
        "total_acc_mag",
        "body_acc",
        "body_acc_mag",
        "gyro",
        "gyro_mag",
    }
    assert table["importance_mean"].max() > 0


def test_fast_linear_svm_matches_scikit_learn(synthetic_data):
    X, y, _ = synthetic_data
    noisy = X.to_numpy() + np.random.default_rng(0).normal(0, X.std().to_numpy(), X.shape)
    model = SVC(kernel="linear", C=0.1).fit(noisy[::2], y[::2])
    predicted = model.predict(noisy)
    assert (predicted != y).any()  # hard enough for the votes to disagree sometimes
    np.testing.assert_array_equal(fast_predictor(model)(noisy), predicted)
