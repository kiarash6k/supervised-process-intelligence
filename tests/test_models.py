import numpy as np
import pandas as pd
import pytest

from src.data_loading import CASE_ID, load_config
from src.features import build_feature_table
from src.models import (
    build_mean_predictor,
    build_ridge_regressor,
    load_model,
    save_model,
)
from src.prefixes import REMAINING_TIME, extract_prefixes
from src.split import split_prefixes


def test_mean_predictor_weights_each_prefix_equally():
    # Case A contributes two prefixes and case B contributes one.
    train = pd.DataFrame({CASE_ID: ["A", "A", "B"], REMAINING_TIME: [30, 21, 3]})
    model = build_mean_predictor()
    model.fit(train[[CASE_ID]], train[REMAINING_TIME])

    new = pd.DataFrame({CASE_ID: ["C", "D"]})
    np.testing.assert_allclose(model.predict(new), [18, 18])


def test_mean_predictor_uses_only_training_targets(synthetic_log):
    prefixes = extract_prefixes(synthetic_log)
    parts, _ = split_prefixes(synthetic_log, prefixes)
    train = parts["train"]
    model = build_mean_predictor()
    model.fit(train[[CASE_ID]], train[REMAINING_TIME])

    # Training targets in hours: c1 (72, 48), c2 (48, 24).
    for name in ("validation", "test"):
        held_out = parts[name]
        predictions = model.predict(held_out[[CASE_ID]])
        np.testing.assert_allclose(predictions, np.full(len(held_out), 48.0))

@pytest.mark.parametrize("alpha", [1.0, 6.0])
def test_ridge_regularizes_a_single_numeric_feature(synthetic_log, alpha):
    prefixes = extract_prefixes(synthetic_log)
    row = build_feature_table(prefixes.iloc[:1], static_attributes=[])
    train = pd.concat([row, row], ignore_index=True).assign(cost=[10, 30])
    model = build_ridge_regressor(alpha=alpha, numeric_attributes=["cost"])
    model.fit(train, [2, 6])

    # Scaling maps cost to -1 and +1. All other features are constant.
    # The fitted intercept is 4 and the Ridge slope is 4 / (2 + alpha).
    slope = 4 / (2 + alpha)
    np.testing.assert_allclose(model.predict(train), [4 - slope, 4 + slope])


def test_ridge_predicts_on_held_out_prefixes(synthetic_log):
    parts, _ = split_prefixes(synthetic_log, extract_prefixes(synthetic_log))
    alpha = load_config("config/pipeline.yaml")["ridge"]["alpha"]
    model = build_ridge_regressor(alpha=alpha, categorical_attributes=["customer"])
    train = build_feature_table(parts["train"], static_attributes=["customer"])
    model.fit(train, parts["train"][REMAINING_TIME])
    names = model.named_steps["preprocess"].get_feature_names_out().copy()

    for name in ("validation", "test"):
        raw = build_feature_table(parts[name], static_attributes=["customer"])
        predictions = model.predict(raw)
        assert predictions.shape == (len(raw),)
        assert np.isfinite(predictions).all()
    np.testing.assert_array_equal(model.named_steps["preprocess"].get_feature_names_out(), names)

def test_save_model_creates_file_and_directories(tmp_path):
    model = build_mean_predictor()
    model.fit([[1], [2], [3]], [10, 20, 30])

    path = tmp_path / "models" / "helpdesk" / "mean_baseline.joblib"

    save_model(model, {"model_name": "mean_baseline"}, path)

    assert path.is_file()
    assert path.stat().st_size > 0

def test_load_model_preserves_config(tmp_path):
    model = build_mean_predictor()
    model.fit([[1], [2]], [10, 20])

    config = {
        "model_name": "mean_baseline",
        "dataset": "helpdesk",
        "time_unit": "hours",
        "hyperparameters": {"strategy": "mean"},
        "static_attributes": [],
        "include_reassignment": False,
    }

    path = tmp_path / "mean_baseline.joblib"

    save_model(model, config, path)
    loaded = load_model(path)

    assert loaded["config"] == config

def test_mean_baseline_prediction_round_trip(tmp_path):
    train = pd.DataFrame({
        CASE_ID: ["A", "A", "B"],
        REMAINING_TIME: [30, 21, 3],
    })

    new = pd.DataFrame({
        CASE_ID: ["C", "D"],
    })

    model = build_mean_predictor()
    model.fit(train[[CASE_ID]], train[REMAINING_TIME])

    predictions_before = model.predict(new)

    path = tmp_path / "mean_baseline.joblib"
    save_model(model, {"model_name": "mean_baseline"}, path)

    loaded = load_model(path)
    predictions_after = loaded["model"].predict(new)

    np.testing.assert_allclose(predictions_before, predictions_after)
    np.testing.assert_allclose(predictions_after, [18, 18])

def test_ridge_prediction_round_trip(tmp_path, synthetic_log):
    prefixes = extract_prefixes(synthetic_log)
    parts, _ = split_prefixes(synthetic_log, prefixes)

    train = build_feature_table(parts["train"], static_attributes=["customer"])

    validation = build_feature_table(parts["validation"], static_attributes=["customer"])

    model = build_ridge_regressor(alpha=1.0, categorical_attributes=["customer"])

    model.fit(train, parts["train"][REMAINING_TIME])

    predictions_before = model.predict(validation)

    config = {
        "model_name": "ridge",
        "hyperparameters": {"alpha": 1.0},
        "static_attributes": ["customer"],
        "time_unit": "hours",
    }

    path = tmp_path / "ridge.joblib"
    save_model(model, config, path)

    loaded = load_model(path)
    loaded_model = loaded["model"]

    predictions_after = loaded_model.predict(validation)

    np.testing.assert_allclose(predictions_before, predictions_after)
    assert loaded["config"] == config

def test_ridge_preserves_feature_encoding(tmp_path, synthetic_log):
    prefixes = extract_prefixes(synthetic_log)
    parts, _ = split_prefixes(synthetic_log, prefixes)

    train = build_feature_table(parts["train"], static_attributes=["customer"])

    validation = build_feature_table(parts["validation"], static_attributes=["customer"])

    model = build_ridge_regressor(alpha=1.0, categorical_attributes=["customer"])

    model.fit(train, parts["train"][REMAINING_TIME])

    preprocess = model.named_steps["preprocess"]
    names_before = preprocess.get_feature_names_out()
    encoded_before = preprocess.transform(validation)

    path = tmp_path / "ridge.joblib"
    save_model(model, {"model_name": "ridge"}, path)

    loaded_model = load_model(path)["model"]
    loaded_preprocess = loaded_model.named_steps["preprocess"]

    names_after = loaded_preprocess.get_feature_names_out()
    encoded_after = loaded_preprocess.transform(validation)

    np.testing.assert_array_equal(names_before, names_after)

    if hasattr(encoded_before, "toarray"):
        encoded_before = encoded_before.toarray()
        encoded_after = encoded_after.toarray()

    np.testing.assert_allclose(encoded_before, encoded_after)

def test_load_model_missing_file(tmp_path):
    path = tmp_path / "missing.joblib"

    with pytest.raises(FileNotFoundError):
        load_model(path)

def test_save_model_overwrites_existing_artifact(tmp_path):
    path = tmp_path / "mean_baseline.joblib"

    first = build_mean_predictor()
    first.fit([[1], [2]], [10, 20])

    second = build_mean_predictor()
    second.fit([[1], [2]], [30, 50])

    save_model(first, {"version": 1}, path)
    save_model(second, {"version": 2}, path)

    loaded = load_model(path)

    assert loaded["config"] == {"version": 2}
    np.testing.assert_allclose(loaded["model"].predict([[3]]), [40])