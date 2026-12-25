import joblib
import numpy as np
import pandas as pd
import pytest

from src.data_loading import ACTIVITY, CASE_ID, load_config
from src.features import build_feature_table
from src.models import (
    build_mean_per_last_activity_predictor,
    build_mean_predictor,
    build_random_forest_regressor,
    build_ridge_regressor,
    load_model,
    save_model,
)
from src.prefixes import EVENTS, REMAINING_TIME, extract_prefixes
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


def test_mean_per_last_activity_predictor():
    train = pd.DataFrame({
        EVENTS: [
            [{ACTIVITY: "A"}], # no need to include other parts of events list
            [{ACTIVITY: "A"}, {ACTIVITY: "B"}], # last activity is B
            [{ACTIVITY: "B"}, {ACTIVITY: "A"}],
            [{ACTIVITY: "B"}, {ACTIVITY: "B"}],
            [{ACTIVITY: "B"}, {ACTIVITY: "A"}],
        ],
        REMAINING_TIME: [10, 30, 20, 50, 30],
    })
    # mean for B is 40, for a is 20, global mean is 28
    model = build_mean_per_last_activity_predictor()
    model.fit(train[[EVENTS]], train[REMAINING_TIME])

    new = pd.DataFrame({
        EVENTS: [
            [{ACTIVITY: "B"}, {ACTIVITY: "A"}],
            [{ACTIVITY: "A"}, {ACTIVITY: "B"}], # last activity is B
            [{ACTIVITY: "A"}, {ACTIVITY: "C"}],
        ],
    })
    # A: mean(10, 20, 30); B: mean(30, 50); unseen C: global mean.
    np.testing.assert_allclose(model.predict(new), [20, 40, 28])


def test_mean_per_last_activity_predictor_on_synthetic_log(synthetic_log):
    parts, _ = split_prefixes(synthetic_log, extract_prefixes(synthetic_log))
    train = parts["train"]
    model = build_mean_per_last_activity_predictor()
    model.fit(train[[EVENTS]], train[REMAINING_TIME])

    assert parts["validation"][EVENTS].iloc[-1][-1][ACTIVITY] == "Approve"
    np.testing.assert_allclose(model.predict(parts["validation"][[EVENTS]]), [60, 36, 48])
    np.testing.assert_allclose(model.predict(parts["test"][[EVENTS]]), [60, 36])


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

@pytest.mark.parametrize(
    "content",
    [b"", b"not a model file", b"case,activity\nc1,open\n", b"name: helpdesk\n"],
    ids=["empty", "text", "csv", "yaml"],
)
def test_load_model_rejects_a_file_that_is_not_a_model(tmp_path, content):
    path = tmp_path / "wrong.joblib"
    path.write_bytes(content)

    with pytest.raises(ValueError, match="is not a model file"):
        load_model(path)


@pytest.mark.parametrize(
    "content",
    [
        [1, 2, 3],
        {"model": None, "config": None},
        {"model": None, "config": {}},
        {"model": build_mean_predictor(), "config": None},
    ],
    ids=["list", "empty-values", "no-model", "no-config"],
)
def test_load_model_rejects_a_joblib_file_that_is_not_an_artifact(tmp_path, content):
    path = tmp_path / "other.joblib"
    joblib.dump(content, path)

    with pytest.raises(ValueError, match="is not a model file"):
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

@pytest.fixture
def forest_params():
    settings = load_config("config/pipeline.yaml")
    return {
        **settings["random_forest"],
        "random_state": settings["seed"],
        "categorical_attributes": ["customer"],
    }


@pytest.fixture
def forest_data(synthetic_log):
    parts, _ = split_prefixes(synthetic_log, extract_prefixes(synthetic_log))
    features = {
        name: build_feature_table(part, static_attributes=["customer"])
        for name, part in parts.items()
    }
    return features, parts["train"][REMAINING_TIME]


def test_random_forest_predicts_on_held_out_prefixes(forest_params, forest_data):
    features, target = forest_data
    model = build_random_forest_regressor(**forest_params)
    model.fit(features["train"], target)

    for name in ("validation", "test"):
        predictions = model.predict(features[name])
        assert predictions.shape == (len(features[name]),)
        assert np.isfinite(predictions).all()
        assert np.all((target.min() <= predictions) & (predictions <= target.max()))


def test_random_forest_uses_configured_parameters(forest_params):
    # Non-default values catch parameters silently ignored by the builder.
    for overrides in ({}, {"n_estimators": 7, "max_depth": 3, "min_samples_split": 5,
                               "min_samples_leaf": 2, "max_features": "sqrt", "random_state": 19}):
        params = {**forest_params, **overrides}
        model = build_random_forest_regressor(**params)
        actual = model.named_steps["regressor"].get_params()
        for key, value in params.items():
            if key != "categorical_attributes":
                assert actual[key] == value


def test_random_forest_is_reproducible(forest_params, forest_data):
    features, target = forest_data
    first = build_random_forest_regressor(**forest_params)
    second = build_random_forest_regressor(**forest_params)
    first.fit(features["train"], target)
    second.fit(features["train"], target)

    for name in ("validation", "test"):
        np.testing.assert_array_equal(first.predict(features[name]), second.predict(features[name]))


def test_random_forest_handles_unseen_activities(forest_params, forest_data):
    features, target = forest_data
    model = build_random_forest_regressor(**forest_params)
    model.fit(features["train"], target)
    prep = model.named_steps["preprocess"]
    names = prep.get_feature_names_out().copy()

    new = features["validation"].iloc[:1].copy()
    new["last_activity"] = "Escalate"
    new["activity_counts"] = [{"Escalate": 1}]
    assert "count__Escalate" not in names
    assert "category__last_activity_Escalate" not in names
    assert np.isfinite(model.predict(new)).all()
    np.testing.assert_array_equal(prep.get_feature_names_out(), names)

def test_random_forest_round_trip_with_encoding(tmp_path, synthetic_log):
    parts, _ = split_prefixes(synthetic_log, extract_prefixes(synthetic_log))
    train = build_feature_table(parts["train"], static_attributes=["customer"])
    val = build_feature_table(parts["validation"], static_attributes=["customer"])
    params = {"n_estimators": 5, "max_depth": 3, "min_samples_split": 2,
                  "min_samples_leaf": 1, "max_features": 1.0, "random_state": 42}
    model = build_random_forest_regressor(**params, categorical_attributes=["customer"])
    model.fit(train, parts["train"][REMAINING_TIME])
    path = tmp_path / "forest.joblib"
    save_model(model, {"hyperparameters": params}, path)
    restored = load_model(path)["model"]
    np.testing.assert_allclose(restored.predict(val), model.predict(val))
    before = model.named_steps["preprocess"]
    after = restored.named_steps["preprocess"]
    np.testing.assert_array_equal(before.get_feature_names_out(), after.get_feature_names_out())

    def dense(matrix):
        return matrix.toarray() if hasattr(matrix, "toarray") else matrix

    np.testing.assert_allclose(dense(before.transform(val)), dense(after.transform(val)))


def test_mean_per_last_activity_round_trip(tmp_path):
    params = {"activity_col": "last_activity"}
    model = build_mean_per_last_activity_predictor(**params)
    model.fit(pd.DataFrame({"last_activity": ["A", "A", "B"]}), [2, 4, 12])
    cases = pd.DataFrame({"last_activity": ["A", "B", "unseen"]})
    before = model.predict(cases)
    np.testing.assert_allclose(before, [3, 12, 6])
    path = tmp_path / "mean_per_last_activity.joblib"
    save_model(model, {"hyperparameters": params}, path)
    artifact = load_model(path)
    assert artifact["config"]["hyperparameters"] == params
    np.testing.assert_allclose(artifact["model"].predict(cases), before)
