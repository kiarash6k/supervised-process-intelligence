"""Tests for training metrics and validation-based hyperparameter selection."""

import json

import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.dummy import DummyRegressor

from src.data_loading import CASE_ID, load_config
from src.features import build_feature_table, load_feature_table, save_feature_table
from src.models import build_random_forest_regressor, build_ridge_regressor
from src.prefixes import REMAINING_TIME, extract_prefixes
from src.split import split_prefixes
from src.tuning import run_search, search_hyperparameters

DATASET = "tests/data/synthetic.yaml"

def constant_search(metric, values):
    # Validation targets have median 0 and mean 3.
    return search_hyperparameters(
        DummyRegressor, {"strategy": "constant"}, {"constant": values},
        pd.DataFrame({"x": [1, 2]}), pd.Series([4, 5]),
        pd.DataFrame({"x": [3, 4, 5]}), pd.Series([0, 0, 9]),
        metric=metric, time_unit="days",
    )


@pytest.mark.parametrize("metric, winner", [("mae", 0), ("rmse", 3)])
def test_selection_metric(metric, winner):
    best, rows = constant_search(metric, [3, 0])
    assert best == {"constant": winner}
    scores = rows.set_index("constant")
    assert scores.loc[0, "mae_days"] == pytest.approx(3)
    assert scores.loc[3, "mae_days"] == pytest.approx(4)
    assert scores.loc[0, "rmse_days"] == pytest.approx(np.sqrt(27))
    assert scores.loc[3, "rmse_days"] == pytest.approx(np.sqrt(18))


def test_training_errors_for_each_candidate():
    _, rows = constant_search("mae", [0, 3])
    scores = rows.set_index("constant")
    # Training targets are 4 and 5.
    assert scores.loc[0, "train_mae_days"] == pytest.approx(4.5)
    assert scores.loc[0, "train_rmse_days"] == pytest.approx(np.sqrt(20.5))
    assert scores.loc[3, "train_mae_days"] == pytest.approx(1.5)
    assert scores.loc[3, "train_rmse_days"] == pytest.approx(np.sqrt(2.5))


@pytest.mark.parametrize("metric", ["mae", "rmse"])
def test_training_errors_do_not_determine_winner(metric):
    # Predicting 5 fits training targets better, but 3 wins on both validation metrics.
    best, rows = constant_search(metric, [5, 3])
    scores = rows.set_index("constant")
    assert scores[f"train_{metric}_days"].idxmin() == 5
    assert scores[f"{metric}_days"].idxmin() == 3
    assert best == {"constant": 3}


def test_each_candidate_is_fitted_once(monkeypatch):
    original_fit = DummyRegressor.fit
    fitted = []

    def counted_fit(self, *args, **kwargs):
        fitted.append(self.constant)
        return original_fit(self, *args, **kwargs)

    monkeypatch.setattr(DummyRegressor, "fit", counted_fit)
    constant_search("mae", [0, 3, 5])
    assert sorted(fitted) == [0, 3, 5]


def test_tie_keeps_first_candidate():
    # Clipping makes both predictions zero.
    best, rows = constant_search("mae", [-2, 0])
    assert best == {"constant": -2}
    np.testing.assert_allclose(rows["mae_days"], [3, 3])
    np.testing.assert_allclose(rows["train_mae_days"], [4.5, 4.5])
    np.testing.assert_allclose(rows["train_rmse_days"], np.sqrt(20.5))


def test_unsupported_metric():
    with pytest.raises(ValueError, match="Unsupported selection metric"):
        constant_search("accuracy", [0])


@pytest.fixture
def search_files(tmp_path, synthetic_log):
    settings = load_config("config/pipeline.yaml")
    settings["seed"] = 19
    settings["time_unit"] = "hours"
    settings["random_forest"]["min_samples_split"] = 3
    settings["grid_search"] = {
        "metric": "mae",
        "ridge": {"alpha": [0.25, 7.5]},
        "random_forest": {"n_estimators": [3, 7], "max_depth": [None, 2]},
    }
    path = tmp_path / "settings.yaml"
    path.write_text(yaml.safe_dump(settings), encoding="utf-8")
    parts, _ = split_prefixes(synthetic_log, extract_prefixes(synthetic_log))
    for name in ("train", "validation"):
        part = parts[name]
        features = build_feature_table(
            part, static_attributes=["customer"],
            reassignment_field=settings["features"]["reassignment_field"],
        )
        save_feature_table(features, part, tmp_path / f"features_synthetic_{name}.csv")
    return DATASET, path, tmp_path


def test_configured_grid_and_winners(search_files):
    best, rows = run_search(*search_files)
    assert rows["model"].value_counts().to_dict() == {"ridge": 2, "random_forest": 4}
    ridge = rows[rows.model == "ridge"]
    forest = rows[rows.model == "random_forest"]
    assert sorted(ridge.alpha) == [0.25, 7.5]
    assert set(zip(forest.n_estimators, forest.max_depth.fillna(-1))) == {
        (3, -1), (3, 2), (7, -1), (7, 2)
    }
    assert np.isfinite(rows[["mae_hours", "rmse_hours"]]).all().all()
    assert best["ridge"]["alpha"] == ridge.loc[ridge.mae_hours.idxmin(), "alpha"]
    winner = forest.loc[forest.mae_hours.idxmin()]
    params = best["random_forest"]
    assert params["n_estimators"] == winner.n_estimators
    assert params["max_depth"] == (None if pd.isna(winner.max_depth) else winner.max_depth)
    assert params["min_samples_split"] == 3


def test_saved_reports(search_files):
    best, rows = run_search(*search_files)
    folder = search_files[2]
    saved = pd.read_csv(folder / "tuning_results_synthetic.csv")
    assert np.isfinite(saved[["train_mae_hours", "train_rmse_hours"]]).all().all()
    pd.testing.assert_frame_equal(saved, rows, check_dtype=False)
    report = json.loads((folder / "best_params_synthetic.json").read_text())
    assert report == {
        "dataset": "synthetic", "selection_metric": "mae",
        "time_unit": "hours", "seed": 19, "best_params": best,
    }


def test_reproducible_search(search_files):
    first, rows = run_search(*search_files)
    second, repeated = run_search(*search_files)
    assert first == second
    pd.testing.assert_frame_equal(rows, repeated)


def test_search_uses_only_train_and_validation(search_files, monkeypatch):
    original_load = load_feature_table
    original_search = search_hyperparameters
    loaded = []
    calls = []

    def guarded_load(path):
        assert path.name in {"features_synthetic_train.csv", "features_synthetic_validation.csv"}
        loaded.append(path.name)
        return original_load(path)

    def checked_search(**kwargs):
        calls.append(kwargs["model_builder"])
        for name in ("train", "validation"):
            source = original_load(search_files[2] / f"features_synthetic_{name}.csv")
            expected = source.drop(columns=[CASE_ID, REMAINING_TIME])
            pd.testing.assert_frame_equal(kwargs[f"X_{name}"], expected)
            pd.testing.assert_series_equal(kwargs[f"y_{name}"], source[REMAINING_TIME])
        if kwargs["model_builder"] is build_random_forest_regressor:
            assert kwargs["base_params"]["random_state"] == 19
        return original_search(**kwargs)

    monkeypatch.setattr("src.tuning.load_feature_table", guarded_load)
    monkeypatch.setattr("src.tuning.search_hyperparameters", checked_search)
    run_search(*search_files)
    assert set(loaded) == {"features_synthetic_train.csv", "features_synthetic_validation.csv"}
    assert set(calls) == {build_ridge_regressor, build_random_forest_regressor}