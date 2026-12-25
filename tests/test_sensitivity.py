"""Tests for Random Forest seed sensitivity (REQ-F39)."""

import numpy as np
import pandas as pd
import pytest
import yaml

from src import sensitivity
from src.data_loading import CASE_ID, load_config
from src.features import build_feature_table, load_feature_table, save_feature_table
from src.prefixes import REMAINING_TIME, extract_prefixes
from src.split import split_prefixes


@pytest.fixture
def experiment(tmp_path, synthetic_log):
    dataset = load_config("tests/data/synthetic.yaml")
    dataset["hyperparameters"] = {"random_forest": {"n_estimators": 3}}
    config = tmp_path / "dataset.yaml"
    config.write_text(yaml.safe_dump(dataset), encoding="utf-8")
    settings = load_config("config/pipeline.yaml")
    settings["seed"] = 19
    settings["random_forest"]["max_depth"] = 2
    settings_path = tmp_path / "settings.yaml"
    settings_path.write_text(yaml.safe_dump(settings), encoding="utf-8")

    parts, _ = split_prefixes(synthetic_log, extract_prefixes(synthetic_log))
    for name in ("train", "validation"):
        features = build_feature_table(
            parts[name], static_attributes=["customer"],
            reassignment_field=settings["features"]["reassignment_field"],
        )
        save_feature_table(features, parts[name], tmp_path / f"features_synthetic_{name}.csv")
    return config, settings_path, tmp_path


def test_results_and_saved_reports(experiment):
    results, summary = sensitivity.run_sensitivity_analysis(*experiment)
    assert results.seed.tolist() == [19, 0, 1, 7, 64, 100, 2026]
    assert results.dataset.eq("synthetic").all()
    assert results.model.eq("random_forest").all()
    assert results["set"].eq("validation").all()
    assert np.isfinite(results[["mae_hours", "rmse_hours"]]).all().all()
    for name, table in (("results", results), ("summary", summary)):
        saved = pd.read_csv(experiment[2] / f"sensitivity_{name}_synthetic.csv")
        pd.testing.assert_frame_equal(saved, table)


@pytest.mark.parametrize("reference", [42, 0, 1, 7, 64, 100, 2026])
def test_reference_seed_keeps_seven_distinct_runs(experiment, reference):
    _, settings_path, folder = experiment
    settings = load_config(settings_path)
    settings["seed"] = reference
    settings_path.write_text(yaml.safe_dump(settings), encoding="utf-8")

    results, _ = sensitivity.run_sensitivity_analysis(*experiment)
    expected = [reference] + [s for s in (0, 1, 7, 64, 100, 2026, 42) if s != reference]
    assert results.seed.tolist() == expected
    saved = pd.read_csv(folder / "sensitivity_results_synthetic.csv")
    assert saved.seed.tolist() == expected


def test_partial_run_skips_duplicate_reference(experiment):
    _, settings_path, _ = experiment
    settings = load_config(settings_path)
    settings["seed"] = 0
    settings_path.write_text(yaml.safe_dump(settings), encoding="utf-8")
    results, _ = sensitivity.run_sensitivity_analysis(*experiment, runs=3)
    assert results.seed.tolist() == [0, 1, 7]


def test_seeds_come_from_the_settings(experiment):
    _, settings_path, _ = experiment
    settings = load_config(settings_path)
    settings["sensitivity_seeds"] = [5, 19, 6]
    settings_path.write_text(yaml.safe_dump(settings), encoding="utf-8")
    results, _ = sensitivity.run_sensitivity_analysis(*experiment)
    assert results.seed.tolist() == [19, 5, 6]


def test_repeated_configured_seed_is_rejected(experiment):
    _, settings_path, _ = experiment
    settings = load_config(settings_path)
    settings["sensitivity_seeds"] = [19, 0, 0]
    settings_path.write_text(yaml.safe_dump(settings), encoding="utf-8")
    with pytest.raises(ValueError, match="must not repeat"):
        sensitivity.run_sensitivity_analysis(*experiment, runs=3)


def test_repeated_runs_are_reproducible(experiment):
    first, _ = sensitivity.run_sensitivity_analysis(*experiment, runs=3)
    second, _ = sensitivity.run_sensitivity_analysis(*experiment, runs=3)
    assert first.seed.tolist() == [19, 0, 1]
    pd.testing.assert_frame_equal(first, second)


def test_only_seed_changes_and_test_set_is_excluded(experiment, monkeypatch):
    folder = experiment[2]
    train = load_feature_table(folder / "features_synthetic_train.csv")
    validation = load_feature_table(folder / "features_synthetic_validation.csv")
    excluded = [CASE_ID, REMAINING_TIME]
    calls = []

    class CheckedForest:
        def fit(self, X, y):
            pd.testing.assert_frame_equal(X, train.drop(columns=excluded))
            pd.testing.assert_series_equal(y, train[REMAINING_TIME])

        def predict(self, X):
            pd.testing.assert_frame_equal(X, validation.drop(columns=excluded))
            return np.full(len(X), -5.0)

    def build(**kwargs):
        calls.append(kwargs)
        return CheckedForest()

    monkeypatch.setattr(sensitivity, "build_random_forest_regressor", build)
    results, _ = sensitivity.run_sensitivity_analysis(*experiment, runs=2)
    assert [params.pop("random_state") for params in calls] == [19, 0]
    assert calls[0] == calls[1]
    assert calls[0]["n_estimators"] == 3
    assert calls[0]["max_depth"] == 2
    assert calls[0]["categorical_attributes"] == ["customer"]
    assert calls[0]["include_reassignment"] is True
    # Negative predictions are clipped to zero before computing errors.
    targets = validation[REMAINING_TIME]
    assert results.prefixes.eq(len(targets)).all()
    np.testing.assert_allclose(results.mae_hours, targets.abs().mean())
    np.testing.assert_allclose(results.rmse_hours, np.sqrt((targets ** 2).mean()))


def test_summary_uses_sample_standard_deviation():
    results = pd.DataFrame({"mae_days": [10, 12, 14], "rmse_days": [12, 16, 20]})
    summary = sensitivity.summarize_sensitivity(results, time_unit="days")
    expected = pd.DataFrame({
        "metric": ["mae_days", "rmse_days"],
        "mean": [12.0, 16.0], "std": [2.0, 4.0],
        "min": [10.0, 12.0], "max": [14.0, 20.0], "range": [4.0, 8.0],
    })
    pd.testing.assert_frame_equal(summary, expected)


@pytest.mark.parametrize("seeds", [[], [42], [42, 42], [0, -1], [0, 2**32], [0, True]])
def test_invalid_seeds(seeds):
    X = pd.DataFrame({"x": [1]})
    y = pd.Series([1])
    with pytest.raises(ValueError, match="seeds|Seeds"):
        sensitivity.evaluate_seed_sensitivity(
            X, y, X, y, model_params={}, seeds=seeds, time_unit="hours"
        )


@pytest.mark.parametrize("runs", [1, 8])
def test_invalid_run_count(experiment, runs):
    with pytest.raises(ValueError, match="between 2 and 7"):
        sensitivity.run_sensitivity_analysis(*experiment, runs=runs)


def test_main_runs_both_datasets(monkeypatch):
    calls = []

    def mock_analysis(dataset_config):
        calls.append(dataset_config)
        return pd.DataFrame(), pd.DataFrame()

    monkeypatch.setattr(sensitivity, "run_sensitivity_analysis", mock_analysis)
    sensitivity.main()

    assert calls == ["config/helpdesk.yaml", "config/rabobank.yaml"]
