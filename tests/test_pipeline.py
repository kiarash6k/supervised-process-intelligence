import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src import pipeline, tuning
from src.data_loading import CASE_ID
from src.features import load_feature_table
from src.models import load_model
from src.pipeline import compute_errors, run_pipeline
from src.prefixes import PREFIX_LENGTH, REMAINING_TIME

SYNTHETIC_CONFIG = "tests/data/synthetic.yaml"


def test_compute_errors():
    errors = compute_errors(np.array([10.0, 20.0]), np.array([13.0, 16.0]))

    assert errors["mae_hours"] == pytest.approx(3.5)  # (3 + 4) / 2
    assert errors["rmse_hours"] == pytest.approx(np.sqrt(12.5))  # (9 + 16) / 2


def test_pipeline_runs_from_the_raw_log_to_the_results(tmp_path):
    results = run_pipeline(SYNTHETIC_CONFIG, output_dir=tmp_path)

    assert len(results) == 8
    assert set(zip(results["model"], results["set"])) == {
        ("mean_baseline", "validation"),
        ("mean_baseline", "test"),
        ("mean_per_last_activity", "validation"),
        ("mean_per_last_activity", "test"),
        ("ridge", "validation"),
        ("ridge", "test"),
        ("random_forest", "validation"),
        ("random_forest", "test"),
    }
    assert np.isfinite(results[["mae_hours", "rmse_hours"]].to_numpy()).all()
    for file_name in (
        "split_synthetic.json",
        "predictions_synthetic.csv",
        "results_synthetic.csv",
        "signed_error_by_length_synthetic.csv",
        "signed_error_by_activity_synthetic.csv",
        "features_synthetic_train.csv",
        "features_synthetic_validation.csv",
        "features_synthetic_test.csv",
    ):
        assert (tmp_path / file_name).exists()

    expected = {
        "train": ({"c1", "c2"}, 4),
        "validation": ({"c3"}, 3),
        "test": ({"c4"}, 2),
    }

    for set_name, (case_ids, count) in expected.items():
        table = load_feature_table(tmp_path / f"features_synthetic_{set_name}.csv")

        assert set(table[CASE_ID]) == case_ids
        assert len(table) == count

        assert {
            CASE_ID,
            PREFIX_LENGTH,
            REMAINING_TIME,
            "last_activity",
            "activity_counts",
            "elapsed_time",
            "customer",
        }.issubset(table.columns)


def test_pipeline_predictions(tmp_path):
    run_pipeline(SYNTHETIC_CONFIG, output_dir=tmp_path)
    predictions = pd.read_csv(tmp_path / "predictions_synthetic.csv")

    # the training targets are c1 (72, 48) and c2 (48, 24), so their mean is 48
    baseline = predictions[predictions["model"] == "mean_baseline"]
    np.testing.assert_allclose(baseline["predicted_hours"], 48.0)
    assert (predictions["predicted_hours"] >= 0).all()
    # training cases are never used to measure the models
    assert set(predictions["case_id"]) == {"c3", "c4"}

    table = pd.read_csv(tmp_path / "signed_error_by_length_synthetic.csv")

    # the baseline always predicts 48, so its signed error is 48 minus the actual time
    test = baseline[baseline["set"] == "test"]
    baseline = table[table["model"] == "mean_baseline"]
    assert baseline["prefixes"].sum() == len(test)
    expected = (48.0 - test["actual_hours"]).mean()
    weighted = (baseline["prefixes"] * baseline["mean_signed_error_hours"]).sum() / len(
        test
    )
    assert weighted == pytest.approx(expected)

    results = pd.read_csv(tmp_path / "results_synthetic.csv")
    forest = predictions.query("model == 'random_forest'")
    assert len(forest) == 5
    for split, case, count in [("validation", "c3", 3), ("test", "c4", 2)]:
        rows = forest[forest["set"] == split]
        assert sorted(zip(rows["case_id"], rows["prefix_length"])) == [
            (case, length) for length in range(1, count + 1)
        ]
        errors = rows["predicted_hours"] - rows["actual_hours"]
        assert np.isfinite(errors).all()
        metrics = results.query("model == 'random_forest' and set == @split")
        assert metrics["mae_hours"].item() == pytest.approx(errors.abs().mean())
        assert metrics["rmse_hours"].item() == pytest.approx(
            np.sqrt((errors**2).mean())
        )

    lengths = pd.read_csv(tmp_path / "errors_by_length_synthetic.csv")
    by_length = lengths.query("model == 'random_forest'").set_index("prefix_length")
    assert by_length["prefixes"].to_dict() == {2: 1, 5: 0, 10: 0}
    prefix = forest.query("set == 'test' and prefix_length == 2")
    error = abs((prefix["predicted_hours"] - prefix["actual_hours"]).item())
    columns = ["mae_hours", "rmse_hours"]
    np.testing.assert_allclose(by_length.loc[2, columns], error)
    assert by_length.loc[[5, 10], columns].isna().all().all()
    for plot in ("errors_by_length", "actual_vs_predicted"):
        assert (tmp_path / f"{plot}_synthetic.png").stat().st_size > 0


def test_pipeline_gives_the_same_results_twice(tmp_path):
    first = run_pipeline(SYNTHETIC_CONFIG, output_dir=tmp_path / "first")
    second = run_pipeline(SYNTHETIC_CONFIG, output_dir=tmp_path / "second")

    pd.testing.assert_frame_equal(first, second)


@pytest.mark.parametrize("min_length", [3, 4])
def test_pipeline_rejects_empty_prefix_sets(tmp_path, min_length):
    settings = yaml.safe_load(Path("config/pipeline.yaml").read_text())

    settings["prefixes"]["min_length"] = min_length

    settings_path = tmp_path / "pipeline.yaml"
    settings_path.write_text(yaml.safe_dump(settings))

    with pytest.raises(ValueError, match="No prefixes available"):
        run_pipeline(SYNTHETIC_CONFIG, settings_path=settings_path, output_dir=tmp_path)


def test_pipeline_uses_loaded_features(tmp_path, monkeypatch):
    def load_modified(path):
        table = load_feature_table(path)

        if path.name == "features_synthetic_train.csv":
            table[REMAINING_TIME] = 17.0

        return table

    monkeypatch.setattr(pipeline, "load_feature_table", load_modified)

    run_pipeline(SYNTHETIC_CONFIG, output_dir=tmp_path)

    predictions = pd.read_csv(tmp_path / "predictions_synthetic.csv")

    np.testing.assert_allclose(predictions["predicted_hours"], 17.0)


@pytest.mark.parametrize(
    "overrides, expected_alpha, expected_depth",
    [
        ({}, 7.5, 3),
        ({"ridge": {"alpha": 0.5}}, 0.5, 3),
        ({"random_forest": {"max_depth": 2}}, 7.5, 2),
    ],
)
def test_pipeline_passes_yaml_parameters(
    tmp_path, monkeypatch, overrides, expected_alpha, expected_depth
):
    settings = yaml.safe_load(Path("config/pipeline.yaml").read_text())
    settings["seed"] = 73
    settings["ridge"]["alpha"] = 7.5
    settings["random_forest"].update(
        n_estimators=7,
        max_depth=3,
        min_samples_split=4,
        min_samples_leaf=2,
        max_features="sqrt",
    )
    path = tmp_path / "pipeline.yaml"
    path.write_text(yaml.safe_dump(settings))

    dataset = yaml.safe_load(Path(SYNTHETIC_CONFIG).read_text())
    if overrides:
        dataset["hyperparameters"] = overrides
    dataset_path = tmp_path / "synthetic.yaml"
    dataset_path.write_text(yaml.safe_dump(dataset))

    received = {}
    build_ridge = pipeline.build_ridge_regressor
    build_forest = pipeline.build_random_forest_regressor

    def track_ridge(**kwargs):
        received["ridge"] = kwargs
        return build_ridge(**kwargs)

    def track_forest(**kwargs):
        received["random_forest"] = kwargs
        return build_forest(**kwargs)

    monkeypatch.setattr(pipeline, "build_ridge_regressor", track_ridge)
    monkeypatch.setattr(pipeline, "build_random_forest_regressor", track_forest)

    run_pipeline(dataset_path, settings_path=path, output_dir=tmp_path)

    assert received["ridge"]["alpha"] == expected_alpha
    assert received["random_forest"]["random_state"] == 73
    expected_forest = {**settings["random_forest"], "max_depth": expected_depth}
    folder = tmp_path / "models" / "synthetic"
    forest = load_model(folder / "random_forest.joblib")["config"]
    ridge = load_model(folder / "ridge.joblib")["config"]
    assert forest["seed"] == 73
    assert forest["hyperparameters"] == expected_forest
    assert ridge["hyperparameters"]["alpha"] == expected_alpha
    for key, value in expected_forest.items():
        assert received["random_forest"][key] == value


def test_tune_on_validation_only(tmp_path, monkeypatch):
    settings = yaml.safe_load(Path("config/pipeline.yaml").read_text())
    settings["grid_search"]["ridge"] = {"alpha": [0.1, 2.0]}
    settings["grid_search"]["random_forest"] = {"n_estimators": [3, 7]}
    path = tmp_path / "pipeline.yaml"
    path.write_text(yaml.safe_dump(settings))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "pipeline",
            SYNTHETIC_CONFIG,
            "--settings",
            str(path),
            "--output",
            str(tmp_path),
            "--tune",
        ],
    )
    loaded = set()

    def record_load(path):
        loaded.add(path.name)
        return load_feature_table(path)

    monkeypatch.setattr(tuning, "load_feature_table", record_load)
    monkeypatch.setattr(pipeline, "load_feature_table", record_load)

    def fail_evaluation(*args, **kwargs):
        pytest.fail("Final evaluation must not run during tuning")

    monkeypatch.setattr(pipeline, "run_pipeline", fail_evaluation)
    pipeline.main()

    assert loaded == {
        "features_synthetic_train.csv",
        "features_synthetic_validation.csv",
    }
    assert not (tmp_path / "features_synthetic_test.csv").exists()
    assert not (tmp_path / "predictions_synthetic.csv").exists()
    assert not (tmp_path / "results_synthetic.csv").exists()

    report = json.loads((tmp_path / "best_params_synthetic.json").read_text())
    results = pd.read_csv(tmp_path / "tuning_results_synthetic.csv")
    assert report["selection_metric"] == "mae"
    assert len(results) == 4
    assert np.isfinite(results[["mae_hours", "rmse_hours"]]).all().all()
    for model, key, candidates in [
        ("ridge", "alpha", [0.1, 2.0]),
        ("random_forest", "n_estimators", [3, 7]),
    ]:
        rows = results[results["model"] == model]
        assert sorted(rows[key]) == candidates
        chosen = report["best_params"][model][key]
        assert (
            rows.loc[rows[key] == chosen, "mae_hours"].item() == rows["mae_hours"].min()
        )

    folder = tmp_path / "models" / "synthetic"
    train = load_feature_table(tmp_path / "features_synthetic_train.csv")
    baseline = load_model(folder / "mean_baseline.joblib")["model"]
    assert baseline.constant_.item() == pytest.approx(train[REMAINING_TIME].mean())
    activity = load_model(folder / "mean_per_last_activity.joblib")
    assert activity["config"]["hyperparameters"] == {"activity_col": "last_activity"}
    reg = activity["model"].named_steps["regressor"]
    pd.testing.assert_series_equal(
        reg.activity_means_, train.groupby("last_activity")[REMAINING_TIME].mean()
    )
    assert reg.global_mean_ == pytest.approx(train[REMAINING_TIME].mean())
    for name, params in report["best_params"].items():
        artifact = load_model(folder / f"{name}.joblib")
        assert artifact["config"]["hyperparameters"] == params
        regressor = artifact["model"].named_steps["regressor"]
        for key, value in params.items():
            assert regressor.get_params()[key] == value

    # A stale test table must neither be read nor influence selection.
    stale = tmp_path / "features_synthetic_test.csv"
    stale.write_text("invalid test data")
    pipeline.main()
    assert stale.read_text() == "invalid test data"
    assert json.loads((tmp_path / "best_params_synthetic.json").read_text()) == report
    pd.testing.assert_frame_equal(
        pd.read_csv(tmp_path / "tuning_results_synthetic.csv"), results
    )


def test_saved_models_reproduce_pipeline_predictions(tmp_path):
    dataset = yaml.safe_load(Path(SYNTHETIC_CONFIG).read_text())
    predictions_path = tmp_path / "predictions_synthetic.csv"
    for stem, alpha in [("first", 3.0), ("second", 9.0)]:
        path = tmp_path / f"{stem}.yaml"
        dataset["hyperparameters"] = {"ridge": {"alpha": alpha}}
        path.write_text(yaml.safe_dump(dataset))
        run_pipeline(path, output_dir=tmp_path)
        folder = tmp_path / "models" / stem
        assert {file.stem for file in folder.glob("*.joblib")} == {
            "mean_baseline", "mean_per_last_activity", "ridge", "random_forest"
        }
        predictions = pd.read_csv(predictions_path)
        table = load_feature_table(tmp_path / "features_synthetic_test.csv")
        features = table.drop(columns=[CASE_ID, REMAINING_TIME])
        for file in folder.glob("*.joblib"):
            artifact = load_model(file)
            config = artifact["config"]
            assert config["model_name"] == file.stem
            assert config["dataset"] == "synthetic"
            assert config["time_unit"] == "hours"
            assert config["static_attributes"] == ["customer"]
            assert config["min_length"] == 1
            assert config["feature_columns"] == list(features.columns)
            rows = predictions[(predictions["model"] == file.stem) & (predictions["set"] == "test")]
            actual = np.clip(artifact["model"].predict(features), 0, None)
            np.testing.assert_allclose(actual, rows["predicted_hours"])
    first = load_model(tmp_path / "models" / "first" / "ridge.joblib")
    assert first["config"]["hyperparameters"]["alpha"] == 3.0
