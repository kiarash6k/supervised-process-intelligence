from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src.pipeline import compute_errors, run_pipeline
from src.data_loading import CASE_ID
from src.features import load_feature_table
from src.prefixes import PREFIX_LENGTH, REMAINING_TIME

import src.pipeline as pipeline

SYNTHETIC_CONFIG = "tests/data/synthetic.yaml"


def test_compute_errors():
    errors = compute_errors(np.array([10.0, 20.0]), np.array([13.0, 16.0]))

    assert errors["mae_hours"] == pytest.approx(3.5)  # (3 + 4) / 2
    assert errors["rmse_hours"] == pytest.approx(np.sqrt(12.5))  # (9 + 16) / 2


def test_pipeline_runs_from_the_raw_log_to_the_results(tmp_path):
    results = run_pipeline(SYNTHETIC_CONFIG, output_dir=tmp_path)

    assert set(zip(results["model"], results["set"])) == {
        ("mean_baseline", "validation"),
        ("mean_baseline", "test"),
        ("ridge", "validation"),
        ("ridge", "test"),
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


def test_pipeline_signed_error_matches_the_predictions(tmp_path):
    run_pipeline(SYNTHETIC_CONFIG, output_dir=tmp_path)
    predictions = pd.read_csv(tmp_path / "predictions_synthetic.csv")
    table = pd.read_csv(tmp_path / "signed_error_by_length_synthetic.csv")

    # the baseline always predicts 48, so its signed error is 48 minus the actual time
    test = predictions[(predictions["model"] == "mean_baseline") & (predictions["set"] == "test")]
    baseline = table[table["model"] == "mean_baseline"]
    assert baseline["prefixes"].sum() == len(test)
    expected = (48.0 - test["actual_hours"]).mean()
    weighted = (baseline["prefixes"] * baseline["mean_signed_error_hours"]).sum() / len(test)
    assert weighted == pytest.approx(expected)


def test_pipeline_predictions(tmp_path):
    run_pipeline(SYNTHETIC_CONFIG, output_dir=tmp_path)
    predictions = pd.read_csv(tmp_path / "predictions_synthetic.csv")

    # the training targets are c1 (72, 48) and c2 (48, 24), so their mean is 48
    baseline = predictions[predictions["model"] == "mean_baseline"]
    np.testing.assert_allclose(baseline["predicted_hours"], 48.0)
    assert (predictions["predicted_hours"] >= 0).all()
    # training cases are never used to measure the models
    assert set(predictions["case_id"]) == {"c3", "c4"}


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