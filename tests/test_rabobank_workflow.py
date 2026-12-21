"""
End-to-end check of the Rabobank workflow on a small sample (REQ-N03, REQ-F06).

The real Rabobank log (39 MB) is not in the repository, so the automatic checks
never ran this workflow. tests/data/rabobank_sample.csv has the column names, the
";" separator and the date format of the real file. The checks use the real
configuration config/rabobank.yaml with only the path replaced, so a change that
breaks the loading, the training, the saved models or the prediction for the
Rabobank format fails here.
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src.data_loading import CASE_ID, load_config
from src.models import load_model
from src.pipeline import run_pipeline

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE = PROJECT_ROOT / "tests" / "data" / "rabobank_sample.csv"
SAMPLE_CASES = 40
MODELS = ["mean_baseline", "mean_per_last_activity", "ridge", "random_forest"]
PREDICTION_COLUMNS = [
    CASE_ID,
    "prefix_length",
    "time_unit",
    "predicted_remaining_time",
]


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """Train all models on the sample with the real Rabobank configuration."""
    folder = tmp_path_factory.mktemp("rabobank")
    config = load_config(PROJECT_ROOT / "config" / "rabobank.yaml")
    config["path"] = str(SAMPLE)
    config_path = folder / "rabobank.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    output = folder / "artifacts"
    results = run_pipeline(config_path, output_dir=output)
    return results, output, config


def predict(model_path, input_path, output_dir):
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "src.predict_remaining_time",
            str(model_path),
            str(input_path),
            str(output_dir),
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def test_sample_is_in_the_rabobank_file_format():
    header = SAMPLE.read_text(encoding="utf-8").splitlines()[0]
    sample = pd.read_csv(SAMPLE, sep=";")

    assert header == (
        "Incident ID;DateStamp;IncidentActivity_Number;IncidentActivity_Type;"
        "Assignment Group;KM number;Interaction ID"
    )
    assert sample["Incident ID"].nunique() == SAMPLE_CASES
    config = load_config(PROJECT_ROOT / "config" / "rabobank.yaml")
    assert config["csv_separator"] == ";"
    assert set(config["columns"].values()) <= set(sample.columns)


def test_pipeline_trains_all_models_on_the_rabobank_sample(trained):
    results, output, _ = trained

    assert set(zip(results["model"], results["set"])) == {
        (model, split) for model in MODELS for split in ("validation", "test")
    }
    assert np.isfinite(results[["mae_hours", "rmse_hours"]].to_numpy()).all()
    for file_name in (
        "results_rabobank.csv",
        "predictions_rabobank.csv",
        "split_rabobank.json",
    ):
        assert (output / file_name).exists()

    split = json.loads((output / "split_rabobank.json").read_text(encoding="utf-8"))
    for name in ("train", "validation", "test"):
        assert split[name]["case_count"] > 0
        assert split[name]["prefix_count"] > 0


def test_saved_models_know_the_rabobank_file_format(trained):
    _, output, _ = trained

    for model in MODELS:
        artifact = load_model(output / "models" / "rabobank" / f"{model}.joblib")
        config = artifact["config"]

        assert config["model_name"] == model
        assert config["csv_separator"] == ";"
        assert config["timestamp_format"] == "%d-%m-%Y %H:%M:%S"
        assert config["columns"]["case_id"] == "Incident ID"


@pytest.mark.parametrize("model", ["ridge", "random_forest"])
def test_saved_model_predicts_for_a_rabobank_csv(trained, tmp_path, model):
    _, output, _ = trained
    result = predict(
        output / "models" / "rabobank" / f"{model}.joblib", SAMPLE, tmp_path / "out"
    )

    assert result.returncode == 0, result.stderr
    predictions = pd.read_csv(tmp_path / "out" / "predictions.csv")
    # one row for every case of the input, with the length of the case
    sample = pd.read_csv(SAMPLE, sep=";")
    lengths = sample.groupby("Incident ID").size()
    assert list(predictions.columns) == PREDICTION_COLUMNS
    assert len(predictions) == SAMPLE_CASES
    assert set(predictions[CASE_ID]) == set(lengths.index)
    assert (predictions["time_unit"] == "hours").all()
    assert np.isfinite(predictions["predicted_remaining_time"]).all()
    assert (predictions["predicted_remaining_time"] >= 0).all()
    by_case = predictions.set_index(CASE_ID)["prefix_length"]
    assert by_case.to_dict() == lengths.to_dict()


def test_saved_model_predicts_for_one_rabobank_case_as_json(trained, tmp_path):
    _, output, _ = trained
    case = {
        "events": [
            {
                "Incident ID": "IM9999999",
                "DateStamp": "01-04-2013 09:00:00",
                "IncidentActivity_Type": "Open",
                "Assignment Group": "TEAM0001",
            },
            {
                "Incident ID": "IM9999999",
                "DateStamp": "01-04-2013 15:30:00",
                "IncidentActivity_Type": "Assignment",
                # an activity and a team that are not in the sample
                "Assignment Group": "TEAM0099",
            },
        ]
    }
    case_file = tmp_path / "case.json"
    case_file.write_text(json.dumps(case), encoding="utf-8")

    result = predict(
        output / "models" / "rabobank" / "random_forest.joblib",
        case_file,
        tmp_path / "out",
    )

    assert result.returncode == 0, result.stderr
    predictions = pd.read_csv(tmp_path / "out" / "predictions.csv")
    assert list(predictions.columns) == PREDICTION_COLUMNS
    assert predictions[CASE_ID].tolist() == ["IM9999999"]
    assert predictions["prefix_length"].tolist() == [2]
    assert predictions["predicted_remaining_time"].iloc[0] >= 0
