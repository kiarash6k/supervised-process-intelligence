import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data_loading import CASE_ID, load_config, load_dataset
from src.features import build_feature_table
from src.models import build_ridge_regressor, load_model, save_model
from src.predict_remaining_time import predict_remaining_time

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_CONFIG = PROJECT_ROOT / "tests" / "data" / "synthetic.yaml"
# these tests are partially slop
@pytest.fixture
def prediction_cli_setup(tmp_path):
    log = load_dataset(DATASET_CONFIG)
    prefixes = pd.DataFrame([
        {
            CASE_ID: case_id,
            "events": case.drop(columns=[CASE_ID]).to_dict(orient="records"),
            "prefix_length": len(case),
        }
        for case_id, case in log.groupby(CASE_ID, sort=False)
    ])
    features = build_feature_table(
        prefixes,
        static_attributes=["customer"],
        time_unit="hours",
    )
    model = build_ridge_regressor(alpha=1.0, categorical_attributes=["customer"])
    model.fit(features, np.arange(1, len(features) + 1, dtype=float))

    model_path = tmp_path / "model.joblib"
    config = load_config(DATASET_CONFIG)
    config["time_unit"] = "hours"
    save_model(model, config, model_path)
    output_dir = tmp_path / "output"

    def run(input_path, selected_model_path=model_path):
        return subprocess.run(
            [
                sys.executable,
                "-m",
                "src.predict_remaining_time",
                str(selected_model_path),
                str(input_path),
                str(output_dir),
            ],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )

    return run, output_dir, model_path


def event(case_id="case-json", activity="open", timestamp="2024-01-01 09:00:00"):
    return {
        "case": case_id,
        "activity": activity,
        "timestamp": timestamp,
        "resource": "agent-1",
        "customer": "customer-1",
    }


def write_json(tmp_path, value, name="input.json"):
    path = tmp_path / name
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def assert_successful_prediction(run, output_dir, input_path, expected_rows):
    result = run(input_path)
    assert result.returncode == 0, result.stderr
    predictions = pd.read_csv(output_dir / "predictions.csv")
    assert len(predictions) == expected_rows
    assert list(predictions.columns) == [
        "case:concept:name",
        "prefix_length",
        "time_unit",
        "predicted_remaining_time",
    ]
    assert predictions["predicted_remaining_time"].notna().all()
    return predictions

def test_predict_remaining_time_returns_predictions_dataframe(
    prediction_cli_setup,
):
    _, _, model_path = prediction_cli_setup
    input_data = pd.read_csv(PROJECT_ROOT / "tests" / "data" / "synthetic_log.csv")

    predictions = predict_remaining_time(input_data, load_model(model_path))

    assert isinstance(predictions, pd.DataFrame)
    assert len(predictions) == input_data["case"].nunique()
    assert list(predictions.columns) == [
        CASE_ID,
        "prefix_length",
        "time_unit",
        "predicted_remaining_time",
    ]
    assert predictions["predicted_remaining_time"].notna().all()

def test_predict_remaining_time_rejects_corrupted_file_dataframe(
    tmp_path, prediction_cli_setup
):
    _, _, model_path = prediction_cli_setup
    corrupted_file = tmp_path / "corrupted.csv"
    pd.DataFrame([{"case": "case-a", "activity": "open"}]).to_csv(
        corrupted_file, index=False
    )
    corrupted_data = pd.read_csv(corrupted_file)

    with pytest.raises(ValueError, match=r"Required column\(s\) missing"):
        predict_remaining_time(corrupted_data, load_model(model_path))


def test_predicts_one_row_per_case_from_csv(tmp_path, prediction_cli_setup):
    run, output_dir, _ = prediction_cli_setup
    input_path = tmp_path / "events.csv"
    pd.DataFrame([
        event("case-a", "open", "2024-01-01 09:00:00"),
        event("case-a", "review", "2024-01-01 10:00:00"),
        event("case-b", "open", "2024-01-02 09:00:00"),
    ]).to_csv(input_path, index=False)

    predictions = assert_successful_prediction(run, output_dir, input_path, 2)

    assert predictions["case:concept:name"].tolist() == ["case-a", "case-b"]
    assert predictions["prefix_length"].tolist() == [2, 1]


@pytest.mark.parametrize(
    "json_value",
    [
        [event(), event(activity="review", timestamp="2024-01-01 10:00:00")],
        {
            "events": [
                event(),
                event(activity="review", timestamp="2024-01-01 10:00:00"),
            ]
        },
        {
            "prefix": [
                event(),
                event(activity="review", timestamp="2024-01-01 10:00:00"),
            ]
        },
    ],
    ids=["event-list", "events-wrapper", "prefix-wrapper"],
)
def test_predicts_one_row_from_single_prefix_json(
    tmp_path, prediction_cli_setup, json_value
):
    run, output_dir, _ = prediction_cli_setup
    input_path = write_json(tmp_path, json_value)

    predictions = assert_successful_prediction(run, output_dir, input_path, 1)

    assert predictions.loc[0, "case:concept:name"] == "case-json"
    assert predictions.loc[0, "prefix_length"] == 2


@pytest.mark.parametrize(
    ("content", "error"),
    [
        ("{not valid json", "Error processing JSON input"),
        ('"not an event or prefix"', "JSON must contain"),
        ('{"events": []}', "JSON prefix must contain at least one event"),
        (json.dumps([event(), {"activity": "missing case ID"}]), "missing"),
        (
            json.dumps([event(), event("different-case", "review")]),
            "one single prefix/case",
        ),
        (
            json.dumps([event(timestamp="not-a-timestamp")]),
            "cannot be parsed",
        ),
    ],
    ids=[
        "invalid-json-syntax",
        "json-scalar",
        "empty-prefix",
        "missing-required-field",
        "multiple-cases",
        "invalid-timestamp",
    ],
)
def test_rejects_malformed_or_non_prefix_json(
    tmp_path, prediction_cli_setup, content, error
):
    run, output_dir, _ = prediction_cli_setup
    input_path = tmp_path / "invalid.json"
    input_path.write_text(content, encoding="utf-8")

    result = run(input_path)

    assert result.returncode != 0
    assert not (output_dir / "predictions.csv").exists()


@pytest.mark.parametrize(
    ("rows", "error"),
    [
        (
            [{"case:concept:name": "case-a", "activity": "open", "timestamp": "2024-01-01 09:00:00"}],
            "Required column(s) missing",
        ),
        (
            [event(timestamp="not-a-timestamp")],
            "cannot be parsed",
        ),
    ],
    ids=["missing-required-column", "invalid-timestamp"],
)
def test_rejects_malformed_csv(tmp_path, prediction_cli_setup, rows, error):
    run, output_dir, _ = prediction_cli_setup
    input_path = tmp_path / "invalid.csv"
    pd.DataFrame(rows).to_csv(input_path, index=False)

    result = run(input_path)

    assert result.returncode != 0
    assert not (output_dir / "predictions.csv").exists()


def test_reports_empty_csv(tmp_path, prediction_cli_setup):
    run, output_dir, _ = prediction_cli_setup
    input_path = tmp_path / "empty.csv"
    input_path.write_text("", encoding="utf-8")

    result = run(input_path)

    assert result.returncode != 0
    assert not (output_dir / "predictions.csv").exists()


def test_reports_unknown_model_file(tmp_path, prediction_cli_setup):
    run, output_dir, _ = prediction_cli_setup
    input_path = write_json(tmp_path, [event()])
    model_path = tmp_path / "unknown-model.joblib"

    result = run(input_path, model_path)

    assert result.returncode != 0
    assert "model file was not found" in result.stdout.lower()
    assert not (output_dir / "predictions.csv").exists()


def test_rejects_unsupported_input_file_type(tmp_path, prediction_cli_setup):
    run, output_dir, _ = prediction_cli_setup
    input_path = tmp_path / "events.txt"
    input_path.write_text("not a supported input format", encoding="utf-8")

    result = run(input_path)

    assert result.returncode != 0
    assert "unrecognized input file type" in result.stdout.lower()
    assert not (output_dir / "predictions.csv").exists()


def test_failed_prediction_preserves_existing_output_file(
    tmp_path, prediction_cli_setup
):
    run, output_dir, _ = prediction_cli_setup
    output_dir.mkdir(parents=True)
    output_path = output_dir / "predictions.csv"
    original_contents = "previous predictions must remain unchanged\n"
    output_path.write_text(original_contents, encoding="utf-8")
    input_path = tmp_path / "invalid.json"
    input_path.write_text("{not valid json", encoding="utf-8")

    result = run(input_path)

    assert result.returncode != 0
    assert "could not read json input" in result.stdout.lower()
    assert output_path.read_text(encoding="utf-8") == original_contents


@pytest.mark.parametrize(
    ("rows", "expected_error"),
    [
        (
            [event("case-a", "brand-new-activity", "2024-01-01 09:00:00")],
            None,
        ),
        (
            [
                {
                    "case": "case-a",
                    "activity": "open",
                    "timestamp": "2024-01-01 09:00:00",
                    "resource": "agent-1",
                }
            ],
            "missing",
        ),
    ],
    ids=["unseen-category", "missing-static-attribute"],
)
def test_reports_specific_errors_for_unseen_or_invalid_csv_input(
    tmp_path, prediction_cli_setup, rows, expected_error
):
    run, output_dir, _ = prediction_cli_setup
    input_path = tmp_path / "bad_input.csv"
    pd.DataFrame(rows).to_csv(input_path, index=False)

    result = run(input_path)

    if expected_error is None:
        assert result.returncode == 0
        predictions = pd.read_csv(output_dir / "predictions.csv")
        assert len(predictions) == 1
        assert predictions["predicted_remaining_time"].notna().all()
    else:
        assert result.returncode != 0
        assert expected_error.lower() in result.stdout.lower()
        assert not (output_dir / "predictions.csv").exists()