"""
Prototype: predict the remaining time of running cases with a saved model (REQ-F40).

    python -m src.predict_remaining_time <model file> <input file> <output folder>
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from src.data_loading import (
    CASE_ID,
    load_event_log,
    parse_timestamps,
    sort_events,
    standardize_columns,
    validate_event_log,
)
from src.features import build_feature_table
from src.models import load_model

def predict_remaining_time(
    model_path: Path,
    input_path: Path,
    output_dir: Path,
) -> None:
    """
    Predict the remaining time of cases in a log using a trained model.

    Args:
        model_path: Path to the saved model artifact.
        input_path: Path to a CSV event log or JSON prefix.
        output_dir: Directory where predictions.csv will be written.

    Returns:
        The predictions DataFrame when successful, otherwise None.
    """
    try:
        artifact = load_model(model_path)

        if input_path.suffix == ".csv":
            # check if csv is not empty
            if input_path.exists() and input_path.stat().st_size == 0:
                print("Input CSV file is empty. No predictions will be made.")
                return
            input_data = load_event_log(input_path, artifact["config"].get("csv_separator", ","))
            validate_event_log(input_data, artifact["config"])
            input_data = standardize_columns(input_data, artifact["config"])
            input_data = parse_timestamps(input_data, artifact["config"])
            input_data = sort_events(input_data)

            static_attributes = artifact["config"].get("static_attributes") or []
            prefixes = pd.DataFrame(
                [
                    {
                        CASE_ID: case_id,
                        "events": case.drop(columns=[CASE_ID]).to_dict(
                            orient="records"
                        ),
                        "prefix_length": len(case),
                    }
                    for case_id, case in input_data.groupby(CASE_ID, sort=False)
                ]
            )
        elif input_path.suffix == ".json":
            with open(input_path, "r", encoding="utf-8") as file:
                json_prefix = json.load(file)

            if isinstance(json_prefix, dict):
                events = json_prefix.get("events")
                if events is None:
                    events = json_prefix.get("prefix")
                if events is None:
                    events = [json_prefix]
            elif isinstance(json_prefix, list):
                events = json_prefix
            else:
                raise TypeError(
                    "JSON must contain an event object or a list of event objects."
                )

            if not isinstance(events, list) or not events:
                raise ValueError("JSON prefix must contain at least one event.")
            if not all(isinstance(event, dict) for event in events):
                raise ValueError("Every JSON prefix event must be an object.")

            input_data = pd.DataFrame(events)
            validate_event_log(input_data, artifact["config"])
            input_data = standardize_columns(input_data, artifact["config"])
            input_data = parse_timestamps(input_data, artifact["config"])
            input_data = sort_events(input_data)

            if input_data[CASE_ID].nunique() != 1:
                raise ValueError("JSON input must describe one single prefix/case.")

            static_attributes = list(artifact["config"].get("static_attributes") or [])
            case_id = input_data[CASE_ID].iloc[0]
            prefixes = pd.DataFrame(
                [
                    {
                        CASE_ID: case_id,
                        "events": input_data.drop(columns=[CASE_ID]).to_dict(
                            orient="records"
                        ),
                        "prefix_length": len(input_data),
                    }
                ]
            )

        else:
            print("Unrecognized input file type. Only CSV and JSON are supported.")
            return

        time_unit = artifact["config"]["time_unit"]
        features = build_feature_table(
            prefixes,
            static_attributes=static_attributes,
            time_unit=time_unit,
            reassignment_field=artifact["config"].get("reassignment_field"),
        )

        results = artifact["model"].predict(features).clip(min=0)
        results_df = prefixes[[CASE_ID, "prefix_length"]].copy()
        results_df["time_unit"] = time_unit
        results_df["predicted_remaining_time"] = results
        output_file = output_dir / "predictions.csv"
        output_file.parent.mkdir(parents=True, exist_ok=True)
        results_df.to_csv(output_file, index=False)
    except json.JSONDecodeError as error:
        print(f"Could not read JSON input. Please check the JSON syntax: {error}")
        return
    except FileNotFoundError as error:
        print(f"Input or model file was not found: {error}")
        return
    except KeyError as error:
        print(f"A required configuration key is missing in the model artifact: {error}")
        return
    except TypeError as error:
        print(f"Input has an invalid structure or type for prediction: {error}")
        return
    except ValueError as error:
        print(f"Input data is invalid for prediction: {error}")
        return




def predict_remaining_time_script() -> None:
    """
    Predict the remaining time of cases in a log using trained models.

    Reads three command-line arguments: the saved model (.joblib), the input file
    (a .csv log or a .json file with one running case) and the output folder. Writes
    predictions.csv to the output folder, with one row per case. For invalid input it
    prints a message and writes no predictions.
    """
    parser = argparse.ArgumentParser(
        description="Predict the remaining time of cases in a log using trained models."
    )
    parser.add_argument(
        "model_path",
        type=Path,
        help="Path to the trained model file (.joblib).",
    )
    parser.add_argument(
        "input_path",
        type=Path,
        help="Path to the input data file (CSV or JSON).",
    )
    parser.add_argument(
        "output_dir",
        type=Path,
        help="Directory where predictions will be saved.",
    )
    args = parser.parse_args()
    predict_remaining_time(args.model_path, args.input_path, args.output_dir)
if __name__ == "__main__":
    predict_remaining_time_script()
