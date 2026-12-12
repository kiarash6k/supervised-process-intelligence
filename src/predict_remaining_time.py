import argparse
import json
from pathlib import Path

import pandas as pd

from src.data_loading import (
    load_config,
    load_event_log,
    parse_timestamps,
    sort_events,
    standardize_columns,
    validate_event_log,
)
from src.data_loading import CASE_ID
from src.features import build_feature_table
from src.models import load_model

def predict_remaining_time() -> None:
    """
    Predict the remaining time of cases in a log using trained models.
    The approach is dumb and chud we would have to fix it later
    Args:
        model_path (Path): Path to the trained model file.
        input_path (Path): Path to the input data file.
        output_dir (Path): Directory where predictions will be saved.
        dataset_config (Path): Dataset YAML describing input columns and static attributes.
        pipeline_config (Path): Pipeline YAML describing time units and reassignment fields.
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
    parser.add_argument(
        "dataset_config",
        type=Path,
        help="Dataset YAML configuration.",
    )
    parser.add_argument(
        "pipeline_config",
        type=Path,
        help="Pipeline YAML configuration.",
    )
    args = parser.parse_args()
    artifact = load_model(Path(args.model_path))

    pipeline_settings = load_config(args.pipeline_config)
    dataset = load_config(args.dataset_config)

    if args.input_path.suffix == ".csv":
        try:
            input_data = load_event_log(args.input_path)
            validate_event_log(input_data, dataset)
            input_data = standardize_columns(input_data, dataset)
            input_data = parse_timestamps(input_data, dataset)
            input_data = sort_events(input_data)

            static_attributes = list(dataset.get("static_attributes") or [])
            prefixes = pd.DataFrame([
                {
                    CASE_ID: case_id,
                    "events": case.drop(columns=[CASE_ID]).to_dict(orient="records"),
                    "prefix_length": len(case),
                }
                for case_id, case in input_data.groupby(CASE_ID, sort=False)
            ])
        except Exception as e:
            print(f"Error processing CSV input: {e}")
            return

    elif args.input_path.suffix == ".json":
        try:
            with open(args.input_path, "r", encoding="utf-8") as file:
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
                raise ValueError("JSON must contain an event object or a list of event objects.")

            if not isinstance(events, list) or not events:
                raise ValueError("JSON prefix must contain at least one event.")
            if not all(isinstance(event, dict) for event in events):
                raise ValueError("Every JSON prefix event must be an object.")

            input_data = pd.DataFrame(events)
            validate_event_log(input_data, dataset)
            input_data = standardize_columns(input_data, dataset)
            input_data = parse_timestamps(input_data, dataset)
            input_data = sort_events(input_data)

            if input_data[CASE_ID].nunique() != 1:
                raise ValueError("JSON input must describe one single prefix/case.")

            static_attributes = list(dataset.get("static_attributes") or [])
            case_id = input_data[CASE_ID].iloc[0]
            prefixes = pd.DataFrame([{
                CASE_ID: case_id,
                "events": input_data.drop(columns=[CASE_ID]).to_dict(orient="records"),
                "prefix_length": len(input_data),
            }])
        except Exception as e:
            print(f"Error processing JSON input: {e}")
            return

    else:
        print("Unrecognized input file type. Only CSV and JSON are supported.")
        return

    try:

        features = build_feature_table(
            prefixes,
            static_attributes=static_attributes,
            time_unit=pipeline_settings["time_unit"],
            reassignment_field=pipeline_settings["features"].get("reassignment_field"),
        )

        results = artifact["model"].predict(features)
        results_df = prefixes[[CASE_ID, "prefix_length"]].copy()
        results_df["predicted_remaining_time"] = results
        results_df["time_unit"] = pipeline_settings["time_unit"]
    except Exception as e:
        print(f"Error building case prefixes or predicting: {e}")
        return
    output_file = Path(args.output_dir) / "predictions.csv"
    output_file.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(output_file, index=False)


if __name__ == "__main__":
    predict_remaining_time()

