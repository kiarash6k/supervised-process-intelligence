"""
Prototype: predict the remaining time of running cases with a saved model (REQ-F40).

    python -m src.predict_remaining_time <model file> <input file> <output folder>
"""

import argparse
import json
import sys
import tempfile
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

    Raises:
        json.JSONDecodeError: If the JSON input contains invalid syntax.
        FileNotFoundError: If the model or input file cannot be found.
        OSError: If a file cannot be read or written.
        UnicodeDecodeError: If a file is not valid UTF-8 text.
        pd.errors.ParserError: If CSV or pandas input parsing fails.
        pd.errors.EmptyDataError: If a CSV file contains no parseable data.
        KeyError: If a required model configuration key is missing.
        TypeError: If the input structure or type is invalid.
        ValueError: If the input data is invalid or cannot be processed.
        AttributeError: If an expected artifact or model attribute is missing.
        IndexError: If required indexed input data is unavailable.
        OverflowError: If prediction or numeric processing exceeds supported limits.

    """
    artifact = load_model(model_path)

    if input_path.suffix == ".csv":
        # check if csv is not empty
        if input_path.exists() and input_path.stat().st_size == 0:
            print("Input CSV file is empty. No predictions will be made.")
            return
        input_data = load_event_log(
            input_path, artifact["config"].get("csv_separator", ",")
        )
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
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=output_file.parent,
            prefix=f".{output_file.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            results_df.to_csv(temporary_file, index=False)
        temporary_path.replace(output_file)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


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
    try:
        if args.input_path.suffix not in {".csv", ".json"}:
            print("Unrecognized input file type. Only CSV and JSON are supported.")
            sys.exit(-1)
        if (
            args.input_path.suffix == ".csv"
            and args.input_path.exists()
            and args.input_path.stat().st_size == 0
        ):
            print("Input CSV file is empty. No predictions will be made.")
            sys.exit(-1)

        predict_remaining_time(args.model_path, args.input_path, args.output_dir)
    except json.JSONDecodeError as error:
        print(f"Could not read JSON input. Please check the JSON syntax: {error}")
        sys.exit(-1)
    except FileNotFoundError as error:
        print(f"Input or model file was not found: {error}")
        sys.exit(-1)
    except OSError as error:
        print(f"Could not read or write a file: {error}")
        sys.exit(-1)
    except UnicodeDecodeError as error:
        print(f"Input file is not valid UTF-8 text: {error}")
        sys.exit(-1)
    except (pd.errors.EmptyDataError, pd.errors.ParserError) as error:
        print(f"Input data could not be parsed: {error}")
        sys.exit(-1)
    except KeyError as error:
        print(f"A required configuration key is missing in the model artifact: {error}")
        sys.exit(-1)
    except TypeError as error:
        print(f"Input has an invalid structure or type for prediction: {error}")
        sys.exit(-1)
    except ValueError as error:
        print(f"Input data is invalid for prediction: {error}")
        sys.exit(-1)
    except (AttributeError, IndexError) as error:
        print(f"Prediction data or model structure is invalid: {error}")
        sys.exit(-1)
    except OverflowError as error:
        print(f"A numeric value could not be processed: {error}")
        sys.exit(-1)

if __name__ == "__main__":
    predict_remaining_time_script()
