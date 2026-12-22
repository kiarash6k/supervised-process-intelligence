"""
Descriptive statistics of an event log (REQ-F07).

    python -m src.explore config/helpdesk.yaml
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from src.data_loading import ACTIVITY, CASE_ID, TIMESTAMP, load_config, load_dataset
from src.seed import DEFAULT_CONFIG
from src.time_units import seconds_per_unit


def compute_statistics(event_log: pd.DataFrame, *, time_unit: str = "hours") -> dict:
    """
    Compute descriptive statistics of a normalized event log.

    A variant is the complete sequence of activities of a case, so two cases
    have the same variant if they perform the same activities in the same order.
    The duration of a case is the time between its first and its last event.

    Args:
        event_log (pd.DataFrame): A normalized event log (see load_dataset),
            sorted by case and time.
        time_unit (str): The unit of the case durations, "hours" (default) or "days".

    Returns:
        dict: The number of cases, events, activities and variants, the time unit,
            and the mean, median and maximum case duration in that unit.
    """
    cases = event_log.groupby(CASE_ID)
    variants = cases[ACTIVITY].apply(tuple)
    durations = cases[TIMESTAMP].max() - cases[TIMESTAMP].min()
    durations = durations.dt.total_seconds() / seconds_per_unit(time_unit)

    return {
        "cases": int(event_log[CASE_ID].nunique()),
        "events": len(event_log),
        "activities": int(event_log[ACTIVITY].nunique()),
        "variants": int(variants.nunique()),
        "time_unit": time_unit,
        f"case_duration_{time_unit}": {
            "mean": float(durations.mean()),
            "median": float(durations.median()),
            "max": float(durations.max()),
        },
    }


def save_statistics(statistics: dict, path: str | Path) -> None:
    """
    Write the statistics to a JSON file, creating its folder if needed.

    Args:
        statistics (dict): The result of compute_statistics.
        path (str or Path): The JSON file to write.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(statistics, f, indent=2)
        f.write("\n")


def main() -> None:
    """
    Compute, print and save the statistics of one log from the command line.

    Reads the dataset configuration, and optionally the output file and the pipeline
    settings, from the command-line arguments.
    """
    parser = argparse.ArgumentParser(
        description="Compute and save descriptive statistics of an event log."
    )
    parser.add_argument("config", help="path to the dataset configuration (YAML)")
    parser.add_argument(
        "--output",
        help="where to save the statistics (default: artifacts/statistics_<name>.json)",
    )
    parser.add_argument("--settings", default=DEFAULT_CONFIG, help="pipeline settings YAML")
    args = parser.parse_args()

    config = load_config(args.config)
    output = args.output or f"artifacts/statistics_{config['name']}.json"

    unit = load_config(args.settings).get("time_unit", "hours")
    statistics = compute_statistics(load_dataset(args.config), time_unit=unit)
    save_statistics(statistics, output)
    print(json.dumps(statistics, indent=2))
    print(f"Saved to {output}")


if __name__ == "__main__":
    main()
