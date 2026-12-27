"""
Time every stage of the pipeline and the prediction of one new case (REQ-N12).

Run from the repository root, with the logs in data/. In Docker with 8 GB:

    docker build -t spi-pipeline .
    docker run --rm --memory 8g --user "$(id -u):$(id -g)" -v "$(pwd):/app" \\
        spi-pipeline python -m checks.measure_stages config/helpdesk.yaml 3

Without Docker: python -m checks.measure_stages config/helpdesk.yaml 3

The last argument is the number of repetitions; the median is reported.
Writes artifacts/stages_<name>.json.
"""

import json
import resource
import statistics
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data_loading import CASE_ID, load_config, load_dataset
from src.features import build_feature_table, load_feature_table, save_feature_table
from src.models import (
    build_mean_per_last_activity_predictor,
    build_mean_predictor,
    build_random_forest_regressor,
    build_ridge_regressor,
    load_model,
    save_model,
)
from src.prefixes import REMAINING_TIME, extract_prefixes
from src.split import split_prefixes

times: dict[str, list[float]] = {}


def timed(stage: str, function: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """
    Call the function and record its wall time under the name of the stage.

    Args:
        stage: Name under which the time is recorded.
        function: The function to measure.
        *args: Its positional arguments.
        **kwargs: Its keyword arguments.

    Returns:
        The return value of the function.
    """
    start = time.perf_counter()
    result = function(*args, **kwargs)
    times.setdefault(stage, []).append(time.perf_counter() - start)
    return result


def build_features(
    parts: dict[str, pd.DataFrame], options: dict[str, Any]
) -> dict[str, pd.DataFrame]:
    """
    Build the feature table of every set.

    Args:
        parts: The prefixes of each set, by set name.
        options: The keyword arguments of build_feature_table.

    Returns:
        The feature table of each set, by set name.
    """
    return {s: build_feature_table(p, **options) for s, p in parts.items()}


def store(
    raw: dict[str, pd.DataFrame], parts: dict[str, pd.DataFrame], folder: Path
) -> dict[str, pd.DataFrame]:
    """
    Save the feature tables and load them again, as the pipeline does.

    Args:
        raw: The feature table of each set, by set name.
        parts: The prefixes of each set, by set name.
        folder: Directory for the CSV files.

    Returns:
        The reloaded feature table of each set, by set name.
    """
    for s, table in raw.items():
        save_feature_table(table, parts[s], folder / f"{s}.csv")
    return {s: load_feature_table(folder / f"{s}.csv") for s in raw}


def predict_sets(model: Any, sets: list[pd.DataFrame]) -> list[np.ndarray]:
    """
    Predict every given set.

    Args:
        model: A fitted model.
        sets: The feature tables to predict.

    Returns:
        The predictions of each table, in the same order.
    """
    return [model.predict(data) for data in sets]


def predict_one(
    artifact: dict[str, Any], events: list[dict[str, Any]], options: dict[str, Any]
) -> np.ndarray:
    """
    Build the features of one running case and predict it.

    Args:
        artifact: A loaded model artifact.
        events: The events of the running case, oldest first.
        options: The keyword arguments of build_feature_table.

    Returns:
        An array with the predicted remaining time of the case.
    """
    row = build_feature_table(pd.DataFrame([{"events": events}]), **options)
    return artifact["model"].predict(row)


def main() -> None:
    """Measure the configuration given on the command line and write the report."""
    config_path, repetitions = sys.argv[1], int(sys.argv[2])
    dataset = load_config(config_path)
    settings = load_config("config/pipeline.yaml")
    name, seed = dataset["name"], settings["seed"]
    static = list(dataset.get("static_attributes") or [])
    field = settings["features"].get("reassignment_field")
    params = {k: {**settings[k], **dataset.get("hyperparameters", {}).get(k, {})}
              for k in ("ridge", "random_forest")}
    options = {"static_attributes": static, "time_unit": settings["time_unit"], "reassignment_field": field}

    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)

        # The whole pipeline, as the README runs it.
        for _ in range(repetitions):
            timed("whole pipeline", subprocess.run,
                  [sys.executable, "-m", "src.pipeline", config_path, "--output", str(folder / "out")],
                  check=True, capture_output=True)
        # ru_maxrss is in bytes on macOS and in kilobytes on Linux.
        peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        peak_mb = peak / (1024**2 if sys.platform == "darwin" else 1024)

        for _ in range(repetitions):
            log = timed("loading and preprocessing", load_dataset, config_path)
            prefixes = timed("prefix generation", extract_prefixes, log,
                             min_length=settings["prefixes"]["min_length"], time_unit=settings["time_unit"])
            parts, _report = timed("split", split_prefixes, log, prefixes, **settings["split"])

            raw = timed("feature extraction", build_features, parts, options)
            tables = timed("saving and reloading the features", store, raw, parts, folder)
            train = tables["train"]
            x = train.drop(columns=[CASE_ID, REMAINING_TIME])
            preprocessing = {"categorical_attributes": static, "include_reassignment": field is not None}
            models = {
                "mean": build_mean_predictor(),
                "mean per last activity": build_mean_per_last_activity_predictor(activity_col="last_activity"),
                "Ridge": build_ridge_regressor(**params["ridge"], **preprocessing),
                "Random Forest": build_random_forest_regressor(**params["random_forest"], **preprocessing,
                                                               random_state=seed),
            }
            for label, model in models.items():
                timed(f"training: {label}", model.fit, x, train[REMAINING_TIME])
            for label, model in models.items():
                data = [tables[s].drop(columns=[CASE_ID, REMAINING_TIME]) for s in ("validation", "test")]
                timed(f"prediction of validation and test: {label}", predict_sets, model, data)

        # One new running case: the first three events of the first case with four or more.
        raw_log = pd.read_csv(dataset["path"], sep=dataset.get("csv_separator", ","), dtype=str)
        case_column = dataset["columns"]["case_id"]
        sizes = raw_log.groupby(case_column, sort=False).size()
        case_id = sizes[sizes >= 4].index[0]
        one_case = log[log[CASE_ID].astype(str) == str(case_id)].head(3)
        events = one_case.drop(columns=[CASE_ID]).to_dict(orient="records")
        raw_log[raw_log[case_column] == case_id].head(3).to_csv(
            folder / "case.csv", index=False, sep=dataset.get("csv_separator", ","))

        for label, model in models.items():
            path = folder / "model.joblib"
            save_model(model, {"model_name": label}, path)
            artifact = load_model(path)
            for _ in range(20):
                timed(f"one new case, model already loaded: {label}", predict_one, artifact, events, options)

        model_file = folder / "out" / "models" / Path(config_path).stem / "random_forest.joblib"
        output_file = folder / "prediction" / "predictions.csv"
        for _ in range(3):
            output_file.unlink(missing_ok=True)  # every run has to write its own file
            timed("one new case, command line with Random Forest", subprocess.run,
                  [sys.executable, "-m", "src.predict_remaining_time", str(model_file),
                   str(folder / "case.csv"), str(folder / "prediction")], check=True, capture_output=True)
            assert output_file.exists()

    result = {
        "dataset": name,
        "repetitions": repetitions,
        "peak_memory_mb": round(peak_mb),
        "seconds": {stage: round(statistics.median(values), 4) for stage, values in times.items()},
    }
    print(json.dumps(result, indent=2))
    Path("artifacts", f"stages_{name}.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
