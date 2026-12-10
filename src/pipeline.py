"""
Run the basic pipeline: from the raw event log to the errors of the models.

    python -m src.pipeline config/helpdesk.yaml
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_loading import CASE_ID, load_config, load_dataset
from src.evaluate import compute_errors, save_evaluation, save_signed_errors
from src.features import (
    build_feature_table,
    load_feature_table,
    save_feature_table,
)
from src.models import (
    build_mean_per_last_activity_predictor,
    build_mean_predictor,
    build_random_forest_regressor,
    build_ridge_regressor,
    save_model,
)
from src.prefixes import PREFIX_LENGTH, REMAINING_TIME, extract_prefixes
from src.seed import DEFAULT_CONFIG, load_seed, set_seed
from src.split import save_split_report, split_prefixes
from src.tuning import run_search

# the models are fitted on "train" only; these sets are used to measure them
EVALUATION_SETS = ("validation", "test")
# as fast as running the regressor  i guess and not much more code so GOOD
def compute_mean_for_each_activity(df: pd.DataFrame, activity_col: str) -> pd.DataFrame:
    return df.groupby(activity_col, as_index=False)[REMAINING_TIME].mean()

def prepare_feature_tables(
    dataset_config: str | Path,
    settings_path: str | Path = DEFAULT_CONFIG,
    output_dir: str | Path = "artifacts",
    *,
    partitions: tuple[str, ...] = ("train", "validation", "test"),
) -> None:
    """
    Build and save raw feature tables for the requested partitions.

    Load the event log, extract prefixes with their remaining times
    and split cases by start time. Save the split report and build
    feature tables only for the requested partitions.

    Args:
        dataset_config: Path to the dataset configuration.
        settings_path: Path to the pipeline settings.
        output_dir: Directory for the generated artifacts.
        partitions: Partitions for which to build feature tables.

    Raises:
        ValueError: If a requested partition contains no usable prefixes.
    """
    dataset = load_config(dataset_config)
    settings = load_config(settings_path)

    name = dataset["name"]
    static_attributes = list(dataset.get("static_attributes") or [])
    reassignment_field = settings["features"].get("reassignment_field")
    output_dir = Path(output_dir)

    time_unit = settings.get("time_unit", "hours")
    min_length = settings.get("prefixes", {}).get("min_length", 1)

    event_log = load_dataset(dataset_config)
    prefixes = extract_prefixes(event_log, min_length=min_length, time_unit=time_unit)
    parts, split_report = split_prefixes(event_log, prefixes, **settings["split"])
    save_split_report(split_report, output_dir / f"split_{name}.json")

    # Ensure that every partition contains usable prefixes.
    for set_name in partitions:
        part = parts[set_name]
        if part.empty:
            raise ValueError(
                f"No prefixes available in the {set_name} set "
                f"with min_length={min_length}. "
                "Check the minimum prefix length and split settings."
            )

    output_dir.mkdir(parents=True, exist_ok=True)

    for set_name in partitions:
        part = parts[set_name]
        features = build_feature_table(
            part,
            static_attributes=static_attributes,
            time_unit=time_unit,
            reassignment_field=reassignment_field,
        )

        path = output_dir / f"features_{name}_{set_name}.csv"

        save_feature_table(features, part, path)


def fit_and_save_models(
    dataset_config: str | Path,
    settings_path: str | Path,
    output_dir: str | Path,
    train: pd.DataFrame,
    *,
    selected: dict | None = None,
) -> dict:
    """Fit on training prefixes only and persist each model with its input settings.

    Search results contain the full selected parameters. For a regular run,
    dataset overrides take precedence over the shared defaults.
    """
    dataset = load_config(dataset_config)
    settings = load_config(settings_path)
    seed = load_seed(settings_path)
    set_seed(seed)
    overrides = dataset.get("hyperparameters", {}) if selected is None else selected
    params = {
        key: {**settings[key], **overrides.get(key, {})}
        for key in ("ridge", "random_forest")
    }
    params["mean_baseline"] = {"strategy": "mean"}
    attributes = list(dataset.get("static_attributes") or [])
    field = settings["features"].get("reassignment_field")
    preprocessing = {
        "categorical_attributes": attributes,
        "include_reassignment": field is not None,
    }
    models = {
        "mean_baseline": build_mean_predictor(),
        "ridge": build_ridge_regressor(**params["ridge"], **preprocessing),
        "random_forest": build_random_forest_regressor(
            **params["random_forest"], **preprocessing, random_state=seed
        ),
    }
    model_dir = Path(output_dir) / "models" / Path(dataset_config).stem
    features = train.drop(columns=[CASE_ID, REMAINING_TIME])
    config = {
        "dataset": dataset["name"],
        "time_unit": settings.get("time_unit", "hours"),
        "seed": seed,
        "min_length": settings.get("prefixes", {}).get("min_length", 1),
        "static_attributes": attributes,
        "reassignment_field": field,
        "include_reassignment": field is not None,
        "feature_columns": list(features.columns),
    }
    for name, model in models.items():
        model.fit(features, train[REMAINING_TIME])
        model_config = {**config, "model_name": name, "hyperparameters": params[name]}
        save_model(model, model_config, model_dir / f"{name}.joblib")
    return models


def run_pipeline(
    dataset_config: str | Path,
    settings_path: str | Path = DEFAULT_CONFIG,
    output_dir: str | Path = "artifacts",
) -> pd.DataFrame:
    """
    Train and evaluate the mean baseline, Ridge and Random Forest models.

    Load the event log, extract prefixes with their remaining time in the
    configured unit and split the cases by start time into training,
    validation and test sets.

    Build and save the raw feature tables for each partition, including
    case identifiers, prefix lengths and remaining times. Reload the saved
    tables and separate the input features from the targets.

    Fit all three models on the reloaded training data. All imputers, encoders
    and scalers are fitted exclusively on the training features and reused
    unchanged for validation and test predictions. Negative predictions
    are clipped to zero because remaining time cannot be negative.

    Save the fitted models, split report, feature tables, predictions, evaluation metrics
    and diagnostic plots to the output folder. Output file names include
    the dataset name.

    Args:
        dataset_config (str or Path): The configuration of the dataset (YAML).
        settings_path (str or Path): The settings of the pipeline (YAML).
        output_dir (str or Path): The folder for the output files.

    Returns:
        pd.DataFrame: The evaluation metrics, one row per model and set.

    Raises:
        ValueError: If any partition contains no usable prefixes.
    """
    dataset = load_config(dataset_config)
    settings = load_config(settings_path)

    name = dataset["name"]
    output_dir = Path(output_dir)
    time_unit = settings.get("time_unit", "hours")

    prepare_feature_tables(dataset_config, settings_path, output_dir)

    tables = {
        set_name: load_feature_table(output_dir / f"features_{name}_{set_name}.csv")
        for set_name in ("train", "validation", "test")
    }

    X = {
        set_name: table.drop(columns=[CASE_ID, REMAINING_TIME])
        for set_name, table in tables.items() if set_name in EVALUATION_SETS
    }

    y = {
        set_name: table[REMAINING_TIME]
        for set_name, table in tables.items() if set_name in EVALUATION_SETS
    }

    hyperparameters = dataset.get("hyperparameters", {})
    ridge_params = {**settings["ridge"], **hyperparameters.get("ridge", {})}
    forest_params = {**settings["random_forest"], **hyperparameters.get("random_forest", {})}

    preprocessing = {
        "categorical_attributes": static_attributes,
        "include_reassignment": reassignment_field is not None,
    }

    models = {
        "mean_baseline": build_mean_predictor(),
        "mean_per_last_activity": build_mean_per_last_activity_predictor(activity_col='last_activity'),
        "ridge": build_ridge_regressor(**ridge_params, **preprocessing),
        "random_forest": build_random_forest_regressor(**forest_params, 
                                                       **preprocessing,
                                                       random_state=seed,
                                                       )
    }

    models = fit_and_save_models(dataset_config, settings_path, output_dir, tables["train"]
                                 )
    results = []
    predictions = []
    for model_name, model in models.items():
        for set_name in EVALUATION_SETS:
            actual = y[set_name].to_numpy(dtype=float)
            predicted = np.clip(model.predict(X[set_name]), 0, None)
            results.append(
                {
                    "model": model_name,
                    "set": set_name,
                    "prefixes": len(actual),
                    **compute_errors(actual, predicted, time_unit=time_unit),
                }
            )
            predictions.append(
                pd.DataFrame(
                    {
                        "model": model_name,
                        "set": set_name,
                        "case_id": tables[set_name][CASE_ID].to_numpy(),
                        "prefix_length": tables[set_name][PREFIX_LENGTH].to_numpy(),
                        "last_activity": tables[set_name]["last_activity"].to_numpy(),
                        f"actual_{time_unit}": actual,
                        f"predicted_{time_unit}": predicted,
                    }
                )
            )

    results = pd.DataFrame(results)
    results.to_csv(output_dir / f"results_{name}.csv", index=False)
    prediction_table = pd.concat(predictions, ignore_index=True)
    prediction_table.to_csv(output_dir / f"predictions_{name}.csv", index=False)

    train_means_table = compute_mean_for_each_activity(tables["train"], "last_activity")
    all_means_table = compute_mean_for_each_activity(pd.concat(tables.values(), ignore_index=True), "last_activity")
    all_means_table.to_csv(output_dir / f"mean_per_activity_{name}.csv", index=False)
    train_means_table.to_csv(output_dir / f"mean_per_activity_train_{name}.csv", index=False)
    lengths = settings.get("evaluation", {}).get("prefix_lengths", [2, 5, 10])
    save_evaluation(prediction_table, lengths, output_dir, name, time_unit=time_unit)
    save_signed_errors(prediction_table, output_dir, name, time_unit=time_unit)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and evaluate the remaining time models on an event log."
    )
    parser.add_argument("config", help="path to the dataset configuration (YAML)")
    parser.add_argument(
        "--settings", default=DEFAULT_CONFIG, help="path to the pipeline settings"
    )
    parser.add_argument(
        "--output", default="artifacts", help="folder for the output files"
    )
    parser.add_argument(
        "--tune", action="store_true", help="run hyperparameter search on the validation set"
    )
    args = parser.parse_args()

    if args.tune:
        prepare_feature_tables(
            args.config,
            args.settings,
            args.output,
            partitions=("train", "validation"),
        )

        best_params, _ = run_search(
            args.config,
            args.settings,
            args.output,
        )

        name = load_config(args.config)["name"]
        train = load_feature_table(Path(args.output) / f"features_{name}_train.csv")
        fit_and_save_models(args.config, args.settings, args.output, train, selected=best_params)

        print("Selected hyperparameters:")
        for model_name, params in best_params.items():
            print(f"{model_name}: {params}")

        print(f"Saved to {args.output}/")
        return

    results = run_pipeline(args.config, args.settings, args.output)
    print(results.to_string(index=False, float_format=lambda value: f"{value:.1f}"))
    print(f"Saved to {args.output}/")

if __name__ == "__main__":
    main()