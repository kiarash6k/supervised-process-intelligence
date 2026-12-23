"""Measure Random Forest sensitivity to the training seed (REQ-F39)."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.data_loading import CASE_ID, load_config
from src.evaluate import compute_errors
from src.features import load_feature_table
from src.models import build_random_forest_regressor
from src.prefixes import REMAINING_TIME
from src.seed import DEFAULT_CONFIG, load_seed

ALTERNATIVE_SEEDS = (0, 1, 7, 64, 100, 2026)


def evaluate_seed_sensitivity(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_validation: pd.DataFrame,
    y_validation: pd.Series,
    *,
    model_params: dict,
    seeds: list[int],
    time_unit: str,
) -> pd.DataFrame:
    """Fit one forest per seed and evaluate each on the same validation prefixes.

    Args:
        X_train: Training features without case identifiers or targets.
        y_train: Training remaining times.
        X_validation: Validation features in the same format.
        y_validation: Validation remaining times.
        model_params: Fixed model and preprocessing settings without random_state.
        seeds: At least two distinct seeds in evaluation order.
        time_unit: Unit of the supplied targets.

    Returns:
        One row per seed with validation MAE, RMSE and prefix count.
    """
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError("Provide at least two distinct seeds without duplicates.")
    if any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds):
        raise ValueError("Seeds must be integers between 0 and 2**32 - 1.")

    actual = y_validation.to_numpy(dtype=float)
    results = []
    for seed in seeds:
        model = build_random_forest_regressor(**model_params, random_state=seed)
        model.fit(X_train, y_train)
        predicted = np.clip(model.predict(X_validation), 0, None)
        errors = compute_errors(actual, predicted, time_unit=time_unit)
        results.append({
            "model": "random_forest",
            "set": "validation",
            "seed": seed,
            "prefixes": len(actual),
            **errors,
        })

    return pd.DataFrame(results)


def summarize_sensitivity(
    results: pd.DataFrame,
    *,
    time_unit: str = "hours",
) -> pd.DataFrame:
    """Summarize MAE and RMSE across seeds using the sample standard deviation.

    Args:
        results: Per-seed errors for a single dataset.
        time_unit: Unit used in the error column names.

    Returns:
        Mean, sample standard deviation, minimum, maximum and range per metric.
    """
    metrics = results[[f"mae_{time_unit}", f"rmse_{time_unit}"]]
    summary = metrics.agg(["mean", "std", "min", "max"]).T
    summary["range"] = summary["max"] - summary["min"]
    return summary.rename_axis("metric").reset_index()


def run_sensitivity_analysis(
    dataset_config: str | Path,
    settings_path: str | Path = DEFAULT_CONFIG,
    output_dir: str | Path = "artifacts",
    *,
    runs: int = 7,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate the configured reference seed followed by fixed alternative seeds.

    Read the saved training and validation tables from output_dir. They must
    have been generated with the same dataset and preprocessing settings.
    Run the reference seed first. If it replaces an alternative, use 42 last.

    Args:
        dataset_config: Dataset YAML with the selected model parameters.
        settings_path: Pipeline YAML containing the reference seed.
        output_dir: Directory containing the feature tables and output reports.
        runs: Number of distinct seeds to evaluate, including the reference (2 to 7).

    Returns:
        Per-seed validation errors and summary statistics, also saved as CSV files.
    """

    dataset = load_config(dataset_config)
    settings = load_config(settings_path)
    name = dataset["name"]
    time_unit = settings.get("time_unit", "hours")
    reference_seed = load_seed(settings_path)
    seeds = [reference_seed] + [seed for seed in ALTERNATIVE_SEEDS if seed != reference_seed]
    if reference_seed in ALTERNATIVE_SEEDS:
        seeds.append(42)  # The default reference is free when an alternative is used first.
    if not 2 <= runs <= len(seeds):
        raise ValueError(f"Choose between 2 and {len(seeds)} runs.")
    seeds = seeds[:runs]

    # Use the same dataset overrides and preprocessing as fit_and_save_models.
    model_params = {
        **settings["random_forest"],
        **dataset.get("hyperparameters", {}).get("random_forest", {}),
        "categorical_attributes": list(dataset.get("static_attributes") or []),
        "include_reassignment": settings["features"].get("reassignment_field") is not None,
    }

    output_dir = Path(output_dir)
    train = load_feature_table(output_dir / f"features_{name}_train.csv")
    validation = load_feature_table(output_dir / f"features_{name}_validation.csv")
    excluded = [CASE_ID, REMAINING_TIME]
    results = evaluate_seed_sensitivity(
        train.drop(columns=excluded),
        train[REMAINING_TIME],
        validation.drop(columns=excluded),
        validation[REMAINING_TIME],
        model_params=model_params,
        seeds=seeds,
        time_unit=time_unit,
    )
    results.insert(0, "dataset", name)
    summary = summarize_sensitivity(results, time_unit=time_unit)

    results.to_csv(output_dir / f"sensitivity_results_{name}.csv", index=False)
    summary.to_csv(output_dir / f"sensitivity_summary_{name}.csv", index=False)
    return results, summary


def main() -> None:
    """Run the seed sensitivity analysis for both datasets."""
    for dataset in ("helpdesk", "rabobank"):
        results, summary = run_sensitivity_analysis(f"config/{dataset}.yaml")
        print(results.to_string(index=False))
        print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
