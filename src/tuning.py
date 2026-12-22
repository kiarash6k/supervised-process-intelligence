"""Hyperparameters grid search."""

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import Pipeline

from src.data_loading import CASE_ID, load_config
from src.evaluate import compute_errors
from src.features import load_feature_table
from src.models import (
    build_random_forest_regressor,
    build_ridge_regressor,
)
from src.prefixes import REMAINING_TIME
from src.seed import DEFAULT_CONFIG, load_seed, set_seed

model_builders = {
    "ridge": build_ridge_regressor,
    "random_forest": build_random_forest_regressor,
}

def save_search_results(best_params: dict,
                        results: pd.DataFrame,
                        output_dir: str | Path,
                        name: str,
                        *,
                        metric: str,
                        time_unit: str,
                        seed: int,
                    ) -> None:
    """
    Save the grid search results and selected hyperparameters.

    Write all tested configurations and their training and validation
    errors to a CSV file and the selected model configurations to a
    JSON file.

    Args:
        best_params: Selected hyperparameters for each model.
        results: All tested combinations and their training and
            validation MAE and RMSE.
        output_dir: Directory for the output files.
        name: Dataset name.
        metric: Validation metric used for hyperparameter selection.
        time_unit: Unit of the training and validation errors.
        seed: Random seed used during the search.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results.to_csv(output_dir / f"tuning_results_{name}.csv", index=False)

    report = {
        "dataset": name,
        "selection_metric": metric,
        "time_unit": time_unit,
        "seed": seed,
        "best_params": best_params,
    }

    path = output_dir / f"best_params_{name}.json"

    with path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, allow_nan=False)


def search_hyperparameters(model_builder: Callable[..., Pipeline],
                           base_params: dict,
                           param_grid: dict,
                           X_train: pd.DataFrame,
                           y_train: pd.Series,
                           X_validation: pd.DataFrame,
                           y_validation: pd.Series,
                           *,
                           metric: str,
                           time_unit: str,
                           ) -> tuple[dict, pd.DataFrame]:
    """
    Select hyperparameters using an exhaustive grid search.

    Fit each candidate once on the training set and compute MAE and
    RMSE on both the training and validation sets using the fitted
    model. Training errors are recorded for the analysis of potential
    overfitting and underfitting.

    Select the configuration with the lowest value of the specified
    validation metric. In case of a tie, keep the first configuration
    encountered.

    Args:
        model_builder: Function that builds a regression pipeline.
        base_params: Fixed model and preprocessing parameters.
        param_grid: Hyperparameter values to evaluate.
        X_train: Training features.
        y_train: Training remaining-time targets.
        X_validation: Validation features.
        y_validation: Validation remaining-time targets.
        metric: Validation metric to minimize, either mae or rmse.
        time_unit: Unit of the remaining-time targets.

    Returns:
        tuple: The best grid parameters and a DataFrame containing
            all tested combinations and their training and validation
            MAE and RMSE.

    Raises:
        ValueError: If the selection metric is unsupported or no
            configuration produces a finite validation score.
    """

    if metric not in {"mae", "rmse"}:
         raise ValueError(f"Unsupported selection metric: {metric}")
    
    results = []
    metric_column = f"{metric}_{time_unit}"
    best_score = float("inf")
    best_params = None

    for candidate in ParameterGrid(param_grid):
        params = {**base_params, **candidate}

        model = model_builder(**params)

        model.fit(X_train, y_train)
        train_predicted = np.clip(model.predict(X_train), 0, None)

        train_errors = compute_errors(
            y_train.to_numpy(dtype=float),
            train_predicted,
            time_unit=time_unit,
        )
        train_errors = {
            f"train_{key}": value
            for key, value in train_errors.items()
        }

        predicted = np.clip(model.predict(X_validation), 0, None)

        errors = compute_errors(
            y_validation.to_numpy(dtype=float),
            predicted,
            time_unit=time_unit,
        )

        score = errors[metric_column]

        if score < best_score:
            best_score = score
            best_params = candidate.copy()

        results.append({**candidate, **train_errors, **errors})

    if best_params is None:
        raise ValueError("No configuration produced a finite score.")

    return best_params, pd.DataFrame(results)


def run_search(dataset_config: str | Path,
               settings_path: str | Path = DEFAULT_CONFIG,
               output_dir: str | Path = "artifacts",
               ) -> tuple[dict, pd.DataFrame]:
    """
    Run grid search for Ridge and Random Forest regression.

    Load the saved training and validation feature tables and compute
    training and validation errors for each hyperparameter configuration.
    Select the best hyperparameters for each model using only the
    specified validation metric. The test set is excluded from the
    entire search.

    Save the selected configurations and all training and validation
    metrics for subsequent analysis of the generalization gap.

    Args:
        dataset_config: Path to the dataset configuration.
        settings_path: Path to the pipeline settings.
        output_dir: Directory containing the saved feature tables
            and destination for the search results.

    Returns:
        tuple: The selected model configurations and a DataFrame
            containing all tested combinations and their training
            and validation MAE and RMSE.
    """
    
    dataset = load_config(dataset_config)
    settings = load_config(settings_path)

    seed = load_seed(settings_path)
    set_seed(seed)

    output_dir = Path(output_dir)
    name = dataset["name"]

    static_attributes = list(dataset.get("static_attributes") or [])
    reassignment_field = settings["features"].get("reassignment_field")

    search_settings = settings["grid_search"]
    metric = search_settings["metric"]
    time_unit = settings["time_unit"]

    tables = {
        set_name: load_feature_table(output_dir / f"features_{name}_{set_name}.csv")
        for set_name in ("train", "validation")
    }

    X = {
        set_name: table.drop(columns=[CASE_ID, REMAINING_TIME])
        for set_name, table in tables.items()
    }

    y = {
        set_name: table[REMAINING_TIME]
        for set_name, table in tables.items()
    }

    preprocessing = {
        "categorical_attributes": static_attributes,
        "include_reassignment": reassignment_field is not None,
    }

    best_params = {}
    all_results = []

    for model_name, builder in model_builders.items():
        base_params = {**settings[model_name], **preprocessing}

        if model_name == "random_forest":
            base_params["random_state"] = seed

        best, results = search_hyperparameters(
            model_builder=builder,
            base_params=base_params,
            param_grid=search_settings[model_name],
            X_train=X["train"],
            y_train=y["train"],
            X_validation=X["validation"],
            y_validation=y["validation"],
            metric=metric,
            time_unit=time_unit,
        )

        best_params[model_name] = {**settings[model_name], **best}

        results.insert(0, "model", model_name)
        all_results.append(results)

    results = pd.concat(all_results, ignore_index=True)

    save_search_results(
        best_params,
        results,
        output_dir,
        name,
        metric=metric,
        time_unit=time_unit,
        seed=seed,
    )

    return best_params, results