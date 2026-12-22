"""Evaluation: errors of the predictions, comparison tables and plots."""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from src.prefixes import REMAINING_TIME
from src.time_units import seconds_per_unit


def compute_errors(actual: np.ndarray, predicted: np.ndarray, *, time_unit: str = "hours") -> dict:
    """
    Compute the mean absolute error and the root mean squared error (REQ-F32).

    Args:
        actual (np.ndarray): The true remaining times.
        predicted (np.ndarray): The predicted remaining times, in the same order.
        time_unit (str): The unit of both arrays, "hours" or "days". It is only used
            for the names of the results; the values are not converted.

    Returns:
        dict: The two errors as mae_<unit> and rmse_<unit>.

    Raises:
        ValueError: If the time unit is unsupported.
    """
    seconds_per_unit(time_unit)
    errors = np.asarray(predicted) - np.asarray(actual)
    return {
        f"mae_{time_unit}": float(np.mean(np.abs(errors))),
        f"rmse_{time_unit}": float(np.sqrt(np.mean(errors**2))),
    }


def compute_signed_errors(predictions: pd.DataFrame, group_column: str, *, time_unit: str = "hours") -> pd.DataFrame:
    """
    Compute the mean signed error of the test predictions per model and group (REQ-F36).

    The signed error is the predicted minus the actual remaining time. A positive
    mean means that the model predicts too much time on average (too high), a
    negative mean that it predicts too little time (too low).

    Args:
        predictions (pd.DataFrame): The prediction table of the pipeline, with the
            columns "set", "model", the group column, actual_<unit> and predicted_<unit>.
        group_column (str): The column to group by, for example "prefix_length"
            or "last_activity".
        time_unit (str): The unit of the durations, "hours" or "days".

    Returns:
        pd.DataFrame: One row per model and group, sorted by model and group, with
            the number of test prefixes and mean_signed_error_<unit>.
    """
    seconds_per_unit(time_unit)
    test = predictions.loc[predictions["set"] == "test"]
    signed = test[f"predicted_{time_unit}"] - test[f"actual_{time_unit}"]
    grouped = signed.groupby([test["model"], test[group_column]])
    table = grouped.agg(prefixes="count", **{f"mean_signed_error_{time_unit}": "mean"})
    return table.reset_index()


def compute_mean_for_each_activity(df: pd.DataFrame, activity_col: str, *, time_unit: str = "hours") -> pd.DataFrame:
    """
    Compute the mean remaining time of the prefixes with the same activity.

    Args:
        df (pd.DataFrame): A feature table with the activity and REMAINING_TIME columns.
        activity_col (str): The column to group by, for example "last_activity".
        time_unit (str): The unit of the remaining times, "hours" or "days".

    Returns:
        pd.DataFrame: One row per activity with mean_remaining_time_<unit>.

    Raises:
        ValueError: If the time unit is unsupported.
    """
    seconds_per_unit(time_unit)
    table = df.groupby(activity_col, as_index=False)[REMAINING_TIME].mean()
    return table.rename(columns={REMAINING_TIME: f"mean_{REMAINING_TIME}_{time_unit}"})


def save_signed_errors(predictions: pd.DataFrame, output: Path, name: str, *, time_unit: str = "hours") -> None:
    """
    Save the mean signed test error by prefix length and by last activity (REQ-F36).

    Writes signed_error_by_length_<name>.csv and signed_error_by_activity_<name>.csv.

    Args:
        predictions (pd.DataFrame): The prediction table of the pipeline (see
            compute_signed_errors).
        output (Path): The folder for the two files; it is created if needed.
        name (str): The name of the dataset, used in the file names.
        time_unit (str): The unit of the durations, "hours" or "days".
    """
    output.mkdir(parents=True, exist_ok=True)
    for column, file_part in (("prefix_length", "length"), ("last_activity", "activity")):
        table = compute_signed_errors(predictions, column, time_unit=time_unit)
        table.to_csv(output / f"signed_error_by_{file_part}_{name}.csv", index=False)


def save_evaluation(predictions: pd.DataFrame, lengths: list[int], output: Path, name: str, *, time_unit: str = "hours") -> None:
    """
    Save the test errors by prefix length and two plots (REQ-F33 to REQ-F35).

    Writes errors_by_length_<name>.csv, errors_by_length_<name>.png and
    actual_vs_predicted_<name>.png.

    Args:
        predictions (pd.DataFrame): The prediction table of the pipeline, with the
            columns "set", "model", "prefix_length", actual_<unit> and predicted_<unit>.
        lengths (list[int]): The exact prefix lengths to report. A length without
            test prefixes gets the count zero and empty errors.
        output (Path): The folder for the files; it is created if needed.
        name (str): The name of the dataset, used in the file names.
        time_unit (str): The unit of the durations, "hours" or "days".

    Raises:
        ValueError: If the lengths are empty, not positive or not distinct, or if
            the time unit is unsupported.
    """
    if not lengths or any(type(k) is not int or k < 1 for k in lengths):
        raise ValueError("prefix_lengths must contain positive integers.")
    if len(set(lengths)) != len(lengths):
        raise ValueError("prefix_lengths must be distinct.")

    seconds_per_unit(time_unit)
    actual_col = f"actual_{time_unit}"
    predicted_col = f"predicted_{time_unit}"
    lengths = sorted(lengths)
    test = predictions.loc[predictions["set"] == "test"]
    rows = []
    error_fig = Figure(figsize=(11, 5), layout="constrained")
    axes = error_fig.subplots(1, 2)
    scatter_fig = Figure(figsize=(6, 5), layout="constrained")
    scatter = scatter_fig.subplots()
    for model, group in test.groupby("model", sort=False):
        metrics = []
        for length in lengths:
            subset = group.loc[group["prefix_length"] == length]
            errors = (
                compute_errors(subset[actual_col], subset[predicted_col], time_unit=time_unit)
                if len(subset) else {f"mae_{time_unit}": np.nan, f"rmse_{time_unit}": np.nan}
            )
            rows.append({"model": model, "prefix_length": length, "prefixes": len(subset), **errors})
            metrics.append(errors)
        for ax, key in zip(axes, (f"mae_{time_unit}", f"rmse_{time_unit}")):
            ax.plot(lengths, [row[key] for row in metrics], marker="o", label=model)
            ax.set(xlabel="Observed events in prefix", ylabel=key.split("_")[0].upper() + f" ({time_unit})",
                   xticks=lengths)
        scatter.scatter(group[actual_col], group[predicted_col], s=10, alpha=.4, label=model)

    for ax in axes:
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", alpha=0.3)

    axes[0].legend()
    error_fig.suptitle("Test error by exact prefix length")
    upper = max(1, test[[actual_col, predicted_col]].max().max())
    scatter.plot([0, upper], [0, upper], linestyle="--", color="gray", label="Perfect prediction")
    scatter.set(xlabel=f"Actual remaining time ({time_unit})", ylabel=f"Predicted remaining time ({time_unit})",
                title="Test prefixes", aspect="equal")
    scatter.legend()
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output / f"errors_by_length_{name}.csv", index=False)
    error_fig.savefig(output / f"errors_by_length_{name}.png", dpi=160)
    scatter_fig.savefig(output / f"actual_vs_predicted_{name}.png", dpi=160)
