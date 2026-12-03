"""Report prediction errors for exact prefix lengths on the test set."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.time_units import seconds_per_unit
from matplotlib.figure import Figure


def compute_errors(actual: np.ndarray, predicted: np.ndarray, *, time_unit: str = "hours") -> dict:
    """Return MAE and RMSE in the unit of the supplied observations."""
    seconds_per_unit(time_unit)
    errors = np.asarray(predicted) - np.asarray(actual)
    return {
        f"mae_{time_unit}": float(np.mean(np.abs(errors))),
        f"rmse_{time_unit}": float(np.sqrt(np.mean(errors**2))),
    }


def save_evaluation(predictions: pd.DataFrame, lengths, output: Path, name: str, *, time_unit: str = "hours") -> None:
    """Save test errors by prefix length and two plots using the final predictions."""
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
    error_fig = Figure(figsize=(9, 4), layout="constrained")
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
                   xticks=lengths, ylim=(0, None))
        scatter.scatter(group[actual_col], group[predicted_col], s=10, alpha=.4, label=model)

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
