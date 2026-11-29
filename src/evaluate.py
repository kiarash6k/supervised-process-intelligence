"""Report prediction errors for exact prefix lengths on the test set."""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure


def compute_errors(actual: np.ndarray, predicted: np.ndarray) -> dict:
    """Return MAE and RMSE in hours for aligned observations."""
    errors = np.asarray(predicted) - np.asarray(actual)
    return {
        "mae_hours": float(np.mean(np.abs(errors))),
        "rmse_hours": float(np.sqrt(np.mean(errors**2))),
    }


def save_evaluation(predictions: pd.DataFrame, lengths, output: Path, name: str) -> None:
    """Save test errors by prefix length and two plots using the final predictions."""
    if not lengths or any(type(k) is not int or k < 1 for k in lengths):
        raise ValueError("prefix_lengths must contain positive integers.")
    if len(set(lengths)) != len(lengths):
        raise ValueError("prefix_lengths must be distinct.")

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
                compute_errors(subset["actual_hours"], subset["predicted_hours"])
                if len(subset) else {"mae_hours": np.nan, "rmse_hours": np.nan}
            )
            rows.append({"model": model, "prefix_length": length, "prefixes": len(subset), **errors})
            metrics.append(errors)
        for ax, key in zip(axes, ("mae_hours", "rmse_hours")):
            ax.plot(lengths, [row[key] for row in metrics], marker="o", label=model)
            ax.set(xlabel="Observed events in prefix", ylabel=key.split("_")[0].upper() + " (hours)",
                   xticks=lengths, ylim=(0, None))
        scatter.scatter(group["actual_hours"], group["predicted_hours"], s=10, alpha=.4, label=model)

    axes[0].legend()
    error_fig.suptitle("Test error by exact prefix length")
    upper = max(1, test[["actual_hours", "predicted_hours"]].max().max())
    scatter.plot([0, upper], [0, upper], linestyle="--", color="gray", label="Perfect prediction")
    scatter.set(xlabel="Actual remaining time (hours)", ylabel="Predicted remaining time (hours)",
                title="Test prefixes", aspect="equal")
    scatter.legend()
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output / f"errors_by_length_{name}.csv", index=False)
    error_fig.savefig(output / f"errors_by_length_{name}.png", dpi=160)
    scatter_fig.savefig(output / f"actual_vs_predicted_{name}.png", dpi=160)
