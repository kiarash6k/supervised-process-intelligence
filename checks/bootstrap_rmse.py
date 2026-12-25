"""
Check the test errors over samples of cases (REQ-F39, ticket 115).

Run from the repository root. It reads artifacts/predictions_<name>.csv, so the
committed files are enough and no event log is needed:

    python -m checks.bootstrap_rmse

The test cases are drawn with replacement (bootstrap over cases, so that all prefixes
of a case stay together), 1000 times with the seed of config/pipeline.yaml. All models
are measured on the same samples. Writes artifacts/bootstrap_<name>.csv.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src.seed import load_seed

SAMPLES = 1000
MODELS = ["mean_baseline", "mean_per_last_activity", "ridge", "random_forest"]
OUT = Path("artifacts")


def main() -> None:
    """Resample the test cases of both logs, print the errors and write one table per log."""
    for name in ("helpdesk", "rabobank"):
        table = pd.read_csv(f"artifacts/predictions_{name}.csv", dtype={"case_id": str})
        table = table[table["set"] == "test"].copy()
        error = table["predicted_hours"] - table["actual_hours"]
        table["absolute"], table["squared"] = error.abs(), error**2
        cases = np.sort(table["case_id"].unique())
        rng = np.random.default_rng(load_seed())
        # How often each case is drawn in each sample: one row per sample.
        draws = rng.multinomial(len(cases), np.full(len(cases), 1 / len(cases)), size=SAMPLES)

        rows, rmse = [], {}
        for length in ("all", 2, 5, 10):
            part = table if length == "all" else table[table["prefix_length"] == length]
            for model in MODELS:
                sums = (part[part["model"] == model]
                        .groupby("case_id")[["absolute", "squared"]]
                        .agg(["sum", "count"])
                        .reindex(cases, fill_value=0))
                count = draws @ sums[("absolute", "count")].to_numpy()
                keep = count > 0
                mae = (draws @ sums[("absolute", "sum")].to_numpy())[keep] / count[keep]
                root = np.sqrt((draws @ sums[("squared", "sum")].to_numpy())[keep] / count[keep])
                rmse[(length, model)] = root
                rows.append({
                    "length": length, "model": model,
                    "cases": int((sums[("absolute", "count")] > 0).sum()),
                    "mae_mean": mae.mean(), "mae_low": np.quantile(mae, 0.025), "mae_high": np.quantile(mae, 0.975),
                    "rmse_mean": root.mean(), "rmse_low": np.quantile(root, 0.025), "rmse_high": np.quantile(root, 0.975),
                })
        result = pd.DataFrame(rows)
        result.to_csv(OUT / f"bootstrap_{name}.csv", index=False)
        print(f"== {name}")
        print(result.to_string(index=False, float_format=lambda v: f"{v:.1f}"))
        for length in ("all", 2, 5, 10):
            forest = rmse[(length, "random_forest")]
            for other in MODELS[:3]:
                if len(forest) == len(rmse[(length, other)]):
                    print(f"length {length}: forest RMSE above {other} in "
                          f"{(forest > rmse[(length, other)]).mean():.1%} of the samples")


if __name__ == "__main__":
    main()
