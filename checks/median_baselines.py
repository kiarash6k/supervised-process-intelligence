"""
Compare the models with median baselines on the test set (additional check).

Run from the repository root, with the logs in data/:

    python -m checks.median_baselines

The mean is the best constant for the squared error, but the median is the best
constant for the absolute error. This script fits both median baselines on the
training prefixes only, exactly like the mean baselines of the pipeline, and
measures them on the validation and test prefixes of the same split.
Writes artifacts/median_baselines.csv.
"""

import numpy as np
import pandas as pd

from src.data_loading import ACTIVITY, load_config, load_dataset
from src.prefixes import EVENTS, REMAINING_TIME, extract_prefixes
from src.split import split_prefixes


def main() -> None:
    """Fit the median baselines of both logs, print their errors and write the table."""
    settings = load_config("config/pipeline.yaml")
    rows = []
    for name in ("helpdesk", "rabobank"):
        log = load_dataset(f"config/{name}.yaml")
        prefixes = extract_prefixes(log, min_length=settings["prefixes"]["min_length"],
                                    time_unit=settings["time_unit"])
        parts, _ = split_prefixes(log, prefixes, **settings["split"])
        last = {s: part[EVENTS].map(lambda events: events[-1][ACTIVITY]) for s, part in parts.items()}
        train = parts["train"][REMAINING_TIME]
        by_activity = train.groupby(last["train"]).median()
        for split in ("validation", "test"):
            actual = parts[split][REMAINING_TIME].to_numpy()
            for model, predicted in [
                ("median", np.full(len(actual), train.median())),
                ("median per last activity", last[split].map(by_activity).fillna(train.median()).to_numpy()),
                ("always zero", np.zeros(len(actual))),
            ]:
                error = predicted - actual
                rows.append({"log": name, "set": split, "model": model, "mae": np.abs(error).mean(),
                             "rmse": np.sqrt(np.mean(error**2))})
                if split == "test":
                    for length in settings["evaluation"]["prefix_lengths"]:
                        part = error[parts[split]["prefix_length"].to_numpy() == length]
                        rows.append({"log": name, "set": f"test length {length}", "model": model,
                                     "mae": np.abs(part).mean(), "rmse": np.sqrt(np.mean(part**2))})
        print(f"{name}: training median {train.median():.1f} h")
        for split in ("validation", "test"):
            part = parts[split][REMAINING_TIME]
            print(f"{name}: {split} actual mean {part.mean():.1f} h, median {part.median():.1f} h")

    result = pd.DataFrame(rows)
    result.to_csv("artifacts/median_baselines.csv", index=False)
    print(result.to_string(index=False, float_format=lambda v: f"{v:.1f}"))


if __name__ == "__main__":
    main()
