"""Check unit conversion and exported results across the pipeline."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from matplotlib.figure import Figure

from src import explore
from src.pipeline import run_pipeline
from src.prefixes import REMAINING_TIME, extract_prefixes
from src.time_units import seconds_per_unit


@pytest.mark.parametrize("unit", ["minutes", None, 24, []])
def test_invalid_unit(unit):
    with pytest.raises(ValueError, match="time_unit"):
        seconds_per_unit(unit)


def test_prefix_conversion(synthetic_log):
    hours = extract_prefixes(synthetic_log)
    days = extract_prefixes(synthetic_log, time_unit="days")
    assert hours[REMAINING_TIME].iloc[0] == 72
    np.testing.assert_allclose(hours[REMAINING_TIME], 24 * days[REMAINING_TIME])


@pytest.mark.parametrize("unit, factor", [("hours", 1), ("days", 24)])
def test_configured_outputs(unit, factor, tmp_path, monkeypatch, synthetic_log):
    config = yaml.safe_load(Path("config/pipeline.yaml").read_text())
    config["time_unit"] = unit
    settings = tmp_path / "settings.yaml"
    settings.write_text(yaml.safe_dump(config))
    dataset = "tests/data/synthetic.yaml"
    labels = set()
    save = Figure.savefig

    def capture(figure, *args, **kwargs):
        for ax in figure.axes:
            labels.update([ax.get_xlabel(), ax.get_ylabel()])
        return save(figure, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", capture)
    run_pipeline(dataset, settings_path=settings, output_dir=tmp_path)
    for label in ("MAE", "RMSE", "Actual remaining time", "Predicted remaining time"):
        assert f"{label} ({unit})" in labels

    predictions = pd.read_csv(tmp_path / "predictions_synthetic.csv")
    baseline = predictions[predictions["model"] == "mean_baseline"]
    np.testing.assert_allclose(baseline[f"predicted_{unit}"], 48 / factor)
    test = baseline[baseline["set"] == "test"]
    errors = test[f"actual_{unit}"] - 48 / factor
    results = pd.read_csv(tmp_path / "results_synthetic.csv").set_index(["model", "set"])
    row = results.loc[("mean_baseline", "test")]
    assert row[f"mae_{unit}"] == pytest.approx(errors.abs().mean())
    assert row[f"rmse_{unit}"] == pytest.approx(np.sqrt((errors ** 2).mean()))
    lengths = pd.read_csv(tmp_path / "errors_by_length_synthetic.csv")
    assert lengths.loc[lengths["prefix_length"] == 5, f"mae_{unit}"].isna().all()
    assert f"rmse_{unit}" in lengths

    output = tmp_path / "statistics.json"
    monkeypatch.setattr(sys, "argv", [
        "explore", dataset, "--settings", str(settings), "--output", str(output)
    ])
    explore.main()
    duration = json.loads(output.read_text())[f"case_duration_{unit}"]
    expected = explore.compute_statistics(synthetic_log)["case_duration_hours"]
    for key, value in expected.items():
        assert duration[key] == pytest.approx(value / factor)
