import numpy as np
import pandas as pd
import pytest
from matplotlib.image import imread

from src.evaluate import (
    compute_mean_for_each_activity,
    compute_signed_errors,
    save_evaluation,
    save_signed_errors,
)


def test_report_groups_by_model_and_exact_test_length(tmp_path):
    data = pd.DataFrame({
        "set": ["test", "test", "test", "validation", "test"],
        "model": ["ridge", "ridge", "ridge", "ridge", "mean_baseline"],
        "prefix_length": [2, 2, 3, 2, 2],
        "actual_hours": [10, 20, 100, 100, 10],
        "predicted_hours": [13, 16, 0, 0, 20],
    })
    save_evaluation(data, [2, 5], tmp_path, "demo")
    report = pd.read_csv(tmp_path / "errors_by_length_demo.csv").set_index(["model", "prefix_length"])
    assert len(report) == 4
    row = report.loc[("ridge", 2)]
    assert row["prefixes"] == 2
    assert row["mae_hours"] == 3.5
    assert row["rmse_hours"] == pytest.approx(np.sqrt(12.5))
    assert report.loc[("mean_baseline", 2), "mae_hours"] == 10
    assert report.loc[("ridge", 5), "prefixes"] == 0
    assert pd.isna(report.loc[("ridge", 5), "mae_hours"])
    for plot in ["errors_by_length_demo.png", "actual_vs_predicted_demo.png"]:
        assert imread(tmp_path / plot).std() > 0


def signed_error_data(unit="hours"):
    return pd.DataFrame({
        "set": ["test", "test", "test", "validation", "test"],
        "model": ["ridge", "ridge", "ridge", "ridge", "mean_baseline"],
        "prefix_length": [2, 2, 3, 2, 2],
        "last_activity": ["A", "B", "A", "A", "A"],
        f"actual_{unit}": [100, 100, 100, 100, 100],
        f"predicted_{unit}": [120, 90, 70, 0, 150],
    })


def test_signed_error_is_predicted_minus_actual_per_model_and_length():
    table = compute_signed_errors(signed_error_data(), "prefix_length")
    table = table.set_index(["model", "prefix_length"])
    assert len(table) == 3  # the validation row is not counted
    assert table.loc[("ridge", 2), "prefixes"] == 2
    assert table.loc[("ridge", 2), "mean_signed_error_hours"] == 5  # (+20 and -10) / 2
    assert table.loc[("ridge", 3), "mean_signed_error_hours"] == -30  # too low
    assert table.loc[("mean_baseline", 2), "mean_signed_error_hours"] == 50  # too high


def test_signed_error_by_last_activity_and_day_unit():
    table = compute_signed_errors(signed_error_data("days"), "last_activity", time_unit="days")
    table = table.set_index(["model", "last_activity"])
    assert table.loc[("ridge", "A"), "prefixes"] == 2
    assert table.loc[("ridge", "A"), "mean_signed_error_days"] == -5  # (+20 and -30) / 2
    assert table.loc[("ridge", "B"), "mean_signed_error_days"] == -10
    assert table.loc[("mean_baseline", "A"), "mean_signed_error_days"] == 50


def test_signed_error_files_are_saved(tmp_path):
    save_signed_errors(signed_error_data(), tmp_path, "demo")
    by_length = pd.read_csv(tmp_path / "signed_error_by_length_demo.csv")
    by_activity = pd.read_csv(tmp_path / "signed_error_by_activity_demo.csv")
    assert list(by_length.columns) == ["model", "prefix_length", "prefixes", "mean_signed_error_hours"]
    assert list(by_activity.columns) == ["model", "last_activity", "prefixes", "mean_signed_error_hours"]
    assert len(by_length) == 3
    assert len(by_activity) == 3


@pytest.mark.parametrize("unit", ["hours", "days"])
def test_mean_remaining_time_per_activity_states_the_unit(unit):
    table = pd.DataFrame({
        "last_activity": ["Close", "Open", "Open"],
        "remaining_time": [0.0, 10.0, 20.0],
    })
    result = compute_mean_for_each_activity(table, "last_activity", time_unit=unit)
    assert result["last_activity"].tolist() == ["Close", "Open"]
    assert result[f"mean_remaining_time_{unit}"].tolist() == [0.0, 15.0]
