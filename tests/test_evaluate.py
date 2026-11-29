import numpy as np
import pandas as pd
import pytest
from matplotlib.image import imread

from src.evaluate import save_evaluation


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