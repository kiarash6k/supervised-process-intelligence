import numpy as np
import pandas as pd
import pytest

from src.explain import feature_importance, main, save_feature_importance
from src.features import build_feature_table
from src.models import build_mean_predictor, build_ridge_regressor, save_model
from src.prefixes import REMAINING_TIME, extract_prefixes


@pytest.fixture
def ridge_model(synthetic_log):
    prefixes = extract_prefixes(synthetic_log)
    features = build_feature_table(prefixes, static_attributes=["customer"])
    model = build_ridge_regressor(alpha=1.0, categorical_attributes=["customer"])
    return model.fit(features, prefixes[REMAINING_TIME])


def test_feature_importance_matches_transformed_features(tmp_path, ridge_model):
    path = tmp_path / "ridge.joblib"
    save_model(ridge_model, {"model_name": "ridge"}, path)
    result = feature_importance(path)

    names = ridge_model.named_steps["preprocess"].get_feature_names_out()
    coefficients = ridge_model.named_steps["regressor"].coef_
    assert result.columns.tolist() == ["feature", "coefficient", "absolute_coefficient"]
    assert result["feature"].is_unique
    assert set(result["feature"]) == set(names)
    # Restore preprocessing order to check each signed coefficient after sorting.
    actual = result.set_index("feature").loc[names, "coefficient"]
    np.testing.assert_allclose(actual, coefficients)


def test_feature_importance_sorts_by_magnitude(tmp_path, ridge_model):
    path = tmp_path / "ridge.joblib"
    save_model(ridge_model, {"model_name": "ridge"}, path)
    result = feature_importance(str(path))

    assert result["coefficient"].min() < 0 < result["coefficient"].max()
    np.testing.assert_allclose(result["absolute_coefficient"], result["coefficient"].abs())
    assert result["absolute_coefficient"].is_monotonic_decreasing


def test_feature_importance_rejects_non_ridge(tmp_path):
    path = tmp_path / "mean.joblib"
    model = build_mean_predictor().fit([[1], [2]], [10, 20])
    save_model(model, {"model_name": "mean"}, path)
    with pytest.raises(ValueError, match="Ridge"):
        feature_importance(path)


def test_save_feature_importance_creates_directory_and_preserves_table(tmp_path):
    table = pd.DataFrame({
        "feature": ["numeric__elapsed_time", "category__last_activity_Open"],
        "coefficient": [-3.5, 1.0],
        "absolute_coefficient": [3.5, 1.0],
    })
    path = tmp_path / "results" / "importance.csv"
    save_feature_importance(table, path)
    pd.testing.assert_frame_equal(pd.read_csv(path), table)


def test_main_explains_both_saved_models(tmp_path, monkeypatch, ridge_model):
    monkeypatch.chdir(tmp_path)
    artifacts = tmp_path / "artifacts"
    expected = {}
    for dataset, factor in [("helpdesk", 1.0), ("rabobank", 2.0)]:
        # Use distinct coefficients so that mixing up the two paths fails.
        ridge_model.named_steps["regressor"].coef_ *= factor
        path = artifacts / "models" / dataset / "ridge.joblib"
        save_model(ridge_model, {"model_name": "ridge"}, path)
        expected[dataset] = feature_importance(path)

    main()

    for dataset, table in expected.items():
        path = artifacts / f"feature_importance_ridge_{dataset}.csv"
        pd.testing.assert_frame_equal(pd.read_csv(path), table)
