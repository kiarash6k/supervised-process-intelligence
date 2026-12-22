"""
Explanation: the coefficients of the trained Ridge models (REQ-F38).

    python -m src.explain
"""

from pathlib import Path

import pandas as pd

from src.models import load_model


def feature_importance(path: str | Path) -> pd.DataFrame:
    """
    Extract coefficients from a trained Ridge Regression model.

    Args:
        path: Path to the saved Ridge model artifact.

    Returns:
        A DataFrame containing feature names, coefficients and
        absolute coefficients, sorted by decreasing magnitude.

    Raises:
        ValueError: If the saved model is not Ridge Regression.
    """
    artifact = load_model(path)

    if artifact["config"]["model_name"] != "ridge":
        raise ValueError("Expected a trained Ridge Regression model.")

    model = artifact["model"]

    preprocessor = model.named_steps["preprocess"]
    regressor = model.named_steps["regressor"]

    feature_names = preprocessor.get_feature_names_out()
    coefficients = regressor.coef_

    importance = pd.DataFrame({
        "feature": feature_names,
        "coefficient": coefficients,
        "absolute_coefficient": abs(coefficients),
    })

    return importance.sort_values(by="absolute_coefficient", ascending=False, ignore_index=True)


def save_feature_importance(importance: pd.DataFrame, path: str | Path) -> None:
    """
    Save the feature importance table as a CSV file.

    Args:
        importance: Feature importance table.
        path: Destination path for the CSV file.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    importance.to_csv(path, index=False)

def main() -> None:
    """Calculate feature importance for every dataset."""
    for dataset in ("helpdesk", "rabobank"):
        importance = feature_importance(f"artifacts/models/{dataset}/ridge.joblib")
        save_feature_importance(importance, f"artifacts/feature_importance_ridge_{dataset}.csv")

if __name__ == "__main__":
    main()
