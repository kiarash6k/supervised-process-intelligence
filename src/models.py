"""Models: baselines, Ridge and Random Forest for the remaining time, and saving them."""

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

from src.data_loading import ACTIVITY
from src.features import build_preprocessor
from src.prefixes import EVENTS


def build_mean_predictor() -> DummyRegressor:
    """
    Build the mean remaining-time baseline (REQ-F25).

    Returns:
        DummyRegressor: An unfitted regressor. Fit it with one row per training
            prefix and its remaining time as the target. It then predicts the
            arithmetic mean of those targets for every input row.
    """
    return DummyRegressor(strategy="mean")


class MeanPerActivityRegressor(BaseEstimator, RegressorMixin):
    """
    Predict the mean remaining time of the training prefixes with the same last activity.

    Args:
        activity_col (str | None): The column with the last activity of each prefix.
            If it is None, the last activity is read from the event lists in EVENTS.
    """

    def __init__(self, activity_col: str | None = None) -> None:
        self.activity_means_ = None
        self.global_mean_ = None
        self.activity_col = activity_col

    def fit(self, x: pd.DataFrame, y: pd.Series) -> "MeanPerActivityRegressor":
        """
        Compute the mean remaining time per last activity and over all prefixes.

        Args:
            x (pd.DataFrame): The training prefixes, one row per prefix.
            y (pd.Series): Their remaining times, in the same order.

        Returns:
            MeanPerActivityRegressor: The fitted regressor.
        """
        x = pd.DataFrame(x).copy()
        y = pd.Series(y, index=x.index)
        # for a case of a brand-new activity
        self.global_mean_ = y.mean()
        if self.activity_col is not None:
            self.activity_means_ = (
                y.groupby(x[self.activity_col]).mean()
            )
        else:
            self.activity_means_ = (
                y.groupby(x[EVENTS].apply(lambda events: events[-1][ACTIVITY])).mean() # last activity of the prefix
            )
        return self

    def predict(self, x: pd.DataFrame) -> npt.NDArray[np.float64]:
        """
        Predict the training mean of the last activity of each prefix.

        Args:
            x (pd.DataFrame): The prefixes, with the same columns as in fit.

        Returns:
            np.ndarray: One prediction per row. An activity that did not occur in
                training gets the mean over all training prefixes.
        """
        x = pd.DataFrame(x).copy()
        if self.activity_col is not None:
            activities = x[self.activity_col]
        else:
            activities = x[EVENTS].apply(lambda events: events[-1][ACTIVITY])

        return (
            activities
            .map(self.activity_means_)
            .fillna(self.global_mean_) # fallback
            .to_numpy()
        )


def build_mean_per_last_activity_predictor(activity_col: str | None = None) -> Pipeline:
    """
    Build the mean remaining-time baseline per last activity (REQ-F26).

    Args:
        activity_col (str | None): The column with the last activity of each prefix.
            If it is None, the last activity is read from the event lists in EVENTS.

    Returns:
        Pipeline: Predict the training mean for each last activity,
            falling back to the global training mean for unseen activities.
    """

    return Pipeline([
        ("regressor", MeanPerActivityRegressor(activity_col=activity_col)),
    ])


def build_ridge_regressor(*, alpha: float, categorical_attributes=(), numeric_attributes=(), include_reassignment: bool = False) -> Pipeline:
    """
    Build a Ridge pipeline for raw prefix feature tables (REQ-F27).

    Args:
        alpha: L2 penalty strength from the pipeline configuration.
        categorical_attributes: Static fields to one-hot encode.
        numeric_attributes: Additional numeric static fields to scale.
        include_reassignment: Include the configured reassignment count.

    Returns:
        Pipeline: Fit on training features and remaining-time targets, then
            call predict on feature tables with the same configured fields.
    """
    preprocess = build_preprocessor(
        categorical_attributes=categorical_attributes,
        numeric_attributes=numeric_attributes,
        include_reassignment=include_reassignment,
        scale_numeric=True,
    )

    return Pipeline([
        ("preprocess", preprocess),
        ("regressor", Ridge(alpha=alpha)),
    ])


def save_model(model: Any, config: dict[str, Any], path: str | Path) -> None:
    """
    Save a trained model and its configuration (REQ-F31).

    For sklearn pipelines, the fitted preprocessing steps are
    stored together with the regressor.

    Args:
        model: Fitted model or sklearn pipeline.
        config: Configuration used to train the model.
        path: Destination path for the model artifact.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    artifact = {
        "model": model,
        "config": config,
    }

    joblib.dump(artifact, path)


def load_model(path: str | Path) -> dict[str, Any]:
    """
    Load a trained model and its configuration (REQ-F31).

    Args:
        path: Path to a trusted model artifact.

    Returns:
        A dictionary containing the fitted model and its
        training configuration.

    Raises:
        FileNotFoundError: If the artifact does not exist.
        ValueError: If the file cannot be loaded as an artifact of save_model.
    """
    path = Path(path)
    message = (
        f"{path} is not a model file saved by this pipeline, "
        "or it was saved with other library versions."
    )
    try:
        artifact = joblib.load(path)
    except (FileNotFoundError, PermissionError, IsADirectoryError):
        raise
    except Exception as error:
        # A file of another type can raise almost any error while it is unpickled.
        raise ValueError(message) from error
    if (
        not isinstance(artifact, dict)
        or not isinstance(artifact.get("config"), dict)
        or not callable(getattr(artifact.get("model"), "predict", None))
    ):
        raise ValueError(message)  # noqa: TRY004
    return artifact


def build_random_forest_regressor(*,
                                    n_estimators: int,
                                    max_depth: int | None,
                                    min_samples_split: int,
                                    min_samples_leaf: int,
                                    max_features: float | str | None,
                                    random_state: int,
                                    categorical_attributes=(),
                                    numeric_attributes=(),
                                    include_reassignment: bool = False,
                                ) -> Pipeline:
    """
    Build a Random Forest pipeline for raw prefix feature tables (REQ-F27).

    Args:
        n_estimators: Number of trees.
        max_depth: Maximum depth of a tree, or None for no limit.
        min_samples_split: Minimum number of prefixes needed to split a node.
        min_samples_leaf: Minimum number of prefixes in a leaf.
        max_features: Share or number of the features tried at each split.
        random_state: Random seed, so that a repeated run gives the same forest.
        categorical_attributes: Static fields to one-hot encode.
        numeric_attributes: Additional numeric static fields to include.
        include_reassignment: Include the configured reassignment count.

    Returns:
        Pipeline: Fit on training features and remaining-time targets, then
            call predict on feature tables with the same configured fields.
            Numeric features are not scaled, because trees do not need it.
    """
    preprocess = build_preprocessor(
        categorical_attributes=categorical_attributes,
        numeric_attributes=numeric_attributes,
        include_reassignment=include_reassignment,
        scale_numeric=False,
    )

    return Pipeline([
        ("preprocess", preprocess),
        ("regressor", RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            max_features=max_features,
            random_state=random_state,
        )),
    ])
