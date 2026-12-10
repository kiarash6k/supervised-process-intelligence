"""Models for predicting the remaining time of case prefixes."""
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
    def __init__(self, activity_col=None) -> None:
        self.activity_means_ = None
        self.global_mean_ = None
        self.activity_col = activity_col

    def fit(self, x, y) -> "MeanPerActivityRegressor":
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
    def predict(self, x) -> npt.NDArray[np.float64]:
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
def build_mean_per_last_activity_predictor(activity_col=None) -> Pipeline:
    """
    Build the mean remaining-time baseline per last activity (REQ-F26).

    Returns:
        DummyRegressor: An unfitted regressor. Fit it with one row per training
            prefix and its remaining time as the target. It then predicts the
            arithmetic mean of those targets for every input row.
    """

    return Pipeline([
        ("regressor", MeanPerActivityRegressor(activity_col=activity_col)),
    ])
def build_ridge_regressor(*, alpha: float, categorical_attributes=(), numeric_attributes=(), include_reassignment: bool = False) -> Pipeline:
    """
    Build a Ridge pipeline for raw prefix feature tables.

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