"""Feature selection and preprocessing helpers."""

from __future__ import annotations

from typing import Iterable

import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


DEFAULT_EXCLUDED_COLUMNS = {
    "TICKER",
    "Month",
    "RETN",
    "RF",
    "RETC",
    "sprtrn",
    "y_excess",
}


def feature_columns(
    frame: pd.DataFrame,
    target_col: str = "y_excess",
    extra_excluded: Iterable[str] | None = None,
) -> list[str]:
    """Return the feature columns used for model training."""
    excluded = set(DEFAULT_EXCLUDED_COLUMNS)
    excluded.add(target_col)
    if extra_excluded is not None:
        excluded.update(extra_excluded)
    return [column for column in frame.columns if column not in excluded]


def design_matrices(
    train: pd.DataFrame,
    test: pd.DataFrame,
    target_col: str = "y_excess",
    extra_excluded: Iterable[str] | None = None,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, list[str]]:
    """Create aligned train/test design matrices from split data."""
    columns = feature_columns(train, target_col=target_col, extra_excluded=extra_excluded)
    x_train = train[columns].copy()
    y_train = train[target_col].copy()
    x_test = test[columns].copy()
    y_test = test[target_col].copy()
    return x_train, y_train, x_test, y_test, columns


def make_scaled_pipeline(step_name: str, estimator: object) -> Pipeline:
    """Wrap an estimator in a scaling pipeline.

    Scaling occurs inside the pipeline so that fold-specific transformations are
    fit on training data only during cross-validation and out-of-sample testing.
    """

    return Pipeline([("scaler", StandardScaler()), (step_name, estimator)])
