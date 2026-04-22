"""Evaluation utilities for out-of-sample model assessment."""

from __future__ import annotations

import numpy as np
import pandas as pd


def r2_oos(y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series) -> float:
    """Compute the out-of-sample R-squared used in the coursework notebook."""
    y_true_array = np.asarray(y_true)
    y_pred_array = np.asarray(y_pred)
    y_bar = y_true_array.mean()
    sse = np.sum((y_true_array - y_pred_array) ** 2)
    sst = np.sum((y_true_array - y_bar) ** 2)
    return float(1 - sse / sst)


def evaluate_predictions(predictions: dict[str, np.ndarray], y_true: pd.Series) -> pd.Series:
    """Evaluate a set of model predictions with out-of-sample R-squared."""
    return pd.Series(
        {model_name: r2_oos(y_true, y_pred) for model_name, y_pred in predictions.items()}
    ).sort_index()
