"""Model definitions and training routines."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Lasso, LinearRegression
from sklearn.model_selection import GridSearchCV

from src.preprocessing import make_scaled_pipeline


@dataclass
class FittedModel:
    """Container for a fitted model and its tuning metadata."""

    name: str
    estimator: object
    best_params: dict[str, object]


def fit_ols(x_train: pd.DataFrame, y_train: pd.Series) -> FittedModel:
    """Fit the OLS benchmark."""
    estimator = make_scaled_pipeline("linreg", LinearRegression())
    estimator.fit(x_train, y_train)
    return FittedModel(name="OLS", estimator=estimator, best_params={})


def fit_lasso(x_train: pd.DataFrame, y_train: pd.Series) -> FittedModel:
    """Fit the LASSO model with 5-fold cross-validation."""
    estimator = make_scaled_pipeline("lasso", Lasso(max_iter=300000))
    param_grid = {"lasso__alpha": np.logspace(-4, 2, 50)}
    search = GridSearchCV(
        estimator,
        param_grid=param_grid,
        cv=5,
        scoring="neg_mean_squared_error",
    )
    search.fit(x_train, y_train)
    return FittedModel(
        name="LASSO",
        estimator=search.best_estimator_,
        best_params=search.best_params_,
    )


def fit_pls(x_train: pd.DataFrame, y_train: pd.Series) -> FittedModel:
    """Fit the PLS model with 5-fold cross-validation."""
    estimator = make_scaled_pipeline("pls", PLSRegression())
    max_components = min(20, x_train.shape[1])
    param_grid = {"pls__n_components": range(1, max_components + 1)}
    search = GridSearchCV(
        estimator,
        param_grid=param_grid,
        cv=5,
        scoring="neg_mean_squared_error",
    )
    search.fit(x_train, y_train)
    return FittedModel(
        name="PLS",
        estimator=search.best_estimator_,
        best_params=search.best_params_,
    )


def fit_boosted_trees(x_train: pd.DataFrame, y_train: pd.Series) -> FittedModel:
    """Fit the boosted tree model with 5-fold cross-validation."""
    estimator = make_scaled_pipeline("gbr", GradientBoostingRegressor(random_state=42))
    param_grid = {
        "gbr__n_estimators": [200, 500],
        "gbr__learning_rate": [0.01, 0.05, 0.1],
        "gbr__max_depth": [2, 3],
        "gbr__subsample": [0.8, 1.0],
    }
    search = GridSearchCV(
        estimator,
        param_grid=param_grid,
        cv=5,
        scoring="neg_mean_squared_error",
    )
    search.fit(x_train, y_train)
    return FittedModel(
        name="BoostedTrees",
        estimator=search.best_estimator_,
        best_params=search.best_params_,
    )


def fit_model_suite(x_train: pd.DataFrame, y_train: pd.Series) -> dict[str, FittedModel]:
    """Fit the model set used in the coursework notebook."""
    fitted = [
        fit_ols(x_train, y_train),
        fit_lasso(x_train, y_train),
        fit_pls(x_train, y_train),
        fit_boosted_trees(x_train, y_train),
    ]
    return {model.name: model for model in fitted}


def predict_model_suite(
    fitted_models: dict[str, FittedModel],
    x_test: pd.DataFrame,
) -> dict[str, np.ndarray]:
    """Generate predictions for each fitted model."""
    predictions: dict[str, np.ndarray] = {}
    for name, fitted_model in fitted_models.items():
        predicted = fitted_model.estimator.predict(x_test)
        predictions[name] = np.asarray(predicted).ravel()
    return predictions
