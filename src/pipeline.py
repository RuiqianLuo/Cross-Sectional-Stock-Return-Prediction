"""End-to-end research pipeline built from the original coursework logic."""

from __future__ import annotations

from typing import Any

import pandas as pd
from scipy.stats import shapiro

from src.data_loading import load_coursework_inputs, load_stock_data
from src.evaluation import evaluate_predictions
from src.feature_importance import (
    boosted_tree_importance,
    lasso_importance,
    top_feature_importance_table,
)
from src.model_training import fit_model_suite, predict_model_suite
from src.preprocessing import design_matrices
from src.returns import add_log_returns, construct_excess_returns, merge_with_risk_free
from src.splitting import split_by_month


def identify_normal_tickers(
    stock_data: pd.DataFrame,
    ticker_col: str = "TICKER",
    return_col: str = "RETN",
    min_observations: int = 3,
    p_threshold: float = 0.05,
) -> list[str]:
    """Replicate the notebook's Shapiro-Wilk screen on log returns."""
    data = add_log_returns(stock_data, return_col=return_col)
    normal_tickers: list[str] = []
    log_return_col = f"log_{return_col}"
    for ticker, group in data.groupby(ticker_col):
        values = group[log_return_col].dropna().to_numpy()
        if len(values) >= min_observations:
            _, p_value = shapiro(values)
            if p_value > p_threshold:
                normal_tickers.append(ticker)
    return normal_tickers


def prepare_modeling_data(split_month: str | pd.Timestamp = "2017-11-30") -> dict[str, Any]:
    """Load, merge, transform, and split the coursework data."""
    stock_data, risk_free_data = load_coursework_inputs()
    merged = merge_with_risk_free(stock_data, risk_free_data)
    analysis_frame = construct_excess_returns(merged)
    train, test = split_by_month(analysis_frame, split_month=split_month)
    x_train, y_train, x_test, y_test, feature_names = design_matrices(train, test)
    return {
        "stock_data": stock_data,
        "risk_free_data": risk_free_data,
        "analysis_frame": analysis_frame,
        "train": train,
        "test": test,
        "x_train": x_train,
        "y_train": y_train,
        "x_test": x_test,
        "y_test": y_test,
        "feature_names": feature_names,
    }


def run_research_pipeline(split_month: str | pd.Timestamp = "2017-11-30") -> dict[str, Any]:
    """Run the full coursework-style modeling pipeline."""
    prepared = prepare_modeling_data(split_month=split_month)
    fitted_models = fit_model_suite(prepared["x_train"], prepared["y_train"])
    predictions = predict_model_suite(fitted_models, prepared["x_test"])
    scores = evaluate_predictions(predictions, prepared["y_test"])
    best_params = {name: model.best_params for name, model in fitted_models.items()}

    return {
        **prepared,
        "fitted_models": fitted_models,
        "predictions": predictions,
        "scores": scores,
        "best_params": best_params,
        "lasso_importance": lasso_importance(fitted_models["LASSO"], prepared["feature_names"]),
        "boosted_tree_importance": boosted_tree_importance(
            fitted_models["BoostedTrees"], prepared["feature_names"]
        ),
        "top_feature_table": top_feature_importance_table(
            fitted_models, prepared["feature_names"], top_n=10
        ),
    }


def normality_summary() -> dict[str, Any]:
    """Return a small summary for the notebook's Shapiro-Wilk check."""
    stock_data = load_stock_data()
    normal_tickers = identify_normal_tickers(stock_data)
    return {"normal_ticker_count": len(normal_tickers), "normal_tickers": normal_tickers}
