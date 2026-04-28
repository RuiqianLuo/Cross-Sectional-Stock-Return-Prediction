"""Reporting utilities for saving portfolio-ready outputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from src.paths import project_root


def reports_dir(output_dir: str | Path | None = None) -> Path:
    """Return the directory used for saved report artifacts."""
    return project_root() / "reports" if output_dir is None else Path(output_dir)


def report_paths(output_dir: str | Path | None = None) -> dict[str, Path]:
    """Return the standard paths for saved report artifacts."""
    root = reports_dir(output_dir)
    figures = root / "figures"
    return {
        "model_comparison": root / "model_comparison.csv",
        "top_features": root / "top_features.csv",
        "best_params": root / "best_params.csv",
        "run_summary": root / "run_summary.csv",
        "model_comparison_figure": figures / "model_comparison.png",
        "feature_importance_figure": figures / "feature_importance.png",
    }


def reports_available(output_dir: str | Path | None = None) -> bool:
    """Return whether the saved tables needed by the notebook are present."""
    paths = report_paths(output_dir)
    return paths["model_comparison"].exists() and paths["top_features"].exists()


def load_report_tables(output_dir: str | Path | None = None) -> dict[str, pd.DataFrame]:
    """Load saved report tables from disk."""
    paths = report_paths(output_dir)
    return {
        "model_comparison": pd.read_csv(paths["model_comparison"]),
        "top_features": pd.read_csv(paths["top_features"]),
        "best_params": pd.read_csv(paths["best_params"]),
        "run_summary": pd.read_csv(paths["run_summary"]),
    }


def model_comparison_table(results: dict[str, Any]) -> pd.DataFrame:
    """Convert model scores into a tidy comparison table."""
    scores = results["scores"].sort_values(ascending=False)
    return scores.rename("r2_oos").reset_index().rename(columns={"index": "model"})


def top_features_table(results: dict[str, Any], top_n: int = 10) -> pd.DataFrame:
    """Create the top feature table used by the notebook and reports."""
    lasso_top = results["lasso_importance"].head(top_n)
    tree_top = results["boosted_tree_importance"].head(top_n)
    return pd.DataFrame(
        {
            "LASSO_feature": lasso_top.index,
            "LASSO_importance": lasso_top.values,
            "BoostedTrees_feature": tree_top.index,
            "BoostedTrees_importance": tree_top.values,
        }
    )


def best_params_table(results: dict[str, Any]) -> pd.DataFrame:
    """Convert model tuning parameters into a tidy table."""
    rows = []
    for model, params in results["best_params"].items():
        clean_params = {key: _to_builtin(value) for key, value in params.items()}
        rows.append({"model": model, "best_params": json.dumps(clean_params)})
    return pd.DataFrame(rows)


def run_summary_table(results: dict[str, Any], normality: dict[str, Any]) -> pd.DataFrame:
    """Create a compact summary of the saved pipeline run."""
    stock_data = results["stock_data"]
    risk_free_data = results["risk_free_data"]
    rows = {
        "stock_rows": stock_data.shape[0],
        "stock_columns": stock_data.shape[1],
        "risk_free_rows": risk_free_data.shape[0],
        "risk_free_columns": risk_free_data.shape[1],
        "train_rows": results["train"].shape[0],
        "test_rows": results["test"].shape[0],
        "month_start": stock_data["Month"].min().date().isoformat(),
        "month_end": stock_data["Month"].max().date().isoformat(),
        "normal_ticker_count": normality["normal_ticker_count"],
        "normal_tickers": ", ".join(normality["normal_tickers"]),
    }
    return pd.DataFrame({"metric": rows.keys(), "value": rows.values()})


def save_report_artifacts(
    results: dict[str, Any],
    normality: dict[str, Any],
    output_dir: str | Path | None = None,
    top_n: int = 10,
) -> dict[str, Path]:
    """Save portfolio report tables and figures to disk."""
    paths = report_paths(output_dir)
    paths["model_comparison"].parent.mkdir(parents=True, exist_ok=True)
    paths["model_comparison_figure"].parent.mkdir(parents=True, exist_ok=True)

    model_table = model_comparison_table(results)
    feature_table = top_features_table(results, top_n=top_n)
    params_table = best_params_table(results)
    summary_table = run_summary_table(results, normality)

    model_table.to_csv(paths["model_comparison"], index=False)
    feature_table.to_csv(paths["top_features"], index=False)
    params_table.to_csv(paths["best_params"], index=False)
    summary_table.to_csv(paths["run_summary"], index=False)

    save_model_comparison_chart(model_table, paths["model_comparison_figure"])
    save_feature_importance_chart(feature_table, paths["feature_importance_figure"])
    return paths


def save_model_comparison_chart(model_table: pd.DataFrame, output_path: Path) -> None:
    """Save an out-of-sample R-squared comparison chart."""
    ordered = model_table.sort_values("r2_oos")
    colors = ["#4c956c" if value > 0 else "#b24c63" for value in ordered["r2_oos"]]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(ordered["model"], ordered["r2_oos"], color=colors)
    ax.axvline(0, color="black", linewidth=1)
    ax.set_xlabel("Out-of-sample R-squared")
    ax.set_ylabel("Model")
    ax.set_title("Model Comparison on the Holdout Sample")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def save_feature_importance_chart(feature_table: pd.DataFrame, output_path: Path) -> None:
    """Save a side-by-side feature-importance chart."""
    lasso = feature_table[["LASSO_feature", "LASSO_importance"]].dropna().sort_values(
        "LASSO_importance"
    )
    trees = feature_table[
        ["BoostedTrees_feature", "BoostedTrees_importance"]
    ].dropna().sort_values("BoostedTrees_importance")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    axes[0].barh(lasso["LASSO_feature"], lasso["LASSO_importance"], color="#4c956c")
    axes[0].set_title("LASSO: Top Absolute Coefficients")
    axes[0].set_xlabel("Absolute coefficient")
    axes[0].set_ylabel("Feature")

    axes[1].barh(
        trees["BoostedTrees_feature"],
        trees["BoostedTrees_importance"],
        color="#2c6e91",
    )
    axes[1].set_title("Boosted Trees: Top Feature Importances")
    axes[1].set_xlabel("Feature importance")
    axes[1].set_ylabel("Feature")

    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _to_builtin(value: Any) -> Any:
    """Convert numpy scalar values into JSON-serializable Python values."""
    if hasattr(value, "item"):
        return value.item()
    return value
