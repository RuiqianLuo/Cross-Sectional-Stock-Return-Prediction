"""Return construction and merge utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd


def merge_with_risk_free(stock_data: pd.DataFrame, risk_free_data: pd.DataFrame) -> pd.DataFrame:
    """Merge stock data with monthly risk-free rates."""
    return stock_data.merge(risk_free_data, on="Month", how="left")


def construct_excess_returns(frame: pd.DataFrame) -> pd.DataFrame:
    """Create excess return columns used in the coursework notebook."""
    enriched = frame.copy()
    enriched["y_excess"] = enriched["RETN"] - enriched["RF"]
    enriched["RETC_excess"] = enriched["RETC"] - enriched["RF"]
    enriched["sprtrn_excess"] = enriched["sprtrn"] - enriched["RF"]
    return enriched


def add_log_returns(frame: pd.DataFrame, return_col: str = "RETN") -> pd.DataFrame:
    """Add the log return transformation used in the notebook's Q1 section."""
    enriched = frame.copy()
    enriched[f"log_{return_col}"] = np.log1p(enriched[return_col])
    return enriched
