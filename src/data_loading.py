"""Data loading helpers for the coursework refactor."""

from __future__ import annotations

import pandas as pd

from src.paths import resolve_data_path


def parse_month_column(frame: pd.DataFrame, month_col: str = "Month") -> pd.DataFrame:
    """Return a copy with `Month` parsed from YYYYMM integers or strings."""
    parsed = frame.copy()
    parsed[month_col] = pd.to_datetime(parsed[month_col].astype(str), format="%Y%m")
    return parsed


def load_stock_data(path: str | None = None) -> pd.DataFrame:
    """Load the main stock-level panel dataset."""
    resolved = resolve_data_path("data.csv") if path is None else path
    frame = pd.read_csv(resolved)
    return parse_month_column(frame)


def load_risk_free_data(path: str | None = None) -> pd.DataFrame:
    """Load the monthly risk-free rate data."""
    resolved = resolve_data_path("RF_data.csv") if path is None else path
    frame = pd.read_csv(resolved)
    return parse_month_column(frame)


def load_coursework_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the datasets used by the original coursework workflow."""
    return load_stock_data(), load_risk_free_data()
