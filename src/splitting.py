"""Train/test splitting utilities."""

from __future__ import annotations

import pandas as pd


def split_by_month(
    frame: pd.DataFrame,
    split_month: str | pd.Timestamp = "2017-11-30",
    month_col: str = "Month",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a panel into train and test sets using a date cutoff."""
    cutoff = pd.Timestamp(split_month)
    train = frame[frame[month_col] <= cutoff].copy()
    test = frame[frame[month_col] > cutoff].copy()
    return train, test
