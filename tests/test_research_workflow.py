import numpy as np
import pandas as pd

from src.evaluation import r2_oos
from src.preprocessing import design_matrices
from src.splitting import split_by_month


def test_split_by_month_respects_cutoff():
    frame = pd.DataFrame(
        {
            "Month": pd.to_datetime(["2017-10-01", "2017-11-01", "2017-12-01"]),
            "value": [1, 2, 3],
        }
    )
    train, test = split_by_month(frame, split_month="2017-11-30")
    assert train["value"].tolist() == [1, 2]
    assert test["value"].tolist() == [3]


def test_r2_oos_matches_manual_formula():
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([1.0, 2.5, 2.5])
    expected = 1 - ((0.0**2 + 0.5**2 + (-0.5) ** 2) / ((-1.0) ** 2 + 0.0**2 + 1.0**2))
    assert np.isclose(r2_oos(y_true, y_pred), expected)


def test_design_matrices_exclude_target_and_identifiers():
    train = pd.DataFrame(
        {
            "TICKER": ["A", "B"],
            "Month": pd.to_datetime(["2017-10-01", "2017-11-01"]),
            "RETN": [0.1, 0.2],
            "RF": [0.01, 0.01],
            "RETC": [0.1, 0.2],
            "sprtrn": [0.03, 0.04],
            "y_excess": [0.09, 0.19],
            "signal_a": [1.0, 2.0],
            "signal_b": [3.0, 4.0],
        }
    )
    test = train.copy()
    x_train, y_train, x_test, y_test, feature_names = design_matrices(train, test)
    assert feature_names == ["signal_a", "signal_b"]
    assert list(x_train.columns) == ["signal_a", "signal_b"]
    assert y_train.name == "y_excess"
    assert list(x_test.columns) == ["signal_a", "signal_b"]
    assert y_test.name == "y_excess"
