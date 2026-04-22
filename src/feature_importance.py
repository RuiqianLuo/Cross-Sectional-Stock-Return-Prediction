"""Feature importance extraction for model comparison."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.model_training import FittedModel


def lasso_importance(fitted_model: FittedModel, feature_names: list[str]) -> pd.Series:
    """Return absolute LASSO coefficients sorted from largest to smallest."""
    lasso_model = fitted_model.estimator.named_steps["lasso"]
    return pd.Series(np.abs(lasso_model.coef_), index=feature_names).sort_values(ascending=False)


def boosted_tree_importance(fitted_model: FittedModel, feature_names: list[str]) -> pd.Series:
    """Return gradient boosting feature importances sorted from largest to smallest."""
    tree_model = fitted_model.estimator.named_steps["gbr"]
    return pd.Series(tree_model.feature_importances_, index=feature_names).sort_values(ascending=False)


def top_feature_importance_table(
    fitted_models: dict[str, FittedModel],
    feature_names: list[str],
    top_n: int = 10,
) -> pd.DataFrame:
    """Create a side-by-side table for the top LASSO and boosted tree features."""
    lasso_top = lasso_importance(fitted_models["LASSO"], feature_names).head(top_n)
    tree_top = boosted_tree_importance(fitted_models["BoostedTrees"], feature_names).head(top_n)
    return pd.DataFrame(
        {
            "LASSO_feature": lasso_top.index,
            "LASSO_importance": lasso_top.values,
            "BoostedTrees_feature": tree_top.index,
            "BoostedTrees_importance": tree_top.values,
        }
    )
