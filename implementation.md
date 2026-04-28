# Implementation Notes

This document explains the minimal optimization added to the project and summarizes interview questions that are likely to come up when discussing the work.

## What Changed

The main optimization separates expensive model computation from portfolio presentation.

Before this change, the notebook had to rerun the full grid-search pipeline to show results. That made the notebook slow to review because LASSO, PLS, and boosted trees each use 5-fold cross-validation.

After this change, the pipeline can be run once from the command line and saved into `reports/` as reusable tables and figures. The notebook can then load those saved artifacts for a faster, cleaner review path.

## Implementation Steps

1. Added `src/reporting.py`.

   This module creates portfolio-ready outputs from the existing pipeline results:

   - `reports/model_comparison.csv`
   - `reports/top_features.csv`
   - `reports/best_params.csv`
   - `reports/run_summary.csv`
   - `reports/figures/model_comparison.png`
   - `reports/figures/feature_importance.png`

2. Updated `src/run_portfolio_pipeline.py`.

   The runner now accepts:

   ```bash
   python -m src.run_portfolio_pipeline --save-reports
   ```

   This keeps the empirical design unchanged and only adds an export step after the existing pipeline finishes.

3. Updated the portfolio notebook.

   The notebook now presents the project as a research workflow and is structured around:

   - research question
   - data overview
   - model comparison table
   - out-of-sample R-squared chart
   - feature-importance chart
   - interpretation
   - limitations

4. Added `pytest.ini`.

   Pytest cache creation is disabled with:

   ```ini
   [pytest]
   addopts = -p no:cacheprovider
   ```

   This avoids local cache folders and warnings in the current Windows environment.

5. Kept the original notebook unchanged.

   `notebooks/original_submission.ipynb` remains the preserved reference artifact.

## How To Run

Run tests:

```bash
python -m pytest tests -q
```

Run the full pipeline:

```bash
python -m src.run_portfolio_pipeline
```

Run the full pipeline and save report outputs:

```bash
python -m src.run_portfolio_pipeline --save-reports
```

Open the notebook:

```bash
jupyter notebook notebooks/portfolio_research.ipynb
```

## Why This Is A Minimal Optimization

This change improves reproducibility and presentation without changing the research design.

It does not add models, change the train/test split, change the feature set, change cross-validation, or alter the out-of-sample evaluation metric. It only saves the current outputs so that the notebook can be reviewed without recomputing everything each time.

## Likely Interview Questions

### Why use a date-based train/test split instead of a random split?

The target is a time-ordered financial prediction problem. A random split can leak future information into the training process. A date-based split better matches the real forecasting setting, where models are trained on historical observations and evaluated on later periods.

### How did you avoid preprocessing leakage?

Standardization is inside sklearn `Pipeline` objects. That means scaling parameters are fit only on the training fold during cross-validation and only on the training sample before evaluating the holdout set.

### What is out-of-sample R-squared measuring here?

Out-of-sample R-squared compares the model's holdout prediction error with the error from using the holdout sample mean. Positive values suggest the model improves on that benchmark; negative values mean the model performs worse than the benchmark.

### Why include OLS, LASSO, PLS, and boosted trees?

They represent different modeling assumptions while keeping the project compact. OLS is the linear benchmark, LASSO adds regularization and feature selection, PLS handles high-dimensional correlated predictors through latent components, and boosted trees allow nonlinear relationships and interactions.

### Why did LASSO perform better than the other models in the current run?

The result suggests that regularization helped in this sample. The signal appears weak, so a simpler penalized model may generalize better than a flexible tree model or an unregularized linear model. This should be interpreted cautiously rather than treated as a broad market conclusion.

### Why save report artifacts instead of only using the notebook?

The model suite is slow because it uses cross-validation. Saving tables and figures makes the project easier to review, rerun, and audit. It also separates computation from presentation, which is a common pattern in reproducible research workflows.

### What are the main limitations?

The project preserves the original empirical design, so it does not test alternative split dates, rolling-window validation, transaction costs, portfolio construction, or robustness across different target definitions. The predictive gains are also modest, so the results should be presented carefully.

### What would you improve next?

The next improvement would be a more formal validation design, such as rolling or expanding-window evaluation, plus a short robustness section. That would move the project further from a refactor of an assignment toward a more independent empirical study.
