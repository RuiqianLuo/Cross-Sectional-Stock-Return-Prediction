# Cross-Sectional Stock Return Prediction

This repository presents a compact research workflow for cross-sectional stock return prediction using linear and tree-based models.

The project keeps the original submission intact while providing a cleaner portfolio-oriented pipeline for reproduction and review.

- `notebooks/original_submission.ipynb` is preserved unchanged as the reference artifact
- the refactored workflow under `src/` is the maintained research pipeline
- `notebooks/portfolio_research.ipynb` is the presentation-oriented notebook built on top of the refactored code

## Repository Layout

- `notebooks/`
  - `original_submission.ipynb`: preserved original submission
  - `portfolio_research.ipynb`: polished notebook that runs the refactored pipeline
- `src/`
  - reusable modules for loading, preprocessing, modeling, evaluation, and feature importance
- `tests/`
  - focused unit tests for split, evaluation, and preprocessing logic
- `reports/`
  - saved result tables and figures for quick review
- `data/`
  - repository-local input datasets

## Research Design

The portfolio pipeline keeps the original empirical design unchanged:

- excess return construction from `RETN`, `RETC`, `sprtrn`, and `RF`
- date-based train/test split at `2017-11-30`
- scaling inside sklearn pipelines so preprocessing is fit after splitting
- OLS, LASSO, PLS, and boosted trees
- 5-fold cross-validation for LASSO, PLS, and boosted trees
- out-of-sample R-squared evaluation
- LASSO and boosted-tree feature importance comparison

## Data Paths

The refactored loaders use stable repository-relative paths only:

- `data/data.csv`
- `data/RF_data.csv`

## How To Run

Run the tests from the repository root:

```bash
python -m pytest tests -q
```

Run the command-line portfolio pipeline:

```bash
python -m src.run_portfolio_pipeline
```

Save report tables and figures:

```bash
python -m src.run_portfolio_pipeline --save-reports
```

Open the notebook interface:

```bash
jupyter notebook notebooks/portfolio_research.ipynb
```

Optional runner arguments:

```bash
python -m src.run_portfolio_pipeline --split-month 2017-11-30 --top-n 10
```

## Expected Runtime

The full pipeline performs three grid searches with 5-fold cross-validation. On the current dataset and environment, the command-line run took roughly 10 to 15 minutes. The notebook executes the same pipeline and should be expected to take a similar amount of time when run from top to bottom.

For faster review, run `python -m src.run_portfolio_pipeline --save-reports` once. The portfolio notebook can then load the saved tables from `reports/` instead of recomputing the full model suite during every read-through.

## Notes

The intent here is not to recast the original analysis as something broader than it is. This repository focuses on making the workflow easier to inspect, rerun, and discuss while keeping the underlying modeling choices unchanged.
