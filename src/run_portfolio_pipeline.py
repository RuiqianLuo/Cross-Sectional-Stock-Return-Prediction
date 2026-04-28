"""Command-line entry point for the refactored research workflow."""

from __future__ import annotations

import argparse

from src.pipeline import normality_summary, run_research_pipeline
from src.reporting import save_report_artifacts


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI parser for the portfolio pipeline."""
    parser = argparse.ArgumentParser(description="Run the refactored coursework research pipeline.")
    parser.add_argument(
        "--split-month",
        default="2017-11-30",
        help="Date cutoff for the train/test split, e.g. 2017-11-30.",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=10,
        help="Number of top features to display for LASSO and boosted trees.",
    )
    parser.add_argument(
        "--save-reports",
        action="store_true",
        help="Save result tables and figures to the reports directory.",
    )
    return parser


def main() -> None:
    """Run the pipeline and print a research-oriented summary."""
    args = build_parser().parse_args()

    normality = normality_summary()
    results = run_research_pipeline(split_month=args.split_month)
    top_features = results["top_feature_table"].head(args.top_n)

    print("Shapiro-Wilk normality screen")
    print(f"- Number of tickers passing the screen: {normality['normal_ticker_count']}")
    print(f"- Tickers: {normality['normal_tickers']}")

    print("\nModel tuning summary")
    for model_name, params in results["best_params"].items():
        print(f"- {model_name}: {params if params else 'No tuned hyperparameters'}")

    print("\nOut-of-sample R-squared")
    print(results["scores"].to_string())

    print("\nTop feature comparison")
    print(top_features.to_string(index=False))

    if args.save_reports:
        saved_paths = save_report_artifacts(results, normality, top_n=args.top_n)
        print("\nSaved report artifacts")
        for name, path in saved_paths.items():
            print(f"- {name}: {path}")


if __name__ == "__main__":
    main()
