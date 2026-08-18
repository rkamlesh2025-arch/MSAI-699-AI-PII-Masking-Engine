#!/usr/bin/env python3
"""Run a simple A/B experiment for the PII detection pipeline.

Model A:
    No feature engineering

Model B:
    Feature engineering enabled

Both models are evaluated on the same labeled dataset and the same
confidence threshold.
"""

import argparse

from evaluation import (
    display_ab_test_results,
    run_ab_test,
    save_ab_test_reports,
)


def main() -> None:
    """CLI entry point for the A/B experiment."""

    parser = argparse.ArgumentParser(
        description="Run a simple A/B test comparing feature engineering on/off."
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.90,
        help="Confidence threshold used for both A and B models.",
    )
    parser.add_argument(
        "--dataset",
        default="test_dataset.json",
        help="Path to the labeled evaluation dataset.",
    )
    args = parser.parse_args()

    summary_dataframe, detail_dataframe, reports_by_configuration = (
        run_ab_test(
            confidence_threshold=args.threshold,
            dataset_file=args.dataset,
        )
    )

    best_configuration = save_ab_test_reports(
        summary_dataframe=summary_dataframe,
        detail_dataframe=detail_dataframe,
        reports_by_configuration=reports_by_configuration,
    )

    display_ab_test_results(
        summary_dataframe=summary_dataframe,
        best_configuration=best_configuration,
    )


if __name__ == "__main__":
    main()
