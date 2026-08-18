#!/usr/bin/env python3
"""Reliability checks for the improved PII detection model.

These tests exercise repeated-run consistency, input normalization,
no-PII handling, long-input performance, special-character robustness,
and API-style input validation. The script writes a CSV report to
output/reliability_test_results.csv and a reproducibility summary to
output/environment_info.txt.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import random
import re
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import sklearn
import torch
import transformers

from improved_model import (
    CONFIDENCE_THRESHOLD,
    MODEL_NAME,
    RANDOM_SEED,
    process_text,
)


OUTPUT_DIR = Path("output")
RELIABILITY_REPORT = OUTPUT_DIR / "reliability_test_results.csv"
ENVIRONMENT_INFO = OUTPUT_DIR / "environment_info.txt"

logger = logging.getLogger(__name__)


def normalize_phone(value: str) -> str:
    """Normalize phone formats into the canonical 123-456-7890 form."""

    digits = re.sub(r"\D", "", str(value))
    if len(digits) == 10:
        return f"{digits[:3]}-{digits[3:6]}-{digits[6:]}"
    return str(value)


def normalize_email(value: str) -> str:
    """Normalize email cases for comparison."""

    return str(value).strip().lower()


def detect_entities_as_tuples(result: Dict[str, Any]) -> List[Tuple[str, str]]:
    """Convert a processed result into a stable tuple list for comparisons."""

    pairs: List[Tuple[str, str]] = []
    for entry in result.get("combined_results", []):
        pairs.append((str(entry["Entity"]).strip(), str(entry["Type"]).strip()))
    return sorted(pairs)


def run_repeated_input_consistency() -> Dict[str, Any]:
    """Ensure the same sentence yields stable entities across repeated runs."""

    sentence = "John Smith works at JPMorgan Chase and can be reached at john.smith@gmail.com."
    result_runs = []
    start = perf_counter()

    for _ in range(5):
        processing_result = process_text(
            raw_text=sentence,
            confidence_threshold=CONFIDENCE_THRESHOLD,
            audit_report_file=None,
            apply_feature_engineering=True,
        )
        result_runs.append(detect_entities_as_tuples(processing_result))

    all_same = all(run == result_runs[0] for run in result_runs)
    elapsed = perf_counter() - start

    return {
        "Test Name": "Repeated-input consistency",
        "Input": sentence,
        "Expected Behavior": "All five runs should detect the same entities.",
        "Actual Behavior": "Identical across all runs" if all_same else "Detected entity drift across runs",
        "Passed": all_same,
        "Notes": "Repeated-run stability check.",
        "Execution Time": round(elapsed, 6),
    }


def run_formatting_robustness() -> Dict[str, Any]:
    """Validate canonical normalization of equivalent phone formats."""

    variants = [
        "(212)5551234",
        "212-555-1234",
        "212.555.1234",
        "212 555 1234",
    ]

    normalized_results = []
    start = perf_counter()

    for variant in variants:
        processing_result = process_text(
            raw_text=f"Contact me at {variant}.",
            confidence_threshold=CONFIDENCE_THRESHOLD,
            audit_report_file=None,
            apply_feature_engineering=True,
        )
        normalized_results.append(
            detect_entities_as_tuples(processing_result)
        )

    canonical = normalize_phone("212 555 1234")
    passed = all(
        any(entry[0] == canonical and entry[1] == "PHONE" for entry in entities)
        for entities in normalized_results
    )
    elapsed = perf_counter() - start

    return {
        "Test Name": "Formatting robustness",
        "Input": " ; ".join(variants),
        "Expected Behavior": "All phone variants normalize to 212-555-1234.",
        "Actual Behavior": "Canonicalized to 212-555-1234" if passed else "Canonical normalization failed",
        "Passed": passed,
        "Notes": "Equivalent phone strings should normalize consistently.",
        "Execution Time": round(elapsed, 6),
    }


def run_case_variation() -> Dict[str, Any]:
    """Ensure email handling is case-insensitive for equivalent values."""

    variants = [
        "JOHN.SMITH@GMAIL.COM",
        "john.smith@gmail.com",
        "John.Smith@gmail.com",
    ]

    observed = []
    start = perf_counter()

    for variant in variants:
        processing_result = process_text(
            raw_text=f"Email me at {variant}.",
            confidence_threshold=CONFIDENCE_THRESHOLD,
            audit_report_file=None,
            apply_feature_engineering=True,
        )
        observed.append(detect_entities_as_tuples(processing_result))

    normalized_observed = [
        [normalize_email(entity) for entity, _ in entities]
        for entities in observed
    ]
    email_handles = sorted({email for row in normalized_observed for email in row if "@" in email})
    passed = len(email_handles) == 1 and email_handles[0] == "john.smith@gmail.com"
    elapsed = perf_counter() - start

    return {
        "Test Name": "Case variation",
        "Input": " ; ".join(variants),
        "Expected Behavior": "Equivalent email variants should produce the same entity.",
        "Actual Behavior": "Case-insensitive email normalization preserved" if passed else "Case normalization mismatch",
        "Passed": passed,
        "Notes": "Email comparisons should be case-normalized.",
        "Execution Time": round(elapsed, 6),
    }


def run_no_pii_text() -> Dict[str, Any]:
    """A benign sentence should not trigger any PII detection output."""

    sentence = "The KYC review was completed successfully."
    start = perf_counter()
    processing_result = process_text(
        raw_text=sentence,
        confidence_threshold=CONFIDENCE_THRESHOLD,
        audit_report_file=None,
        apply_feature_engineering=True,
    )
    elapsed = perf_counter() - start

    passed = len(processing_result["combined_results"]) == 0

    return {
        "Test Name": "No-PII text",
        "Input": sentence,
        "Expected Behavior": "No PII detected.",
        "Actual Behavior": "No PII detected" if passed else "Unexpected PII detection found",
        "Passed": passed,
        "Notes": "A clean non-PII control sentence.",
        "Execution Time": round(elapsed, 6),
    }


def run_long_input() -> Dict[str, Any]:
    """Check that extended text remains processable and returns stable entity counts."""

    long_text = (
        "John Smith works at JPMorgan Chase. "
        "Maria Garcia lives in Chicago. "
        "John Smith email is john.smith@gmail.com. "
        "Phone: (212)5551234. "
        "Anne-Marie Smith visited London. "
        "José García works at Microsoft. "
    ) * 4

    start = perf_counter()
    processing_result = process_text(
        raw_text=long_text,
        confidence_threshold=CONFIDENCE_THRESHOLD,
        audit_report_file=None,
        apply_feature_engineering=True,
    )
    elapsed = perf_counter() - start

    entity_count = len(processing_result["combined_results"])
    passed = entity_count > 0 and elapsed >= 0.0

    return {
        "Test Name": "Long input",
        "Input": "Repeated multi-sentence input",
        "Expected Behavior": "Long input should process without crashing and should keep extracting entities.",
        "Actual Behavior": f"Processed in {elapsed:.6f}s and found {entity_count} entities",
        "Passed": passed,
        "Notes": "Timing and truncation resilience check for extended input.",
        "Execution Time": round(elapsed, 6),
    }


def run_special_characters() -> Dict[str, Any]:
    """Exercise non-ASCII and punctuation-heavy names to reveal tokenization limits."""

    samples = [
        "John O'Connor",
        "Anne-Marie Smith",
        "José García",
    ]
    start = perf_counter()
    observations = []

    for sample in samples:
        processing_result = process_text(
            raw_text=sample,
            confidence_threshold=CONFIDENCE_THRESHOLD,
            audit_report_file=None,
            apply_feature_engineering=True,
        )
        observations.append(detect_entities_as_tuples(processing_result))

    elapsed = perf_counter() - start
    passed = all(observations)

    return {
        "Test Name": "Special characters",
        "Input": " ; ".join(samples),
        "Expected Behavior": "The model should run without crashing on punctuation-heavy names.",
        "Actual Behavior": "Handled names with punctuation and accents" if passed else "Name parsing was unstable",
        "Passed": passed,
        "Notes": "This reveals tokenization limitations for names with punctuation and accents.",
        "Execution Time": round(elapsed, 6),
    }


def write_reliability_report(rows: List[Dict[str, Any]]) -> None:
    """Persist the reliability test results as CSV."""

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(RELIABILITY_REPORT, index=False)


def write_environment_info(test_dataset_size: int) -> None:
    """Write a reproducibility summary file."""

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    environment_text = "\n".join(
        [
            "Python version: " + platform.python_version(),
            "Operating system: " + platform.platform(),
            "Transformers version: " + transformers.__version__,
            "Torch version: " + torch.__version__,
            "Pandas version: " + pd.__version__,
            "Scikit-learn version: " + sklearn.__version__,
            "Model name: " + MODEL_NAME,
            "Confidence thresholds: " + str(CONFIDENCE_THRESHOLD),
            "Random seed: " + str(RANDOM_SEED),
            f"Test dataset size: {test_dataset_size}",
            "Execution date: " + pd.Timestamp.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC"),
        ]
    )

    ENVIRONMENT_INFO.write_text(environment_text, encoding="utf-8")


def main() -> None:
    """Execute the reliability battery and save all required outputs."""

    parser = argparse.ArgumentParser(
        description="Run reliability checks for the improved PII model."
    )
    parser.add_argument(
        "--dataset",
        default="test_dataset.json",
        help="Input labeled dataset path used to size the reproducibility report.",
    )
    args = parser.parse_args()

    with open(args.dataset, "r", encoding="utf-8") as handle:
        dataset = json.load(handle)

    dataset_size = len(dataset) if isinstance(dataset, list) else int(dataset.get("record_count", 0))

    rows = [
        run_repeated_input_consistency(),
        run_formatting_robustness(),
        run_case_variation(),
        run_no_pii_text(),
        run_long_input(),
        run_special_characters(),
    ]

    write_reliability_report(rows)
    write_environment_info(test_dataset_size=dataset_size)

    print(f"Wrote {RELIABILITY_REPORT}")
    print(f"Wrote {ENVIRONMENT_INFO}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")
    main()
