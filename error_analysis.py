#!/usr/bin/env python3
"""Analyze A/B evaluation errors from the detailed CSV output.

This script reads the per-sample detail rows produced by the A/B experiment,
parses expected and predicted entity sets, and classifies each mismatch into
an error category so teams can focus remediation efforts on the most common
failure patterns.
"""

from __future__ import annotations

import argparse
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import pandas as pd


INPUT_FILE = Path("ab_test_details.csv")
ERROR_ANALYSIS_FILE = Path("output/error_analysis.csv")
ERROR_CATEGORY_SUMMARY_FILE = Path("output/error_category_summary.csv")


def parse_entity_entries(entity_text: str) -> List[Tuple[str, str]]:
    """Convert a formatted entity string like 'john [PERSON]' into tuples."""

    if not isinstance(entity_text, str) or not entity_text.strip():
        return []

    entries = []

    for chunk in entity_text.split("|"):
        chunk = chunk.strip()
        if not chunk:
            continue

        match = re.match(r"^(.*?)\s*\[(.*?)\]$", chunk)
        if match:
            entity_value = match.group(1).strip()
            entity_type = match.group(2).strip().upper()
            entries.append((entity_value, entity_type))
        else:
            entries.append((chunk, "UNKNOWN"))

    return entries


def normalize_entity(value: str) -> str:
    """Normalize entity strings to support stable comparisons."""

    value = str(value).strip().lower()
    value = re.sub(r"\s+", " ", value)
    value = re.sub(r"\s+([.,;:])", r"\1", value)
    return value


def infer_error_category(
    expected_entity: str,
    predicted_entity: str,
    expected_type: str,
    predicted_type: str,
    expected_entities: List[Tuple[str, str]],
    predicted_entities: List[Tuple[str, str]],
) -> Tuple[str, str]:
    """Classify one expected-versus-predicted mismatch.

    Returns
    -------
    Tuple[str, str]
        Error category and recommended fix.
    """

    expected_entity_norm = normalize_entity(expected_entity)
    predicted_entity_norm = normalize_entity(predicted_entity)

    if not expected_entities and predicted_entities:
        if predicted_type == "ORG":
            return (
                "False positive organization",
                "Reduce organization inference on capitalized non-entity phrases."
            )
        if predicted_type == "LOCATION":
            return (
                "False positive location",
                "Require stronger location-context evidence before labeling a phrase as LOCATION."
            )
        return (
            "No-PII false positive",
            "Only emit predictions when a valid entity pattern is clearly present."
        )

    if expected_type == "PERSON" and predicted_type != "PERSON":
        return (
            "Wrong entity type",
            "Keep person names as PERSON and avoid coercing them to organization or location labels."
        )

    if expected_type == "ORG" and predicted_type == "LOCATION":
        return (
            "Wrong entity type",
            "Prefer ORG for company-like nouns and reserve LOCATION for place names."
        )

    if expected_type == "ADDRESS" and predicted_type == "LOCATION":
        return (
            "Partial address",
            "Preserve street-number-and-street combinations as ADDRESS instead of only the street portion."
        )

    if expected_type == "LOCATION" and predicted_type == "ORG":
        return (
            "Wrong entity type",
            "Use LOCATION for geography and ORG only for companies or institutions."
        )

    if expected_type == "PERSON" and predicted_type == "PERSON" and expected_entity_norm != predicted_entity_norm:
        return (
            "Missed person",
            "Use a stronger person-name boundary model or normalization step for uncommon spellings."
        )

    if any(token in predicted_entity_norm for token in ["street", "road", "avenue", "lane", "blvd", "drive", "court", "way"]) and expected_type in {"ADDRESS", "LOCATION"}:
        return (
            "Partial address",
            "Keep the full address span together and avoid splitting address phrases into a short location fragment."
        )

    if predicted_type == "LOCATION" and expected_type == "ADDRESS":
        return (
            "Entity boundary error",
            "Segment address phrases as a whole ADDRESS span, not just a partial street keyword."
        )

    if expected_entity_norm in {"", " "}:
        return (
            "No-PII false positive",
            "Do not infer entities when the input contains no grounded PII evidence."
        )

    if expected_type in {"EMAIL", "PHONE"} and predicted_type in {"EMAIL", "PHONE"}:
        return (
            "Formatting failure",
            "Normalize punctuation and casing before comparing phone and email patterns."
        )

    if expected_entity_norm in predicted_entity_norm or predicted_entity_norm in expected_entity_norm:
        if expected_type in {"LOCATION", "ADDRESS"} and predicted_type in {"LOCATION", "ADDRESS"}:
            return (
                "Entity boundary error",
                "Refine the span boundary logic to capture full address and location phrases."
            )

    return (
        "Threshold rejection",
        "Allow the threshold filter to keep low-confidence but valid entity candidates when the entity is clearly present."
    )


def build_records_from_detail_file(input_file: Path) -> pd.DataFrame:
    """Create a per-error DataFrame from the A/B detail CSV."""

    detail_dataframe = pd.read_csv(input_file)
    records = []

    for row in detail_dataframe.itertuples(index=False):
        configuration = str(row[0])
        sample_id = str(row[1])
        original_text = str(row[2])

        expected_entities = parse_entity_entries(str(row[3]))
        predicted_entities = parse_entity_entries(str(row[4]))

        expected_map = {
            normalize_entity(entity): entity_type
            for entity, entity_type in expected_entities
        }
        predicted_map = {
            normalize_entity(entity): entity_type
            for entity, entity_type in predicted_entities
        }

        expected_set = set(expected_map)
        predicted_set = set(predicted_map)

        false_positives = predicted_set.difference(expected_set)
        false_negatives = expected_set.difference(predicted_set)

        if not false_positives and not false_negatives:
            continue

        for entity_key in sorted(false_positives):
            predicted_entity = next(
                entity for entity, _ in predicted_entities
                if normalize_entity(entity) == entity_key
            )
            predicted_type = predicted_map.get(entity_key, "UNKNOWN")
            category, fix = infer_error_category(
                expected_entity="",
                predicted_entity=predicted_entity,
                expected_type="",
                predicted_type=predicted_type,
                expected_entities=expected_entities,
                predicted_entities=predicted_entities,
            )
            records.append(
                {
                    "Sample ID": sample_id,
                    "Input Text": original_text,
                    "Expected Entity": "",
                    "Predicted Entity": predicted_entity,
                    "Expected Type": "",
                    "Predicted Type": predicted_type,
                    "Error Category": category,
                    "Model Configuration": configuration,
                    "Confidence": "",
                    "Recommended Fix": fix,
                }
            )

        for entity_key in sorted(false_negatives):
            expected_entity = next(
                entity for entity, _ in expected_entities
                if normalize_entity(entity) == entity_key
            )
            expected_type = expected_map.get(entity_key, "UNKNOWN")
            category, fix = infer_error_category(
                expected_entity=expected_entity,
                predicted_entity="",
                expected_type=expected_type,
                predicted_type="",
                expected_entities=expected_entities,
                predicted_entities=predicted_entities,
            )
            records.append(
                {
                    "Sample ID": sample_id,
                    "Input Text": original_text,
                    "Expected Entity": expected_entity,
                    "Predicted Entity": "",
                    "Expected Type": expected_type,
                    "Predicted Type": "",
                    "Error Category": category,
                    "Model Configuration": configuration,
                    "Confidence": "",
                    "Recommended Fix": fix,
                }
            )

    return pd.DataFrame(records)


def summarize_error_categories(error_dataframe: pd.DataFrame) -> pd.DataFrame:
    """Aggregate error categories by model configuration."""

    if error_dataframe.empty:
        return pd.DataFrame(
            columns=[
                "Error Category",
                "Model A Count",
                "Model B Count",
            ]
        )

    summary = defaultdict(lambda: {"Model A Count": 0, "Model B Count": 0})

    for row in error_dataframe.itertuples(index=False):
        category = str(row[5])
        configuration = str(row[6])

        if "No Feature Engineering" in configuration:
            summary[category]["Model A Count"] += 1
        else:
            summary[category]["Model B Count"] += 1

    rows = []
    for category, counts in sorted(summary.items()):
        rows.append(
            {
                "Error Category": category,
                "Model A Count": counts["Model A Count"],
                "Model B Count": counts["Model B Count"],
            }
        )

    return pd.DataFrame(rows)


def save_outputs(
    error_dataframe: pd.DataFrame,
    summary_dataframe: pd.DataFrame,
    error_output_file: Path,
    summary_output_file: Path,
) -> None:
    """Persist the per-error records and category summary."""

    error_output_file.parent.mkdir(parents=True, exist_ok=True)
    summary_output_file.parent.mkdir(parents=True, exist_ok=True)

    error_dataframe.to_csv(error_output_file, index=False)
    summary_dataframe.to_csv(summary_output_file, index=False)


def main() -> None:
    """Run the error-analysis workflow."""

    parser = argparse.ArgumentParser(
        description="Analyze A/B evaluation failures and summarize error categories."
    )
    parser.add_argument(
        "--input",
        default=str(INPUT_FILE),
        help="Path to the A/B detail CSV file.",
    )
    parser.add_argument(
        "--output-dir",
        default="output",
        help="Directory used for the error-analysis outputs.",
    )
    args = parser.parse_args()

    source_file = Path(args.input)
    output_dir = Path(args.output_dir)
    error_output_file = output_dir / "error_analysis.csv"
    summary_output_file = output_dir / "error_category_summary.csv"

    error_dataframe = build_records_from_detail_file(source_file)
    summary_dataframe = summarize_error_categories(error_dataframe)

    save_outputs(error_dataframe, summary_dataframe, error_output_file, summary_output_file)

    print(f"Wrote {error_output_file}")
    print(f"Wrote {summary_output_file}")


if __name__ == "__main__":
    main()
