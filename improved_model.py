"""
improved_model.py

MSAI 699 - Capstone Project
AI-Powered PII Detection and Masking Engine

Author:
Raghvendra Kamlesh

Description
-----------
Week 4 Improved Model

Improvements over baseline:

✔ Feature Engineering
✔ Hyperparameter Tuning
✔ Better Code Organization
✔ Logging
✔ Confidence Threshold
✔ Reusable Functions

Future Improvements

✔ SHAP Explainability
✔ Flask UI
✔ PDF Support
✔ DOCX Support
✔ JSON Support
"""

import json
import logging
import random
import re
from time import perf_counter
from typing import Dict
from typing import List
from typing import Optional

import numpy as np
import pandas as pd
import torch
from transformers import pipeline

from feature_engineering import clean_text


# ============================================================
# Configuration
# ============================================================

MODEL_NAME = "dslim/bert-base-NER"
RANDOM_SEED = 42

# Hyperparameter
# Change this value for experimentation
CONFIDENCE_THRESHOLD = 0.90

AUDIT_REPORT = "audit_report.csv"
SAMPLE_TEXT_FILE = "sample_text.txt"


# ============================================================
# Logger
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

# ============================================================
# Regex Patterns
# ============================================================

EMAIL_REGEX = r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"

PHONE_REGEX = (
    r"\(?(\d{3})\)?[-.\s]?"
    r"(\d{3})[-.\s]?"
    r"(\d{4})"
)

SSN_REGEX = r"\d{3}-\d{2}-\d{4}"


# ============================================================
# Load BERT Model
# ============================================================

logger.info("Loading BERT NER model...")

ner = pipeline(
    task="token-classification",
    model=MODEL_NAME,
    aggregation_strategy="simple"
)

logger.info("Model loaded successfully.")


# ============================================================
# Sample Data
# ============================================================

SAMPLE_TEXT = """
John Smith lives at 123 Main Street, New York.

His email address is JOHN.SMITH@gmail.com

His phone number is (212)5551234

His SSN is 123-45-6789

He works for JPMorgan Chase.
"""


# ============================================================
# Helper Function
# ============================================================

def build_result(
    entity: str,
    entity_type: str,
    confidence: float
) -> Dict:
    """
    Create a standardized dictionary for detected entities.
    """

    return {
        "Entity": entity,
        "Type": entity_type,
        "Confidence": round(confidence, 4)
    }


# ============================================================
# AI Detection
# ============================================================

def is_short_acronym_false_positive(entity: str, entity_type: str) -> bool:
    """Reject short uppercase acronyms that are not meaningful PII entities."""

    normalised_entity = str(entity).strip()
    entity_type = str(entity_type).upper()

    if entity_type not in {"ORG", "ORGANIZATION"}:
        return False

    if len(normalised_entity) > 5:
        return False

    if re.fullmatch(r"[A-Z]{2,5}", normalised_entity):
        return True

    return False


def detect_using_bert(text: str) -> List[Dict]:
    """
    Detect PII using BERT NER.

    Hyperparameter:
    Only keep predictions above the configured confidence threshold.
    """

    logger.info(
        "Running BERT with confidence threshold %.2f",
        CONFIDENCE_THRESHOLD
    )

    entities = ner(text)

    results = []

    for entity in entities:

        if entity["score"] >= CONFIDENCE_THRESHOLD:
            entity_text = str(entity["word"])
            entity_type = str(entity["entity_group"])

            if is_short_acronym_false_positive(
                entity=entity_text,
                entity_type=entity_type
            ):
                continue

            results.append(

                build_result(
                    entity_text,
                    entity_type,
                    entity["score"]
                )

            )

    logger.info(
        "BERT detected %d entities.",
        len(results)
    )

    return results


# ============================================================
# Regex Detection
# ============================================================

def detect_using_regex(text: str) -> List[Dict]:
    """
    Detect structured PII using Regular Expressions.

    Detects:

    • Email
    • Phone
    • SSN
    """

    logger.info("Running Regex Detection...")

    results = []

    # --------------------------------------------------------
    # Emails
    # --------------------------------------------------------

    emails = re.findall(
        EMAIL_REGEX,
        text
    )

    for email in emails:

        results.append(

            build_result(
                email,
                "EMAIL",
                1.0
            )

        )

    # --------------------------------------------------------
    # Phones
    # --------------------------------------------------------

    phones = re.finditer(
        PHONE_REGEX,
        text
    )

    for phone in phones:

        normalized_phone = (
            f"{phone.group(1)}-"
            f"{phone.group(2)}-"
            f"{phone.group(3)}"
        )

        results.append(

            build_result(
                normalized_phone,
                "PHONE",
                1.0
            )

        )

    # --------------------------------------------------------
    # SSN
    # --------------------------------------------------------

    ssns = re.findall(
        SSN_REGEX,
        text
    )

    for ssn in ssns:

        results.append(

            build_result(
                ssn,
                "SSN",
                1.0
            )

        )

    logger.info(
        "Regex detected %d entities.",
        len(results)
    )

    return results

# ============================================================
# Remove Duplicate Results
# ============================================================

def remove_duplicate_results(results: List[Dict]) -> List[Dict]:
    """
    Remove duplicate PII detection results.

    A duplicate is defined as having the same entity value
    and entity type.

    If duplicates have different confidence scores, the result
    with the highest confidence score is retained.
    """

    unique_results = {}

    for result in results:
        entity = str(result["Entity"]).strip()
        entity_type = str(result["Type"]).strip()
        confidence = float(result["Confidence"])

        if not entity:
            continue

        unique_key = (
            entity.lower(),
            entity_type.upper()
        )

        existing_result = unique_results.get(unique_key)

        if (
            existing_result is None
            or confidence > float(existing_result["Confidence"])
        ):
            unique_results[unique_key] = result

    cleaned_results = list(unique_results.values())

    logger.info(
        "Removed duplicates. %d unique entities remain.",
        len(cleaned_results)
    )

    return cleaned_results


# ============================================================
# Combine Detection Results
# ============================================================

def combine_detection_results(
    bert_results: List[Dict],
    regex_results: List[Dict]
) -> List[Dict]:
    """
    Combine results from the BERT model and regex detection.

    Parameters
    ----------
    bert_results:
        Entities detected by the BERT NER model.

    regex_results:
        Structured PII detected using regular expressions.

    Returns
    -------
    List[Dict]
        Combined and deduplicated detection results.
    """

    logger.info("Combining BERT and regex results...")

    combined_results = bert_results + regex_results

    combined_results = remove_duplicate_results(combined_results)

    # Sort the results alphabetically by entity type and entity value
    combined_results.sort(
        key=lambda item: (
            str(item["Type"]),
            str(item["Entity"])
        )
    )

    logger.info(
        "Combined detection contains %d unique entities.",
        len(combined_results)
    )

    return combined_results


# ============================================================
# Masking Helper Functions
# ============================================================

def create_masked_value(
    entity: str,
    entity_type: str
) -> str:
    """
    Create a masked representation based on the PII type.

    Examples
    --------
    EMAIL:
        john.smith@gmail.com
        becomes
        j*********@gmail.com

    PHONE:
        212-555-1234
        becomes
        ***-***-1234

    SSN:
        123-45-6789
        becomes
        ***-**-6789

    Other entities:
        John Smith
        becomes
        **********
    """

    entity_type = entity_type.upper()

    # --------------------------------------------------------
    # Email masking
    # --------------------------------------------------------

    if entity_type == "EMAIL" and "@" in entity:
        local_part, domain_part = entity.split("@", 1)

        if local_part:
            masked_local_part = (
                local_part[0]
                + "*" * max(len(local_part) - 1, 1)
            )
        else:
            masked_local_part = "***"

        return f"{masked_local_part}@{domain_part}"

    # --------------------------------------------------------
    # Phone masking
    # --------------------------------------------------------

    if entity_type == "PHONE":
        digits = re.sub(r"\D", "", entity)

        if len(digits) >= 4:
            return f"***-***-{digits[-4:]}"

        return "*" * len(entity)

    # --------------------------------------------------------
    # SSN masking
    # --------------------------------------------------------

    if entity_type == "SSN":
        digits = re.sub(r"\D", "", entity)

        if len(digits) == 9:
            return f"***-**-{digits[-4:]}"

        return "*" * len(entity)

    # --------------------------------------------------------
    # General masking for names, locations and organizations
    # --------------------------------------------------------

    masked_characters = []

    for character in entity:
        if character.isspace():
            masked_characters.append(" ")
        elif character in "-,.'":
            masked_characters.append(character)
        else:
            masked_characters.append("*")

    return "".join(masked_characters)


# ============================================================
# Mask Text
# ============================================================

def mask_text(
    text: str,
    results: List[Dict]
) -> str:
    """
    Mask detected PII values in the supplied text.

    Longer entities are masked first. This prevents a shorter
    entity from being replaced before a longer matching value.

    Example:
        If both "New York" and "York" are detected,
        "New York" is replaced first.
    """

    logger.info("Masking detected PII...")

    masked_text = text

    sorted_results = sorted(
        results,
        key=lambda item: len(str(item["Entity"])),
        reverse=True
    )

    for result in sorted_results:
        entity = str(result["Entity"]).strip()
        entity_type = str(result["Type"]).strip()

        if not entity:
            continue

        replacement = create_masked_value(
            entity=entity,
            entity_type=entity_type
        )

        # Escape special regex characters in the detected entity
        escaped_entity = re.escape(entity)

        # Replace every matching instance without changing case behavior
        masked_text = re.sub(
            escaped_entity,
            replacement,
            masked_text,
            flags=re.IGNORECASE
        )

    logger.info("PII masking completed.")

    return masked_text


# ============================================================
# Add Explanation
# ============================================================

def create_explanation(
    entity_type: str,
    detection_method: str,
    confidence: float
) -> str:
    """
    Generate a simple human-readable explanation for each result.

    This is not the final SHAP implementation. It provides a basic
    explanation that can be included in the audit report until the
    explainability module is added.
    """

    entity_type = entity_type.upper()

    explanations = {
        "PER": (
            "The BERT Named Entity Recognition model identified this "
            "text as a person name based on the surrounding context."
        ),
        "PERSON": (
            "The BERT Named Entity Recognition model identified this "
            "text as a person name based on the surrounding context."
        ),
        "LOC": (
            "The BERT model identified this text as a geographic "
            "location based on the words and context around it."
        ),
        "LOCATION": (
            "The BERT model identified this text as a geographic "
            "location based on the words and context around it."
        ),
        "ORG": (
            "The BERT model identified this text as an organization "
            "or company name based on its context."
        ),
        "ORGANIZATION": (
            "The BERT model identified this text as an organization "
            "or company name based on its context."
        ),
        "EMAIL": (
            "The value matched the standard structure of an email "
            "address using a regular expression rule."
        ),
        "PHONE": (
            "The value matched a recognized United States phone "
            "number pattern using a regular expression rule."
        ),
        "SSN": (
            "The value matched the standard United States Social "
            "Security Number format using a regular expression rule."
        )
    }

    explanation = explanations.get(
        entity_type,
        "The value matched a configured PII detection rule or model label."
    )

    return (
        f"{explanation} Detection method: {detection_method}. "
        f"Confidence score: {confidence:.4f}."
    )


# ============================================================
# Enrich Audit Results
# ============================================================

def add_audit_information(
    bert_results: List[Dict],
    regex_results: List[Dict]
) -> List[Dict]:
    """
    Add detection method and explanation fields before the results
    are written to the audit report.
    """

    enriched_results = []

    for result in bert_results:
        enriched_result = result.copy()

        confidence = float(enriched_result["Confidence"])

        enriched_result["Detection Method"] = "BERT NER"
        enriched_result["Explanation"] = create_explanation(
            entity_type=str(enriched_result["Type"]),
            detection_method="BERT NER",
            confidence=confidence
        )

        enriched_results.append(enriched_result)

    for result in regex_results:
        enriched_result = result.copy()

        confidence = float(enriched_result["Confidence"])

        enriched_result["Detection Method"] = "Regex"
        enriched_result["Explanation"] = create_explanation(
            entity_type=str(enriched_result["Type"]),
            detection_method="Regex",
            confidence=confidence
        )

        enriched_results.append(enriched_result)

    enriched_results = remove_duplicate_results(enriched_results)

    return enriched_results


# ============================================================
# Generate Audit Report
# ============================================================

def generate_audit_report(
    results: List[Dict],
    output_file: str = AUDIT_REPORT
) -> pd.DataFrame:
    """
    Generate a CSV audit report containing detected PII.

    The audit report contains:

    - Entity
    - Type
    - Confidence
    - Detection Method
    - Explanation
    """

    logger.info(
        "Generating audit report: %s",
        output_file
    )

    report_columns = [
        "Entity",
        "Type",
        "Confidence",
        "Detection Method",
        "Explanation"
    ]

    if not results:
        audit_dataframe = pd.DataFrame(columns=report_columns)
    else:
        audit_dataframe = pd.DataFrame(results)

        for column in report_columns:
            if column not in audit_dataframe.columns:
                audit_dataframe[column] = ""

        audit_dataframe = audit_dataframe[report_columns]

        audit_dataframe = audit_dataframe.sort_values(
            by=["Type", "Entity"],
            ascending=[True, True]
        )

    audit_dataframe.to_csv(
        output_file,
        index=False
    )

    logger.info(
        "Audit report saved successfully with %d records.",
        len(audit_dataframe)
    )

    return audit_dataframe


# ============================================================
# Process Text
# ============================================================

def process_text(
    raw_text: str,
    confidence_threshold: float = CONFIDENCE_THRESHOLD,
    audit_report_file: Optional[str] = None,
    apply_feature_engineering: bool = True
) -> Dict:
    """
    Execute the complete improved PII detection process.

    Processing Steps
    ----------------
    1. Validate input.
    2. Optionally apply feature engineering.
    3. Run BERT Named Entity Recognition.
    4. Run regex-based PII detection.
    5. Combine and deduplicate results.
    6. Mask the detected PII.
    7. Generate an audit report.

    Parameters
    ----------
    raw_text:
        Original input text.

    confidence_threshold:
        Minimum BERT confidence score required to retain an entity.

    audit_report_file:
        Optional name or path of the CSV audit report. When omitted,
        the audit report is returned in-memory instead of being written to disk.

    apply_feature_engineering:
        When True, clean_text() is applied before detection.
        When False, detection runs on the original text.

    Returns
    -------
    Dict
        A dictionary containing original text, cleaned text,
        detected entities, masked text and audit DataFrame.
    """

    if not isinstance(raw_text, str):
        raise TypeError("raw_text must be provided as a string.")

    if not raw_text.strip():
        raise ValueError("raw_text cannot be empty.")

    if not 0.0 <= confidence_threshold <= 1.0:
        raise ValueError(
            "confidence_threshold must be between 0.0 and 1.0."
        )

    start_time = perf_counter()

    logger.info("=" * 60)
    logger.info("Starting improved PII detection process.")
    logger.info(
        "Selected BERT confidence threshold: %.2f",
        confidence_threshold
    )

    # --------------------------------------------------------
    # Feature engineering
    # --------------------------------------------------------

    if apply_feature_engineering:
        cleaned_text = clean_text(raw_text)
    else:
        cleaned_text = raw_text

    # --------------------------------------------------------
    # BERT detection using the supplied threshold
    # --------------------------------------------------------

    raw_bert_entities = ner(cleaned_text)

    bert_results = []

    for entity in raw_bert_entities:
        score = float(entity["score"])
        entity_text = str(entity["word"])
        entity_type = str(entity["entity_group"])

        if score >= confidence_threshold:
            if is_short_acronym_false_positive(
                entity=entity_text,
                entity_type=entity_type
            ):
                continue

            bert_results.append(
                build_result(
                    entity=entity_text,
                    entity_type=entity_type,
                    confidence=score
                )
            )

    logger.info(
        "BERT retained %d entities at threshold %.2f.",
        len(bert_results),
        confidence_threshold
    )

    # --------------------------------------------------------
    # Regex detection
    # --------------------------------------------------------

    regex_results = detect_using_regex(cleaned_text)

    # --------------------------------------------------------
    # Combine results for masking
    # --------------------------------------------------------

    combined_results = combine_detection_results(
        bert_results=bert_results,
        regex_results=regex_results
    )

    # --------------------------------------------------------
    # Add explanations and detection methods
    # --------------------------------------------------------

    audit_results = add_audit_information(
        bert_results=bert_results,
        regex_results=regex_results
    )

    # --------------------------------------------------------
    # Mask detected values
    # --------------------------------------------------------

    masked_text = mask_text(
        text=cleaned_text,
        results=combined_results
    )

    # --------------------------------------------------------
    # Generate audit report when a file path is supplied
    # --------------------------------------------------------

    if audit_report_file:
        audit_dataframe = generate_audit_report(
            results=audit_results,
            output_file=audit_report_file
        )
    else:
        audit_dataframe = pd.DataFrame(audit_results)

    processing_time = perf_counter() - start_time

    logger.info("Improved PII detection process completed.")
    logger.info("=" * 60)

    return {
        "original_text": raw_text,
        "cleaned_text": cleaned_text,
        "bert_results": bert_results,
        "regex_results": regex_results,
        "combined_results": combined_results,
        "masked_text": masked_text,
        "audit_dataframe": audit_dataframe,
        "confidence_threshold": confidence_threshold,
        "processing_time": round(processing_time, 6)
    }

# ============================================================
# Display Processing Results
# ============================================================

def display_results(processing_result: Dict) -> None:
    """
    Display the original text, cleaned text, detected entities,
    masked output and confidence threshold in the console.
    """

    print("\n" + "=" * 70)
    print("IMPROVED PII DETECTION MODEL")
    print("=" * 70)

    print(
        "\nConfidence Threshold:",
        processing_result["confidence_threshold"]
    )

    print("\n" + "=" * 70)
    print("ORIGINAL TEXT")
    print("=" * 70)
    print(processing_result["original_text"])

    print("\n" + "=" * 70)
    print("CLEANED TEXT AFTER FEATURE ENGINEERING")
    print("=" * 70)
    print(processing_result["cleaned_text"])

    print("\n" + "=" * 70)
    print("DETECTED PII ENTITIES")
    print("=" * 70)

    combined_results = processing_result["combined_results"]

    if not combined_results:
        print("No PII entities were detected.")
    else:
        results_dataframe = pd.DataFrame(combined_results)

        print(
            results_dataframe.to_string(
                index=False
            )
        )

    print("\n" + "=" * 70)
    print("MASKED TEXT")
    print("=" * 70)
    print(processing_result["masked_text"])

    print("\n" + "=" * 70)
    print("AUDIT REPORT")
    print("=" * 70)

    audit_dataframe = processing_result["audit_dataframe"]

    if audit_dataframe.empty:
        print("The audit report does not contain any records.")
    else:
        print(
            audit_dataframe[
                [
                    "Entity",
                    "Type",
                    "Confidence",
                    "Detection Method"
                ]
            ].to_string(
                index=False
            )
        )


# ============================================================
# Hyperparameter Threshold Experiment
# ============================================================

def run_threshold_experiment(
    text: str,
    thresholds: List[float]
) -> pd.DataFrame:
    """
    Experiment with multiple BERT confidence thresholds.

    The confidence threshold is treated as a hyperparameter.

    For each threshold, the experiment records:

    - Number of BERT entities
    - Number of regex entities
    - Total entities
    - Average BERT confidence
    - Minimum BERT confidence
    - Maximum BERT confidence

    This report helps compare how the threshold changes the
    number and confidence of detected entities.

    Formal accuracy, precision, recall and F1-score will be
    calculated in evaluation.py using labeled test data.
    """

    if not isinstance(text, str):
        raise TypeError("text must be provided as a string.")

    if not text.strip():
        raise ValueError("text cannot be empty.")

    if not thresholds:
        raise ValueError(
            "At least one confidence threshold must be provided."
        )

    logger.info("Starting hyperparameter threshold experiment...")

    cleaned_text = clean_text(text)

    # Run BERT only once so the experiment is faster.
    raw_bert_entities = ner(cleaned_text)

    # Regex predictions do not depend on the BERT threshold.
    regex_results = detect_using_regex(cleaned_text)

    experiment_rows = []

    for threshold in thresholds:

        if not 0.0 <= threshold <= 1.0:
            raise ValueError(
                f"Invalid threshold {threshold}. "
                "All thresholds must be between 0.0 and 1.0."
            )

        retained_bert_results = []

        for entity in raw_bert_entities:
            score = float(entity["score"])
            entity_text = str(entity["word"])
            entity_type = str(entity["entity_group"])

            if score >= threshold:
                if is_short_acronym_false_positive(
                    entity=entity_text,
                    entity_type=entity_type
                ):
                    continue

                retained_bert_results.append(
                    build_result(
                        entity=entity_text,
                        entity_type=entity_type,
                        confidence=score
                    )
                )

        retained_bert_results = remove_duplicate_results(
            retained_bert_results
        )

        combined_results = combine_detection_results(
            bert_results=retained_bert_results,
            regex_results=regex_results
        )

        bert_confidences = [
            float(result["Confidence"])
            for result in retained_bert_results
        ]

        if bert_confidences:
            average_confidence = (
                sum(bert_confidences) / len(bert_confidences)
            )
            minimum_confidence = min(bert_confidences)
            maximum_confidence = max(bert_confidences)
        else:
            average_confidence = 0.0
            minimum_confidence = 0.0
            maximum_confidence = 0.0

        experiment_rows.append(
            {
                "Confidence Threshold": threshold,
                "BERT Entity Count": len(retained_bert_results),
                "Regex Entity Count": len(regex_results),
                "Total Entity Count": len(combined_results),
                "Average BERT Confidence": round(
                    average_confidence,
                    4
                ),
                "Minimum BERT Confidence": round(
                    minimum_confidence,
                    4
                ),
                "Maximum BERT Confidence": round(
                    maximum_confidence,
                    4
                )
            }
        )

    experiment_dataframe = pd.DataFrame(experiment_rows)

    logger.info(
        "Threshold experiment completed for %d values.",
        len(thresholds)
    )

    return experiment_dataframe


# ============================================================
# Save Hyperparameter Experiment
# ============================================================

def save_threshold_experiment(
    experiment_dataframe: pd.DataFrame,
    output_file: str = "hyperparameter_results.csv"
) -> None:
    """
    Save confidence-threshold experiment results to a CSV file.
    """

    if not isinstance(experiment_dataframe, pd.DataFrame):
        raise TypeError(
            "experiment_dataframe must be a pandas DataFrame."
        )

    experiment_dataframe.to_csv(
        output_file,
        index=False
    )

    logger.info(
        "Hyperparameter experiment saved as %s.",
        output_file
    )


# ============================================================
# Display Hyperparameter Experiment
# ============================================================

def display_threshold_experiment(
    experiment_dataframe: pd.DataFrame
) -> None:
    """
    Display confidence-threshold experiment results.
    """

    print("\n" + "=" * 70)
    print("HYPERPARAMETER TUNING RESULTS")
    print("=" * 70)

    print(
        experiment_dataframe.to_string(
            index=False
        )
    )

    print("\nInterpretation:")
    print(
        "- Lower thresholds usually retain more BERT predictions."
    )
    print(
        "- Higher thresholds usually improve confidence and precision."
    )
    print(
        "- Higher thresholds may reduce recall by rejecting valid entities."
    )
    print(
        "- Formal precision, recall and F1-score will be calculated "
        "with labeled data in evaluation.py."
    )


# ============================================================
# Optional JSON Loader
# ============================================================

def load_json_as_text(
    json_file: str
) -> str:
    """
    Load a JSON file and convert all string and numeric values
    into plain text for PII detection.

    This allows sample_data.json to be used with the improved model.

    Parameters
    ----------
    json_file:
        Path to the JSON input file.

    Returns
    -------
    str
        Flattened JSON values separated by line breaks.
    """

    logger.info(
        "Loading JSON input from %s.",
        json_file
    )

    try:
        with open(
            json_file,
            mode="r",
            encoding="utf-8"
        ) as file:
            json_data = json.load(file)

    except FileNotFoundError as error:
        raise FileNotFoundError(
            f"JSON file was not found: {json_file}"
        ) from error

    except json.JSONDecodeError as error:
        raise ValueError(
            f"Invalid JSON format in file: {json_file}"
        ) from error

    extracted_values = []

    def extract_values(value) -> None:
        """
        Recursively extract values from dictionaries and lists.
        """

        if isinstance(value, dict):
            for key, nested_value in value.items():
                extracted_values.append(
                    f"{key}:"
                )
                extract_values(nested_value)

        elif isinstance(value, list):
            for item in value:
                extract_values(item)

        elif value is not None:
            extracted_values.append(
                str(value)
            )

    extract_values(json_data)

    json_text = "\n".join(extracted_values)

    logger.info(
        "JSON input loaded successfully."
    )

    return json_text


# ============================================================
# Text Loader
# ============================================================

def load_text_file(
    text_file: str
) -> str:
    """
    Load plain text from a file for PII detection.

    Parameters
    ----------
    text_file:
        Path to the input text file.

    Returns
    -------
    str
        The file contents.
    """

    logger.info(
        "Loading sample text from %s.",
        text_file
    )

    try:
        with open(
            text_file,
            mode="r",
            encoding="utf-8"
        ) as file:
            text = file.read()

    except FileNotFoundError as error:
        raise FileNotFoundError(
            f"Text file was not found: {text_file}"
        ) from error

    if not text.strip():
        raise ValueError(
            f"Text file is empty: {text_file}"
        )

    logger.info(
        "Sample text loaded successfully."
    )

    return text


# ============================================================
# Main Program
# ============================================================

def main() -> None:
    """
    Run the Week 4 improved PII detection model.

    The program performs:

    1. Feature engineering
    2. BERT-based entity detection
    3. Regex-based PII detection
    4. Confidence threshold filtering
    5. PII masking
    6. Audit report generation
    7. Hyperparameter threshold experimentation
    """

    print("\nStarting Week 4 Improved Model...")

    # --------------------------------------------------------
    # Choose input source
    # --------------------------------------------------------

    input_text = load_text_file(SAMPLE_TEXT_FILE)

    # To process sample_data.json instead, replace the previous
    # line with:
    #
    # input_text = load_json_as_text("sample_data.json")

    # --------------------------------------------------------
    # Run the main improved model
    # --------------------------------------------------------

    processing_result = process_text(
        raw_text=input_text,
        confidence_threshold=CONFIDENCE_THRESHOLD,
        audit_report_file="improved_audit_report.csv",
        apply_feature_engineering=True
    )

    display_results(
        processing_result
    )

    # --------------------------------------------------------
    # Run confidence-threshold hyperparameter tuning
    # --------------------------------------------------------

    threshold_values = [
        0.50,
        0.70,
        0.80,
        0.90,
        0.95
    ]

    threshold_results = run_threshold_experiment(
        text=input_text,
        thresholds=threshold_values
    )

    display_threshold_experiment(
        threshold_results
    )

    save_threshold_experiment(
        experiment_dataframe=threshold_results,
        output_file="hyperparameter_results.csv"
    )

    print("\n" + "=" * 70)
    print("FILES GENERATED")
    print("=" * 70)
    print("1. improved_audit_report.csv")
    print("2. hyperparameter_results.csv")

    print("\nImproved model execution completed successfully.")


# ============================================================
# Program Entry Point
# ============================================================

if __name__ == "__main__":
    try:
        main()

    except KeyboardInterrupt:
        logger.warning(
            "Program execution was interrupted by the user."
        )

    except Exception as error:
        logger.exception(
            "The improved model failed: %s",
            error
        )
        raise