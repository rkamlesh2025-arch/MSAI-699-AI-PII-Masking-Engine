"""
evaluation.py

MSAI 699 - Capstone Project
AI-Powered PII Detection and Masking Engine

Week 4:
Model Evaluation and Hyperparameter Comparison

Author:
Raghvendra Kamlesh

Python Version:
3.8

Description
-----------
This script evaluates the PII detection model using a manually labeled
test dataset.

The script compares:

1. Baseline processing without feature engineering
2. Improved processing with feature engineering
3. Multiple BERT confidence thresholds

Metrics Generated
-----------------
- Entity-level accuracy
- Precision
- Recall
- F1-score
- Sample-level exact-match accuracy
- True positives
- False positives
- False negatives

Files Generated
---------------
1. evaluation_summary.csv
2. evaluation_details.csv
3. best_model_predictions.csv
4. classification_report.txt
"""

import json
import logging
import re
from time import perf_counter
from typing import Dict, List, Set, Tuple

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score
)

from feature_engineering import clean_text
from improved_model import (
    build_result,
    detect_using_regex,
    ner,
    remove_duplicate_results
)


# ============================================================
# Configuration
# ============================================================

THRESHOLDS = [
    0.50,
    0.70,
    0.80,
    0.90,
    0.95
]

EVALUATION_SUMMARY_FILE = "evaluation_summary.csv"
EVALUATION_DETAILS_FILE = "evaluation_details.csv"
BEST_PREDICTIONS_FILE = "best_model_predictions.csv"
CLASSIFICATION_REPORT_FILE = "classification_report.txt"
AB_TEST_SUMMARY_FILE = "ab_test_summary.csv"
AB_TEST_DETAILS_FILE = "ab_test_details.csv"
AB_TEST_REPORT_FILE = "ab_test_classification_report.txt"


# ============================================================
# Logger
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)


# ============================================================
# Label Normalization
# ============================================================

LABEL_MAPPING = {
    "PER": "PERSON",
    "PERSON": "PERSON",
    "LOC": "LOCATION",
    "LOCATION": "LOCATION",
    "ORG": "ORGANIZATION",
    "ORGANIZATION": "ORGANIZATION",
    "EMAIL": "EMAIL",
    "PHONE": "PHONE",
    "SSN": "SSN"
}


def normalize_label(entity_type: str) -> str:
    """
    Convert model labels into consistent evaluation labels.

    Examples
    --------
    PER -> PERSON
    LOC -> LOCATION
    ORG -> ORGANIZATION
    """

    normalized_type = str(entity_type).strip().upper()

    return LABEL_MAPPING.get(
        normalized_type,
        normalized_type
    )


def normalize_entity_value(value: str) -> str:
    """
    Normalize an entity value before comparing it with the expected label.

    Normalization includes:

    - Lowercasing
    - Removing unnecessary punctuation
    - Normalizing whitespace
    - Normalizing phone-number digits
    """

    value = str(value).strip().lower()

    # Normalize multiple spaces
    value = re.sub(r"\s+", " ", value)

    # Remove spaces before punctuation
    value = re.sub(r"\s+([.,;:])", r"\1", value)

    return value


# ============================================================
# Evaluation Dataset
# ============================================================

EVALUATION_DATASET: List[Dict] = [
    {
        "id": 1,
        "text": (
            "John Smith lives in New York and works for "
            "JPMorgan Chase."
        ),
        "expected_entities": [
            ("John Smith", "PERSON"),
            ("New York", "LOCATION"),
            ("JPMorgan Chase", "ORGANIZATION")
        ]
    },
    {
        "id": 2,
        "text": (
            "Please contact Sarah Johnson at "
            "sarah.johnson@gmail.com."
        ),
        "expected_entities": [
            ("Sarah Johnson", "PERSON"),
            ("sarah.johnson@gmail.com", "EMAIL")
        ]
    },
    {
        "id": 3,
        "text": (
            "Michael Brown can be reached at 973-555-7821."
        ),
        "expected_entities": [
            ("Michael Brown", "PERSON"),
            ("973-555-7821", "PHONE")
        ]
    },
    {
        "id": 4,
        "text": (
            "The customer's SSN is 456-78-9012."
        ),
        "expected_entities": [
            ("456-78-9012", "SSN")
        ]
    },
    {
        "id": 5,
        "text": (
            "Emily Davis moved from Boston to Chicago."
        ),
        "expected_entities": [
            ("Emily Davis", "PERSON"),
            ("Boston", "LOCATION"),
            ("Chicago", "LOCATION")
        ]
    },
    {
        "id": 6,
        "text": (
            "Robert Wilson works at Microsoft in Seattle."
        ),
        "expected_entities": [
            ("Robert Wilson", "PERSON"),
            ("Microsoft", "ORGANIZATION"),
            ("Seattle", "LOCATION")
        ]
    },
    {
        "id": 7,
        "text": (
            "The application belongs to Linda Martinez, and her "
            "email is LINDA.MARTINEZ@EXAMPLE.COM."
        ),
        "expected_entities": [
            ("Linda Martinez", "PERSON"),
            ("linda.martinez@example.com", "EMAIL")
        ]
    },
    {
        "id": 8,
        "text": (
            "David Anderson's phone number is (212)5551234."
        ),
        "expected_entities": [
            ("David Anderson", "PERSON"),
            ("212-555-1234", "PHONE")
        ]
    },
    {
        "id": 9,
        "text": (
            "Jennifer Thomas works for Bank of America "
            "in Charlotte."
        ),
        "expected_entities": [
            ("Jennifer Thomas", "PERSON"),
            ("Bank of America", "ORGANIZATION"),
            ("Charlotte", "LOCATION")
        ]
    },
    {
        "id": 10,
        "text": (
            "Send the completed form to james.white@yahoo.com "
            "or call 646.555.9090."
        ),
        "expected_entities": [
            ("james.white@yahoo.com", "EMAIL"),
            ("646-555-9090", "PHONE")
        ]
    },
    {
        "id": 11,
        "text": (
            "Elizabeth Moore has Social Security Number "
            "321-54-9876."
        ),
        "expected_entities": [
            ("Elizabeth Moore", "PERSON"),
            ("321-54-9876", "SSN")
        ]
    },
    {
        "id": 12,
        "text": (
            "William Taylor joined Google in California."
        ),
        "expected_entities": [
            ("William Taylor", "PERSON"),
            ("Google", "ORGANIZATION"),
            ("California", "LOCATION")
        ]
    },
    {
        "id": 13,
        "text": (
            "The KYC record was reviewed and approved yesterday."
        ),
        "expected_entities": []
    },
    {
        "id": 14,
        "text": (
            "Customer risk classification is low and no sensitive "
            "information is present."
        ),
        "expected_entities": []
    },
    {
        "id": 15,
        "text": (
            "Maria Garcia,,,, lives in Miami and works for Citibank."
        ),
        "expected_entities": [
            ("Maria Garcia", "PERSON"),
            ("Miami", "LOCATION"),
            ("Citibank", "ORGANIZATION")
        ]
    },
    {
        "id": 16,
        "text": (
            "Contact THOMAS.HARRIS@BANK.COM regarding the KYC case."
        ),
        "expected_entities": [
            ("thomas.harris@bank.com", "EMAIL")
        ]
    },
    {
        "id": 17,
        "text": (
            "Patricia Clark can be contacted using 201 555 7788."
        ),
        "expected_entities": [
            ("Patricia Clark", "PERSON"),
            ("201-555-7788", "PHONE")
        ]
    },
    {
        "id": 18,
        "text": (
            "Christopher Lewis lives in San Francisco."
        ),
        "expected_entities": [
            ("Christopher Lewis", "PERSON"),
            ("San Francisco", "LOCATION")
        ]
    },
    {
        "id": 19,
        "text": (
            "Daniel Walker works at Wells Fargo in New York."
        ),
        "expected_entities": [
            ("Daniel Walker", "PERSON"),
            ("Wells Fargo", "ORGANIZATION"),
            ("New York", "LOCATION")
        ]
    },
    {
        "id": 20,
        "text": (
            "The applicant is Nancy Hall, SSN 111-22-3333, "
            "phone 732-555-4000."
        ),
        "expected_entities": [
            ("Nancy Hall", "PERSON"),
            ("111-22-3333", "SSN"),
            ("732-555-4000", "PHONE")
        ]
    }
]


# ============================================================
# Entity Conversion Helpers
# ============================================================

def entity_to_tuple(
    entity_value: str,
    entity_type: str
) -> Tuple[str, str]:
    """
    Convert an entity into a normalized tuple.

    The tuple structure is:

    (normalized entity value, normalized entity type)
    """

    return (
        normalize_entity_value(entity_value),
        normalize_label(entity_type)
    )


def expected_entities_to_set(
    expected_entities: List[Tuple[str, str]]
) -> Set[Tuple[str, str]]:
    """
    Convert expected entity labels into a normalized set.
    """

    return {
        entity_to_tuple(entity_value, entity_type)
        for entity_value, entity_type in expected_entities
    }


def predicted_entities_to_set(
    predicted_entities: List[Dict]
) -> Set[Tuple[str, str]]:
    """
    Convert model prediction dictionaries into a normalized set.
    """

    return {
        entity_to_tuple(
            entity_value=result["Entity"],
            entity_type=result["Type"]
        )
        for result in predicted_entities
    }


# ============================================================
# Detection Functions
# ============================================================

def detect_entities(
    text: str,
    confidence_threshold: float,
    apply_feature_engineering: bool
) -> List[Dict]:
    """
    Detect PII entities using BERT and regex.

    Parameters
    ----------
    text:
        Input text.

    confidence_threshold:
        Minimum confidence score accepted for a BERT prediction.

    apply_feature_engineering:
        When True, clean_text() is applied before detection.

    Returns
    -------
    List[Dict]
        Combined BERT and regex results.
    """

    if apply_feature_engineering:
        processed_text = clean_text(text)
    else:
        processed_text = text

    raw_bert_entities = ner(processed_text)

    bert_results = []

    for entity in raw_bert_entities:
        score = float(entity["score"])

        if score >= confidence_threshold:
            bert_results.append(
                build_result(
                    entity=str(entity["word"]),
                    entity_type=str(entity["entity_group"]),
                    confidence=score
                )
            )

    regex_results = detect_using_regex(processed_text)

    combined_results = bert_results + regex_results

    return remove_duplicate_results(combined_results)


# ============================================================
# Metric Calculation
# ============================================================

def calculate_entity_metrics(
    true_positive_count: int,
    false_positive_count: int,
    false_negative_count: int
) -> Dict:
    """
    Calculate entity-level evaluation metrics.

    Precision
    ---------
    Correct predictions divided by all predictions.

    Recall
    ------
    Correct predictions divided by all expected entities.

    F1-score
    --------
    Harmonic mean of precision and recall.

    Entity accuracy
    ---------------
    True positives divided by true positives, false positives,
    and false negatives.

    This entity accuracy is similar to a Jaccard-style exact-match
    score for extracted entities.
    """

    precision_denominator = (
        true_positive_count + false_positive_count
    )

    recall_denominator = (
        true_positive_count + false_negative_count
    )

    accuracy_denominator = (
        true_positive_count
        + false_positive_count
        + false_negative_count
    )

    if precision_denominator == 0:
        precision = 0.0
    else:
        precision = (
            true_positive_count / precision_denominator
        )

    if recall_denominator == 0:
        recall = 0.0
    else:
        recall = (
            true_positive_count / recall_denominator
        )

    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = (
            2 * precision * recall
            / (precision + recall)
        )

    if accuracy_denominator == 0:
        entity_accuracy = 1.0
    else:
        entity_accuracy = (
            true_positive_count / accuracy_denominator
        )

    return {
        "Entity Accuracy": entity_accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    }


# ============================================================
# Evaluate One Configuration
# ============================================================

def evaluate_configuration(
    dataset: List[Dict],
    configuration_name: str,
    confidence_threshold: float,
    apply_feature_engineering: bool
) -> Tuple[Dict, List[Dict], List[str], List[str]]:
    """
    Evaluate one model configuration against the full dataset.

    Returns
    -------
    summary:
        Overall metrics for the configuration.

    detail_rows:
        Per-sample evaluation results.

    expected_type_labels:
        Entity-type labels used for classification reporting.

    predicted_type_labels:
        Corresponding predicted entity-type labels.
    """

    logger.info(
        "Evaluating configuration: %s",
        configuration_name
    )

    total_true_positives = 0
    total_false_positives = 0
    total_false_negatives = 0
    exact_match_results = []
    detail_rows = []
    total_processing_time = 0.0

    expected_type_labels = []
    predicted_type_labels = []

    for sample in dataset:
        sample_id = sample["id"]
        sample_text = sample["text"]

        expected_set = expected_entities_to_set(
            sample["expected_entities"]
        )

        sample_start_time = perf_counter()
        detected_results = detect_entities(
            text=sample_text,
            confidence_threshold=confidence_threshold,
            apply_feature_engineering=apply_feature_engineering
        )
        sample_processing_time = perf_counter() - sample_start_time
        total_processing_time += sample_processing_time

        predicted_set = predicted_entities_to_set(
            detected_results
        )

        true_positives = expected_set.intersection(
            predicted_set
        )

        false_positives = predicted_set.difference(
            expected_set
        )

        false_negatives = expected_set.difference(
            predicted_set
        )

        total_true_positives += len(true_positives)
        total_false_positives += len(false_positives)
        total_false_negatives += len(false_negatives)

        sample_exact_match = (
            expected_set == predicted_set
        )

        exact_match_results.append(
            1 if sample_exact_match else 0
        )

        detail_rows.append(
            {
                "Configuration": configuration_name,
                "Sample ID": sample_id,
                "Original Text": sample_text,
                "Expected Entities": format_entity_set(
                    expected_set
                ),
                "Predicted Entities": format_entity_set(
                    predicted_set
                ),
                "True Positives": format_entity_set(
                    true_positives
                ),
                "False Positives": format_entity_set(
                    false_positives
                ),
                "False Negatives": format_entity_set(
                    false_negatives
                ),
                "TP Count": len(true_positives),
                "FP Count": len(false_positives),
                "FN Count": len(false_negatives),
                "Exact Match": sample_exact_match,
                "Processing Time (Seconds)": round(
                    sample_processing_time,
                    6
                )
            }
        )

        append_type_labels(
            expected_set=expected_set,
            predicted_set=predicted_set,
            expected_labels=expected_type_labels,
            predicted_labels=predicted_type_labels
        )

    entity_metrics = calculate_entity_metrics(
        true_positive_count=total_true_positives,
        false_positive_count=total_false_positives,
        false_negative_count=total_false_negatives
    )

    sample_accuracy = accuracy_score(
        [1] * len(exact_match_results),
        exact_match_results
    )

    summary = {
        "Configuration": configuration_name,
        "Feature Engineering": apply_feature_engineering,
        "Confidence Threshold": confidence_threshold,
        "Samples": len(dataset),
        "True Positives": total_true_positives,
        "False Positives": total_false_positives,
        "False Negatives": total_false_negatives,
        "Entity Accuracy": round(
            entity_metrics["Entity Accuracy"],
            4
        ),
        "Precision": round(
            entity_metrics["Precision"],
            4
        ),
        "Recall": round(
            entity_metrics["Recall"],
            4
        ),
        "F1 Score": round(
            entity_metrics["F1 Score"],
            4
        ),
        "Sample Exact-Match Accuracy": round(
            sample_accuracy,
            4
        ),
        "Average Processing Time (Seconds)": round(
            total_processing_time / len(dataset),
            6
        ) if dataset else 0.0,
        "Total Processing Time (Seconds)": round(
            total_processing_time,
            6
        )
    }

    return (
        summary,
        detail_rows,
        expected_type_labels,
        predicted_type_labels
    )


# ============================================================
# Classification-Report Helpers
# ============================================================

def append_type_labels(
    expected_set: Set[Tuple[str, str]],
    predicted_set: Set[Tuple[str, str]],
    expected_labels: List[str],
    predicted_labels: List[str]
) -> None:
    """
    Create aligned labels for an entity-type classification report.

    Exact entity matches receive their actual entity types.

    Missed expected entities receive the predicted label "MISSED".

    Unexpected predictions receive the expected label "NONE".
    """

    true_positives = expected_set.intersection(
        predicted_set
    )

    false_negatives = expected_set.difference(
        predicted_set
    )

    false_positives = predicted_set.difference(
        expected_set
    )

    for _, entity_type in sorted(true_positives):
        expected_labels.append(entity_type)
        predicted_labels.append(entity_type)

    for _, entity_type in sorted(false_negatives):
        expected_labels.append(entity_type)
        predicted_labels.append("MISSED")

    for _, entity_type in sorted(false_positives):
        expected_labels.append("NONE")
        predicted_labels.append(entity_type)


def format_entity_set(
    entities: Set[Tuple[str, str]]
) -> str:
    """
    Convert an entity set into readable text for a CSV report.
    """

    if not entities:
        return ""

    formatted_entities = [
        f"{entity_value} [{entity_type}]"
        for entity_value, entity_type in sorted(entities)
    ]

    return " | ".join(formatted_entities)


# ============================================================
# Load Labeled Dataset
# ============================================================

def load_labeled_dataset(
    dataset_file: str = "test_dataset.json"
) -> List[Dict]:
    """
    Load the external labeled JSON dataset and normalize it to the
    tuple-based structure expected by the evaluation helpers.
    """

    try:
        with open(
            dataset_file,
            mode="r",
            encoding="utf-8"
        ) as file:
            raw_dataset = json.load(file)
    except FileNotFoundError as error:
        raise FileNotFoundError(
            f"Dataset file was not found: {dataset_file}"
        ) from error
    except json.JSONDecodeError as error:
        raise ValueError(
            f"Invalid JSON dataset format in {dataset_file}"
        ) from error

    normalized_dataset = []

    for sample in raw_dataset:
        normalized_dataset.append(
            {
                "id": sample.get("id", len(normalized_dataset) + 1),
                "text": sample.get("text", ""),
                "expected_entities": [
                    (
                        str(entity_dict.get("entity", "")).strip(),
                        normalize_label(entity_dict.get("type", ""))
                    )
                    for entity_dict in sample.get(
                        "expected_entities",
                        []
                    )
                ],
                "test_category": sample.get("test_category", "unknown")
            }
        )

    logger.info(
        "Loaded %d labeled samples from %s.",
        len(normalized_dataset),
        dataset_file
    )

    return normalized_dataset


# ============================================================
# Run All Experiments
# ============================================================

def run_evaluation_experiments() -> Tuple[
    pd.DataFrame,
    pd.DataFrame,
    Dict
]:
    """
    Run baseline and improved-model experiments.

    Experiment 1:
        Baseline input without feature engineering.

    Experiments 2-6:
        Feature-engineered input with confidence thresholds
        from 0.50 through 0.95.
    """

    summaries = []
    all_detail_rows = []
    reports_by_configuration = {}

    baseline_summary, baseline_details, y_true, y_pred = (
        evaluate_configuration(
            dataset=EVALUATION_DATASET,
            configuration_name=(
                "Baseline - No Feature Engineering"
            ),
            confidence_threshold=0.00,
            apply_feature_engineering=False
        )
    )

    summaries.append(baseline_summary)
    all_detail_rows.extend(baseline_details)

    reports_by_configuration[
        baseline_summary["Configuration"]
    ] = create_classification_report(
        y_true,
        y_pred
    )

    for threshold in THRESHOLDS:
        configuration_name = (
            f"Improved - Feature Engineering - "
            f"Threshold {threshold:.2f}"
        )

        summary, details, y_true, y_pred = (
            evaluate_configuration(
                dataset=EVALUATION_DATASET,
                configuration_name=configuration_name,
                confidence_threshold=threshold,
                apply_feature_engineering=True
            )
        )

        summaries.append(summary)
        all_detail_rows.extend(details)

        reports_by_configuration[
            configuration_name
        ] = create_classification_report(
            y_true,
            y_pred
        )

    summary_dataframe = pd.DataFrame(summaries)
    detail_dataframe = pd.DataFrame(all_detail_rows)

    return (
        summary_dataframe,
        detail_dataframe,
        reports_by_configuration
    )


def run_ab_test(
    confidence_threshold: float = 0.90,
    dataset_file: str = "test_dataset.json"
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
    """
    Compare the control path (no feature engineering) with the variant path
    (feature engineering enabled) on the same confidence threshold.
    """

    dataset = load_labeled_dataset(dataset_file)

    control_summary, control_details, control_true, control_pred = (
        evaluate_configuration(
            dataset=dataset,
            configuration_name="A/B Control - No Feature Engineering",
            confidence_threshold=confidence_threshold,
            apply_feature_engineering=False
        )
    )

    variant_summary, variant_details, variant_true, variant_pred = (
        evaluate_configuration(
            dataset=dataset,
            configuration_name="A/B Variant - Feature Engineering",
            confidence_threshold=confidence_threshold,
            apply_feature_engineering=True
        )
    )

    summary_dataframe = pd.DataFrame(
        [control_summary, variant_summary]
    )
    detail_dataframe = pd.DataFrame(
        control_details + variant_details
    )

    reports_by_configuration = {
        control_summary["Configuration"]: create_classification_report(
            control_true,
            control_pred
        ),
        variant_summary["Configuration"]: create_classification_report(
            variant_true,
            variant_pred
        )
    }

    logger.info(
        "A/B comparison completed for threshold %.2f.",
        confidence_threshold
    )

    return (
        summary_dataframe,
        detail_dataframe,
        reports_by_configuration
    )


def create_classification_report(
    expected_labels: List[str],
    predicted_labels: List[str]
) -> str:
    """
    Generate a scikit-learn classification report.

    zero_division=0 prevents undefined-metric warnings when a
    particular class has no predicted samples.
    """

    if not expected_labels or not predicted_labels:
        return "No classification labels were generated."

    return classification_report(
        expected_labels,
        predicted_labels,
        digits=4,
        zero_division=0
    )


# ============================================================
# Select Best Model
# ============================================================

def select_best_configuration(
    summary_dataframe: pd.DataFrame
) -> pd.Series:
    """
    Select the best configuration.

    Selection order:

    1. Highest F1-score
    2. Highest recall
    3. Highest precision
    4. Highest sample exact-match accuracy
    """

    sorted_results = summary_dataframe.sort_values(
        by=[
            "F1 Score",
            "Recall",
            "Precision",
            "Sample Exact-Match Accuracy"
        ],
        ascending=[
            False,
            False,
            False,
            False
        ]
    )

    return sorted_results.iloc[0]


# ============================================================
# Save A/B Reports
# ============================================================

def save_ab_test_reports(
    summary_dataframe: pd.DataFrame,
    detail_dataframe: pd.DataFrame,
    reports_by_configuration: Dict
) -> pd.Series:
    """
    Save the evaluation artifacts for the A/B comparison.
    """

    summary_dataframe.to_csv(
        AB_TEST_SUMMARY_FILE,
        index=False
    )

    detail_dataframe.to_csv(
        AB_TEST_DETAILS_FILE,
        index=False
    )

    best_configuration = select_best_configuration(
        summary_dataframe
    )

    with open(
        AB_TEST_REPORT_FILE,
        mode="w",
        encoding="utf-8"
    ) as report_file:

        for configuration_name, report in (
            reports_by_configuration.items()
        ):
            report_file.write("=" * 80)
            report_file.write("\n")
            report_file.write(configuration_name)
            report_file.write("\n")
            report_file.write("=" * 80)
            report_file.write("\n")
            report_file.write(report)
            report_file.write("\n\n")

    logger.info(
        "A/B test reports saved successfully."
    )

    return best_configuration


# ============================================================
# Save Reports
# ============================================================

def save_evaluation_reports(
    summary_dataframe: pd.DataFrame,
    detail_dataframe: pd.DataFrame,
    reports_by_configuration: Dict
) -> pd.Series:
    """
    Save evaluation output files.
    """

    summary_dataframe.to_csv(
        EVALUATION_SUMMARY_FILE,
        index=False
    )

    detail_dataframe.to_csv(
        EVALUATION_DETAILS_FILE,
        index=False
    )

    best_configuration = select_best_configuration(
        summary_dataframe
    )

    best_configuration_name = best_configuration[
        "Configuration"
    ]

    best_predictions = detail_dataframe[
        detail_dataframe["Configuration"]
        == best_configuration_name
    ]

    best_predictions.to_csv(
        BEST_PREDICTIONS_FILE,
        index=False
    )

    with open(
        CLASSIFICATION_REPORT_FILE,
        mode="w",
        encoding="utf-8"
    ) as report_file:

        for configuration_name, report in (
            reports_by_configuration.items()
        ):
            report_file.write("=" * 80)
            report_file.write("\n")
            report_file.write(configuration_name)
            report_file.write("\n")
            report_file.write("=" * 80)
            report_file.write("\n")
            report_file.write(report)
            report_file.write("\n\n")

    logger.info(
        "Evaluation reports saved successfully."
    )

    return best_configuration


# ============================================================
# Display A/B Results
# ============================================================

def display_ab_test_results(
    summary_dataframe: pd.DataFrame,
    best_configuration: pd.Series
) -> None:
    """
    Display the A/B experiment outcome and highlight the stronger option.
    """

    display_columns = [
        "Configuration",
        "True Positives",
        "False Positives",
        "False Negatives",
        "Entity Accuracy",
        "Precision",
        "Recall",
        "F1 Score",
        "Sample Exact-Match Accuracy"
    ]

    print("\n" + "=" * 100)
    print("A/B TEST RESULTS")
    print("=" * 100)

    print(
        summary_dataframe[
            display_columns
        ].to_string(
            index=False
        )
    )

    print("\n" + "=" * 100)
    print("WINNING A/B CONFIGURATION")
    print("=" * 100)

    print(
        f"Configuration: {best_configuration['Configuration']}"
    )
    print(
        f"F1 Score: {best_configuration['F1 Score']:.4f}"
    )
    print(
        f"Recall: {best_configuration['Recall']:.4f}"
    )
    print(
        f"Precision: {best_configuration['Precision']:.4f}"
    )


# ============================================================
# Display Results
# ============================================================

def display_evaluation_results(
    summary_dataframe: pd.DataFrame,
    best_configuration: pd.Series
) -> None:
    """
    Display all evaluation metrics and the selected best model.
    """

    display_columns = [
        "Configuration",
        "True Positives",
        "False Positives",
        "False Negatives",
        "Entity Accuracy",
        "Precision",
        "Recall",
        "F1 Score",
        "Sample Exact-Match Accuracy"
    ]

    print("\n" + "=" * 100)
    print("MODEL EVALUATION RESULTS")
    print("=" * 100)

    print(
        summary_dataframe[
            display_columns
        ].to_string(
            index=False
        )
    )

    print("\n" + "=" * 100)
    print("BEST MODEL CONFIGURATION")
    print("=" * 100)

    print(
        f"Configuration: "
        f"{best_configuration['Configuration']}"
    )

    print(
        f"Entity Accuracy: "
        f"{best_configuration['Entity Accuracy']:.4f}"
    )

    print(
        f"Precision: "
        f"{best_configuration['Precision']:.4f}"
    )

    print(
        f"Recall: "
        f"{best_configuration['Recall']:.4f}"
    )

    print(
        f"F1 Score: "
        f"{best_configuration['F1 Score']:.4f}"
    )

    print(
        f"Sample Exact-Match Accuracy: "
        f"{best_configuration['Sample Exact-Match Accuracy']:.4f}"
    )


# ============================================================
# Main Program
# ============================================================

def main() -> None:
    """
    Execute the complete Week 4 evaluation and A/B comparison.
    """

    print("\nStarting model evaluation...")

    (
        summary_dataframe,
        detail_dataframe,
        reports_by_configuration
    ) = run_evaluation_experiments()

    best_configuration = save_evaluation_reports(
        summary_dataframe=summary_dataframe,
        detail_dataframe=detail_dataframe,
        reports_by_configuration=reports_by_configuration
    )

    display_evaluation_results(
        summary_dataframe=summary_dataframe,
        best_configuration=best_configuration
    )

    print("\nStarting A/B comparison...")

    (
        ab_summary_dataframe,
        ab_detail_dataframe,
        ab_reports_by_configuration
    ) = run_ab_test()

    ab_best_configuration = save_ab_test_reports(
        summary_dataframe=ab_summary_dataframe,
        detail_dataframe=ab_detail_dataframe,
        reports_by_configuration=ab_reports_by_configuration
    )

    display_ab_test_results(
        summary_dataframe=ab_summary_dataframe,
        best_configuration=ab_best_configuration
    )

    print("\n" + "=" * 100)
    print("FILES GENERATED")
    print("=" * 100)

    print(f"1. {EVALUATION_SUMMARY_FILE}")
    print(f"2. {EVALUATION_DETAILS_FILE}")
    print(f"3. {BEST_PREDICTIONS_FILE}")
    print(f"4. {CLASSIFICATION_REPORT_FILE}")
    print(f"5. {AB_TEST_SUMMARY_FILE}")
    print(f"6. {AB_TEST_DETAILS_FILE}")
    print(f"7. {AB_TEST_REPORT_FILE}")

    print("\nModel evaluation and A/B comparison completed successfully.")


# ============================================================
# Program Entry Point
# ============================================================
print("evaluation.py started")
if __name__ == "__main__":
    try:
        main()

    except KeyboardInterrupt:
        logger.warning(
            "Evaluation was interrupted by the user."
        )

    except Exception as error:
        logger.exception(
            "Model evaluation failed: %s",
            error
        )
        raise