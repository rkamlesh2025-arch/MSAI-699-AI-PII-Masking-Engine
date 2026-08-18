# Assignment: Model Testing & Debugging Report

## 1. Objective

This report documents the model-testing and debugging work completed for the PII detection pipeline. The assignment requirement was to verify the model through structured testing, identify and classify recurring failure patterns, improve reliability, and document the practical lessons learned.

## 2. Testing and Evaluation Strategy

The project used a labeled evaluation dataset with 70 samples to compare two configurations:

- Control configuration: no feature engineering
- Variant configuration: feature engineering enabled

Both configurations were evaluated under the same confidence threshold of 0.90.

The A/B evaluation workflow is implemented in [evaluation.py](evaluation.py) and executed through [ab_testing.py](ab_testing.py). The output artifacts include [ab_test_summary.csv](ab_test_summary.csv), [ab_test_details.csv](ab_test_details.csv), and [ab_test_classification_report.txt](ab_test_classification_report.txt).

## 3. A/B Test Results

The verified A/B run produced the following evidence from the saved summary file:

- Control configuration: F1 score 0.7407, precision 0.7609, recall 0.7216, exact match accuracy 0.5000
- Variant configuration: F1 score 0.7427, precision 0.7650, recall 0.7216, exact match accuracy 0.5000

The variant with feature engineering slightly improved the overall F1 score and precision while keeping recall stable. This indicates that the feature-engineering branch is not only operationally valid, but also marginally stronger on the test corpus.

The A/B summary file also records total and average processing time, which enables a practical discussion of runtime tradeoffs in addition to accuracy.

## 4. Debugging and Error Analysis

To understand where the model failed, the project includes an error-analysis workflow in [error_analysis.py](error_analysis.py). The generated reports in [output/error_analysis.csv](output/error_analysis.csv) and [output/error_category_summary.csv](output/error_category_summary.csv) classify the common error patterns.

The dominant categories observed were:

- PERSON: 45 cases
- LOCATION: 28 cases
- PHONE: 6 cases
- ORGANIZATION: 2 cases

The detailed file shows that the most frequent problems were:

1. False positives on non-PII text or context-only references.
2. Incorrect entity-type assignment, particularly when a person-like string was coerced into the wrong label.
3. Threshold rejection of clearly valid entities when the model confidence dropped below the selected cutoff.
4. Boundary and formatting sensitivity on address-like or punctuation-heavy strings.

The debugging work also led to a targeted model hardening change: a short-acronym false-positive filter was added in [improved_model.py](improved_model.py) to suppress harmless organization-like acronym predictions such as `KYC`. This makes the model more stable on benign inputs and reduces noise in production behavior.

## 5. Reliability Improvements

To improve reliability, the project added a reproducibility and robustness harness in [reliability_tests.py](reliability_tests.py). Reliability checks were executed against the same seeded environment and produced [output/reliability_test_results.csv](output/reliability_test_results.csv).

The reliability report confirms that the model remained stable for:

- repeated-input consistency
- formatting normalization
- case-insensitive email handling
- no-PII control text
- longer multi-sentence inputs
- punctuation-heavy and accented names

The environment snapshot in [output/environment_info.txt](output/environment_info.txt) confirms the reproducible execution context, including:

- Python 3.8.2
- deterministic random seed 42
- dataset size of 70 labeled records
- configured confidence threshold of 0.90

These controls are important because deterministic inference and repeatable evaluation reduce hidden variance in model testing and make any observed performance difference attributable to model logic rather than environment drift.

## 6. Best Practices Documented

The following best practices emerged from the debugging and reliability work:

1. Always evaluate with a fixed seed and a stable environment.
2. Use labeled validation datasets rather than ad hoc examples alone.
3. Separate model accuracy evaluation from runtime auditing and error analysis.
4. Record per-run and per-sample timing so performance can be assessed alongside quality.
5. Keep risk controls for false positives, especially on clean non-PII text.
6. Version the test dataset and preserve the run artifacts for traceability.

## 7. Verification Summary

Fresh verification evidence confirms the major deliverables are in place:

- A/B testing runs successfully and produces comparative metrics.
- Error analysis outputs exist and document failure categories.
- Reliability tests are generated and pass on the seeded environment.
- API-level checks also remain green in the project’s Python environment.

## 8. Conclusion

The model-testing and debugging assignment is addressed through a complete evaluation loop: A/B comparison, error classification, and reliability validation. The implementation is not only functional but also traceable, reproducible, and easier to debug. The combination of structured metrics, failure documentation, and stability checks demonstrates both technical quality and a practical debugging process.
