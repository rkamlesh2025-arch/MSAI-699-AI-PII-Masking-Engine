import argparse

from feature_engineering import clean_text
from improved_model import SAMPLE_TEXT, detect_using_bert, detect_using_regex


def run_demo(sample_text: str) -> None:
    """Run the improved PII detection pipeline on a sample string."""
    cleaned_text = clean_text(sample_text)

    print("=" * 60)
    print("Original text:")
    print(sample_text)
    print("\n" + "=" * 60)
    print("Cleaned text:")
    print(cleaned_text)
    print("\n" + "=" * 60)

    print("BERT detection results:")
    bert_results = detect_using_bert(cleaned_text)
    if bert_results:
        for result in bert_results:
            print(result)
    else:
        print("No entities detected by BERT.")

    print("\n" + "=" * 60)
    print("Regex detection results:")
    regex_results = detect_using_regex(cleaned_text)
    if regex_results:
        for result in regex_results:
            print(result)
    else:
        print("No entities detected by regex.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run the improved PII detection model on a sample string."
    )
    parser.add_argument(
        "sample",
        nargs="?",
        default=SAMPLE_TEXT,
        help="Text to analyze. Defaults to the built-in sample text.",
    )
    args = parser.parse_args()
    run_demo(args.sample)
