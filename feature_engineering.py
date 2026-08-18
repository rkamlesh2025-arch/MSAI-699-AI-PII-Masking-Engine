"""
feature_engineering.py

MSAI 699 - Capstone Project
AI-Powered PII Detection and Masking Engine

Week 4:
Feature Engineering and Text Preprocessing

Author:
Raghvendra Kamlesh

Python Version:
3.8

Description
-----------
This module cleans and normalizes text before it is passed to the
PII detection model.

The purpose of feature engineering is to reduce formatting variation
and provide more consistent input to the BERT Named Entity Recognition
model and regex-based PII detectors.

Main Features
-------------
1. Normalize whitespace
2. Preserve sentence boundaries
3. Remove repeated punctuation
4. Normalize email addresses
5. Normalize United States phone numbers
6. Normalize Social Security Numbers
7. Clean spacing around punctuation
8. Produce a consistent final text representation
"""

import logging
import re
from typing import Callable, Match


# ============================================================
# Logger Configuration
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)


# ============================================================
# Regular Expression Patterns
# ============================================================

EMAIL_REGEX = (
    r"\b[A-Za-z0-9._%+-]+"
    r"@[A-Za-z0-9.-]+"
    r"\.[A-Za-z]{2,}\b"
)

PHONE_REGEX = (
    r"(?<!\d)"
    r"(?:\+?1[-.\s]?)?"
    r"\(?(\d{3})\)?"
    r"[-.\s]?"
    r"(\d{3})"
    r"[-.\s]?"
    r"(\d{4})"
    r"(?!\d)"
)

SSN_REGEX = (
    r"(?<!\d)"
    r"(\d{3})"
    r"[-.\s]?"
    r"(\d{2})"
    r"[-.\s]?"
    r"(\d{4})"
    r"(?!\d)"
)


# ============================================================
# Input Validation
# ============================================================

def validate_text(text: str) -> str:
    """
    Validate that the input is a string.

    Parameters
    ----------
    text:
        Input text to validate.

    Returns
    -------
    str
        The original text.

    Raises
    ------
    TypeError
        If the supplied value is not a string.
    """

    if not isinstance(text, str):
        raise TypeError(
            "The input text must be provided as a string."
        )

    return text


# ============================================================
# Line-Break Normalization
# ============================================================

def normalize_line_breaks(text: str) -> str:
    """
    Normalize Windows and older Mac line endings.

    The function converts:

    - Windows CRLF into LF
    - Older Mac CR into LF

    This keeps text behavior consistent across operating systems.
    """

    validate_text(text)

    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    return text


# ============================================================
# Email Normalization
# ============================================================

def normalize_email(text: str) -> str:
    """
    Convert detected email addresses to lowercase.

    Example
    -------
    JOHN.SMITH@GMAIL.COM

    becomes

    john.smith@gmail.com
    """

    validate_text(text)

    def lowercase_email(match: Match[str]) -> str:
        return match.group(0).lower()

    return re.sub(
        EMAIL_REGEX,
        lowercase_email,
        text
    )


# ============================================================
# Phone Number Normalization
# ============================================================

def normalize_phone(text: str) -> str:
    """
    Normalize common United States phone-number formats.

    Supported examples
    ------------------
    (212)5551234
    (212) 555-1234
    2125551234
    212 555 1234
    212.555.1234
    1-212-555-1234
    +1 212 555 1234

    Output
    ------
    212-555-1234
    """

    validate_text(text)

    def format_phone(match: Match[str]) -> str:
        area_code = match.group(1)
        exchange = match.group(2)
        subscriber = match.group(3)

        return (
            f"{area_code}-"
            f"{exchange}-"
            f"{subscriber}"
        )

    return re.sub(
        PHONE_REGEX,
        format_phone,
        text
    )


# ============================================================
# SSN Normalization
# ============================================================

def normalize_ssn(text: str) -> str:
    """
    Normalize common Social Security Number formats.

    Supported examples
    ------------------
    123-45-6789
    123 45 6789
    123.45.6789

    Output
    ------
    123-45-6789

    Note
    ----
    A continuous nine-digit value is not normalized here because
    it could represent another identifier, account number, or
    customer reference number.
    """

    validate_text(text)

    def format_ssn(match: Match[str]) -> str:
        return (
            f"{match.group(1)}-"
            f"{match.group(2)}-"
            f"{match.group(3)}"
        )

    return re.sub(
        SSN_REGEX,
        format_ssn,
        text
    )


# ============================================================
# Repeated Punctuation Cleanup
# ============================================================

def remove_repeated_punctuation(text: str) -> str:
    """
    Reduce unnecessary repeated punctuation.

    Examples
    --------
    John,,,,Smith
    becomes
    John Smith

    Hello......World
    becomes
    Hello. World

    Important!!!!
    becomes
    Important!

    Design Decision
    ---------------
    Repeated commas between words are converted to a space because
    this formatting commonly appears after poor document extraction.

    Repeated periods are reduced to one period.

    Repeated exclamation marks and question marks are reduced to one.
    """

    validate_text(text)

    # Convert repeated commas into a space.
    text = re.sub(
        r",{2,}",
        " ",
        text
    )

    # Reduce repeated periods.
    text = re.sub(
        r"\.{2,}",
        ". ",
        text
    )

    # Reduce repeated semicolons.
    text = re.sub(
        r";{2,}",
        "; ",
        text
    )

    # Reduce repeated colons.
    text = re.sub(
        r":{2,}",
        ": ",
        text
    )

    # Reduce repeated question marks.
    text = re.sub(
        r"\?{2,}",
        "? ",
        text
    )

    # Reduce repeated exclamation marks.
    text = re.sub(
        r"!{2,}",
        "! ",
        text
    )

    return text


# ============================================================
# Punctuation Spacing
# ============================================================

def normalize_punctuation_spacing(text: str) -> str:
    """
    Normalize spaces around punctuation without removing punctuation.

    Examples
    --------
    Email : john@example.com
    becomes
    Email: john@example.com

    John Smith , New York
    becomes
    John Smith, New York
    """

    validate_text(text)

    # Remove whitespace before sentence punctuation.
    text = re.sub(
        r"\s+([,.;:!?])",
        r"\1",
        text
    )

    # Add a space after punctuation when the next character
    # is a letter or digit and there is no existing space.
    text = re.sub(
        r"([,;:!?])(?=[A-Za-z0-9])",
        r"\1 ",
        text
    )

    # Add a space after sentence-ending periods, but avoid
    # altering periods inside email addresses or decimal numbers.
    text = re.sub(
        r"(?<=[A-Za-z0-9])\.(?=[A-Z])",
        ". ",
        text
    )

    return text


# ============================================================
# Whitespace Normalization
# ============================================================

def normalize_whitespace(
    text: str,
    preserve_line_breaks: bool = False
) -> str:
    """
    Normalize unnecessary whitespace.

    Parameters
    ----------
    text:
        Input text.

    preserve_line_breaks:
        If True, line breaks are preserved while repeated spaces
        and tabs are reduced.

        If False, all whitespace is converted to a single space.

    Returns
    -------
    str
        Whitespace-normalized text.
    """

    validate_text(text)

    if preserve_line_breaks:
        cleaned_lines = []

        for line in text.split("\n"):
            cleaned_line = re.sub(
                r"[ \t]+",
                " ",
                line
            ).strip()

            if cleaned_line:
                cleaned_lines.append(cleaned_line)

        return "\n".join(cleaned_lines).strip()

    return re.sub(
        r"\s+",
        " ",
        text
    ).strip()


# ============================================================
# Remove Control Characters
# ============================================================

def remove_control_characters(text: str) -> str:
    """
    Remove non-printing control characters.

    Tabs, carriage returns, and line feeds are handled by the
    whitespace and line-break normalization functions.

    This function is useful when text is extracted from PDFs,
    Word documents, or copied from external systems.
    """

    validate_text(text)

    return re.sub(
        r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]",
        "",
        text
    )


# ============================================================
# General Transformation Helper
# ============================================================

def apply_transformation(
    text: str,
    transformation: Callable[[str], str],
    transformation_name: str
) -> str:
    """
    Apply one feature-engineering transformation with error handling.

    Parameters
    ----------
    text:
        Input text.

    transformation:
        Function that receives and returns a string.

    transformation_name:
        Human-readable transformation name for logging.

    Returns
    -------
    str
        Transformed text.
    """

    try:
        logger.debug(
            "Applying transformation: %s",
            transformation_name
        )

        return transformation(text)

    except Exception as error:
        logger.exception(
            "Feature engineering step failed: %s",
            transformation_name
        )

        raise RuntimeError(
            f"Feature engineering step failed: "
            f"{transformation_name}"
        ) from error


# ============================================================
# Main Feature Engineering Function
# ============================================================

def clean_text(
    text: str,
    preserve_line_breaks: bool = False
) -> str:
    """
    Execute the complete feature-engineering pipeline.

    Processing Order
    ----------------
    1. Validate input
    2. Normalize line breaks
    3. Remove control characters
    4. Normalize email addresses
    5. Normalize phone numbers
    6. Normalize SSNs
    7. Remove repeated punctuation
    8. Normalize punctuation spacing
    9. Normalize whitespace

    Parameters
    ----------
    text:
        Raw input text.

    preserve_line_breaks:
        Whether meaningful line breaks should remain in the output.

    Returns
    -------
    str
        Cleaned and normalized text.
    """

    validate_text(text)

    logger.debug(
        "Starting feature engineering."
    )

    cleaned_text = text

    cleaned_text = apply_transformation(
        cleaned_text,
        normalize_line_breaks,
        "normalize line breaks"
    )

    cleaned_text = apply_transformation(
        cleaned_text,
        remove_control_characters,
        "remove control characters"
    )

    cleaned_text = apply_transformation(
        cleaned_text,
        normalize_email,
        "normalize email addresses"
    )

    cleaned_text = apply_transformation(
        cleaned_text,
        normalize_phone,
        "normalize phone numbers"
    )

    cleaned_text = apply_transformation(
        cleaned_text,
        normalize_ssn,
        "normalize Social Security Numbers"
    )

    cleaned_text = apply_transformation(
        cleaned_text,
        remove_repeated_punctuation,
        "remove repeated punctuation"
    )

    cleaned_text = apply_transformation(
        cleaned_text,
        normalize_punctuation_spacing,
        "normalize punctuation spacing"
    )

    cleaned_text = normalize_whitespace(
        cleaned_text,
        preserve_line_breaks=preserve_line_breaks
    )

    logger.debug(
        "Feature engineering completed."
    )

    return cleaned_text


# ============================================================
# Feature Comparison Helper
# ============================================================

def compare_text_features(
    original_text: str,
    preserve_line_breaks: bool = False
) -> dict:
    """
    Compare simple text statistics before and after preprocessing.

    This information may be useful in the Week 4 report to show
    the impact of feature engineering.

    Returns
    -------
    dict
        Original and cleaned text statistics.
    """

    cleaned_text = clean_text(
        original_text,
        preserve_line_breaks=preserve_line_breaks
    )

    return {
        "Original Character Count": len(original_text),
        "Cleaned Character Count": len(cleaned_text),
        "Original Word Count": len(original_text.split()),
        "Cleaned Word Count": len(cleaned_text.split()),
        "Original Line Count": len(original_text.splitlines()),
        "Cleaned Line Count": len(cleaned_text.splitlines()),
        "Cleaned Text": cleaned_text
    }


# ============================================================
# Local Test Program
# ============================================================

def main() -> None:
    """
    Test the feature-engineering pipeline independently.
    """

    sample_text = """
        Maria Garcia,,,, lives in Miami.

        Email : MARIA.GARCIA@EXAMPLE.COM

        Phone : (212)5551234

        Alternate Phone: 646.555.9090

        SSN: 123 45 6789

        She works for Citibank!!!!
    """

    print("\n" + "=" * 70)
    print("ORIGINAL TEXT")
    print("=" * 70)
    print(sample_text)

    cleaned_text = clean_text(
        sample_text,
        preserve_line_breaks=True
    )

    print("\n" + "=" * 70)
    print("CLEANED TEXT")
    print("=" * 70)
    print(cleaned_text)

    feature_comparison = compare_text_features(
        sample_text,
        preserve_line_breaks=True
    )

    print("\n" + "=" * 70)
    print("FEATURE ENGINEERING SUMMARY")
    print("=" * 70)

    for key, value in feature_comparison.items():
        if key != "Cleaned Text":
            print(f"{key}: {value}")


# ============================================================
# Program Entry Point
# ============================================================

if __name__ == "__main__":
    try:
        main()

    except KeyboardInterrupt:
        logger.warning(
            "Feature-engineering test was interrupted."
        )

    except Exception as error:
        logger.exception(
            "Feature-engineering test failed: %s",
            error
        )
        raise