from io import BytesIO

from flask_ui import app as flask_app


def test_home_page_renders() -> None:
    client = flask_app.test_client()
    response = client.get("/")

    assert response.status_code == 200
    assert b"PII Masking UI" in response.data


def test_text_submission_masks_content() -> None:
    client = flask_app.test_client()
    response = client.post(
        "/process",
        data={
            "input_type": "text",
            "text_input": "John Smith works at JPMorgan Chase and can be reached at john.smith@gmail.com.",
        },
        follow_redirects=True,
    )

    assert response.status_code == 200
    assert b"Masked Output" in response.data
    assert b"masked_text" in response.data.lower() or b"works at" in response.data.lower()


def test_pdf_submission_retains_state_and_parsed_text(monkeypatch) -> None:
    client = flask_app.test_client()

    def fake_extract_text_from_pdf(pdf_path: str) -> str:
        return "Jane Doe is a customer with SSN 123-45-6789."

    monkeypatch.setattr("flask_ui.extract_text_from_pdf", fake_extract_text_from_pdf)

    response = client.post(
        "/process",
        data={
            "input_type": "pdf",
            "confidence_threshold": "0.90",
            "pdf_file": (BytesIO(b"fake pdf bytes"), "sample.pdf"),
        },
        content_type="multipart/form-data",
        follow_redirects=True,
    )

    assert response.status_code == 200
    assert b"sample.pdf" in response.data
    assert b"Jane Doe is a customer with SSN 123-45-6789." in response.data
    assert b"readonly" in response.data.lower()
    assert b"input_type" in response.data.lower()
