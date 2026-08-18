import pytest
from fastapi.testclient import TestClient

from api import app


client = TestClient(app)


def test_health_endpoint() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_valid_pii_request() -> None:
    response = client.post(
        "/pii/mask",
        json={
            "text": "John Smith lives at 123 Main Street. His email is john.smith@gmail.com.",
            "confidence_threshold": 0.90,
            "apply_feature_engineering": True,
        },
    )
    assert response.status_code == 200
    payload = response.json()
    assert "masked_text" in payload
    assert "combined_results" in payload
    assert "audit_report" in payload


def test_empty_text_rejected() -> None:
    response = client.post(
        "/pii/mask",
        json={
            "text": "",
            "confidence_threshold": 0.90,
        },
    )
    assert response.status_code == 422


def test_missing_text_rejected() -> None:
    response = client.post(
        "/pii/mask",
        json={
            "confidence_threshold": 0.90,
        },
    )
    assert response.status_code == 422


def test_threshold_below_zero_rejected() -> None:
    response = client.post(
        "/pii/mask",
        json={
            "text": "John Smith",
            "confidence_threshold": -0.10,
        },
    )
    assert response.status_code == 422


def test_threshold_above_one_rejected() -> None:
    response = client.post(
        "/pii/mask",
        json={
            "text": "John Smith",
            "confidence_threshold": 1.10,
        },
    )
    assert response.status_code == 422


def test_no_pii_text() -> None:
    response = client.post(
        "/pii/mask",
        json={
            "text": "The KYC review was completed successfully.",
            "confidence_threshold": 0.90,
        },
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["combined_results"] == []


def test_masked_response_contains_expected_fields() -> None:
    response = client.post(
        "/pii/mask",
        json={
            "text": "John Smith email is john.smith@gmail.com.",
            "confidence_threshold": 0.90,
        },
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["original_text"]
    assert payload["cleaned_text"]
    assert payload["masked_text"]
    assert payload["confidence_threshold"] == 0.90
