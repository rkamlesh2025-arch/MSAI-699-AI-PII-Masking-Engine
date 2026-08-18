import unittest

from fastapi.testclient import TestClient

from api import app


class ApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(app)

    def test_health_endpoint(self) -> None:
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok"})

    def test_mask_endpoint(self) -> None:
        response = self.client.post(
            "/pii/mask",
            json={
                "text": "John Smith lives at 123 Main Street. His email is john.smith@gmail.com.",
                "confidence_threshold": 0.90,
            },
        )
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertIn("masked_text", payload)
        self.assertIn("combined_results", payload)
        self.assertGreaterEqual(len(payload["combined_results"]), 1)


if __name__ == "__main__":
    unittest.main()
