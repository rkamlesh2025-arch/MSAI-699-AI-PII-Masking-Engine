Week 4 template.
Implementations included as skeletons for:
- feature_engineering.py
- improved_model.py
- evaluation.py
- explainability.py
Fill or extend as needed.

API integration (Week 4 assignment)
----------------------------------
A FastAPI service has been added in api.py.

Run locally:
- python3 api.py
- or: uvicorn api:app --reload

Endpoints:
- GET /health
- POST /pii/mask

Example request body:
{
  "text": "John Smith lives at 123 Main Street. His email is john.smith@gmail.com.",
  "confidence_threshold": 0.90
}