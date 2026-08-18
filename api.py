import logging
from typing import Any, Dict, List
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from improved_model import process_text


logger = logging.getLogger(__name__)

app = FastAPI(
    title="PII Masking API",
    version="1.0.0",
    description="Expose the improved PII detection model as a REST API.",
)


class PiiRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Input text to analyze")
    confidence_threshold: float = Field(
        default=0.90,
        ge=0.0,
        le=1.0,
        description="Minimum confidence for BERT entities",
    )
    apply_feature_engineering: bool = Field(
        default=True,
        description="Whether to clean the input text before NER and regex detection",
    )


class PiiResponse(BaseModel):
    original_text: str
    cleaned_text: str
    masked_text: str
    combined_results: List[Dict[str, Any]]
    confidence_threshold: float
    processing_time: float
    audit_report: str


@app.get("/health")
def health() -> Dict[str, str]:
    """Simple health check endpoint."""
    return {"status": "ok"}


@app.post("/pii/mask", response_model=PiiResponse)
def mask_pii(request: PiiRequest) -> Dict[str, Any]:
    """Run the improved PII detection pipeline on submitted text."""
    request_id = str(uuid4())
    audit_report_file = f"output/audit_{request_id}.csv"

    try:
        processing_result = process_text(
            raw_text=request.text,
            confidence_threshold=request.confidence_threshold,
            audit_report_file=audit_report_file,
            apply_feature_engineering=request.apply_feature_engineering,
        )
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except TypeError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except Exception as error:
        logger.exception("PII processing failed")
        raise HTTPException(
            status_code=500,
            detail="PII processing failed.",
        ) from error

    return {
        "original_text": processing_result["original_text"],
        "cleaned_text": processing_result["cleaned_text"],
        "masked_text": processing_result["masked_text"],
        "combined_results": processing_result["combined_results"],
        "confidence_threshold": processing_result["confidence_threshold"],
        "processing_time": processing_result["processing_time"],
        "audit_report": audit_report_file,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=False)
