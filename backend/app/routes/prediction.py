"""HTTP endpoints."""
import logging

from fastapi import APIRouter, HTTPException, Request, Response

from app.schemas import HealthResponse, PredictionRequest, PredictionResponse
from app.services import predictor

router = APIRouter()
logger = logging.getLogger(__name__)


@router.get("/")
def root() -> dict[str, str]:
    return {"message": "Welcome to the EmotionAI API", "docs": "/docs"}


@router.get("/health", response_model=HealthResponse)
def health(request: Request, response: Response) -> HealthResponse:
    loaded = request.app.state.artifacts is not None
    response.status_code = 200 if loaded else 503
    return HealthResponse(status="ok" if loaded else "unavailable", model_loaded=loaded, tokenizer_loaded=loaded)


@router.post("/predict", response_model=PredictionResponse)
def predict(payload: PredictionRequest, request: Request):
    artifacts = request.app.state.artifacts
    if artifacts is None:
        raise HTTPException(503, "Model is not available")
    try:
        return predictor.predict(artifacts, payload.input_text, payload.top_k)
    except predictor.UnprocessableTextError as error:
        raise HTTPException(422, str(error)) from error
    except Exception as error:
        logger.exception("Prediction failed")
        raise HTTPException(500, "Prediction failed") from error
