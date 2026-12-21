"""Request and response models."""
from pydantic import BaseModel, ConfigDict, Field

from app.config import EMOTION_LABELS, MAX_TEXT_LENGTH


class PredictionRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    input_text: str = Field(min_length=1, max_length=MAX_TEXT_LENGTH, examples=["I am feeling very happy today"])
    top_k: int = Field(default=len(EMOTION_LABELS), ge=1, le=len(EMOTION_LABELS))


class EmotionScore(BaseModel):
    emotion: str
    probability: float = Field(description="Percentage, 0 to 100")


class PredictionResponse(BaseModel):
    input_text: str
    predicted_emotion: str
    confidence: float = Field(description="Percentage, 0 to 100")
    probabilities: list[EmotionScore] = Field(description="All classes, in model order")
    top_predictions: list[EmotionScore]
    truncated: bool = Field(description="True if words beyond the model limit were ignored")
    all_words_unknown: bool = Field(description="True if no word is in the vocabulary")


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    tokenizer_loaded: bool
