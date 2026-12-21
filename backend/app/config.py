"""Settings. Model constants must match training."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = Path(os.getenv("MODEL_PATH", BASE_DIR / "artifacts" / "BIGRU_Model.keras"))
TOKENIZER_PATH = Path(os.getenv("TOKENIZER_PATH", BASE_DIR / "artifacts" / "tokenizer.pkl"))
CORS_ORIGINS = [o.strip().rstrip("/") for o in os.getenv("CORS_ORIGINS", "http://localhost:5173").split(",") if o.strip()]

MAX_SEQUENCE_LENGTH = 50
PADDING = "post"
TRUNCATING = "post"
EMOTION_LABELS = ("sadness", "joy", "love", "anger", "fear", "surprise")
MAX_TEXT_LENGTH = 1000
