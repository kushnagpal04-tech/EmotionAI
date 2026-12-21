"""
predictor.py
------------
Loads the saved model files and turns a sentence into a prediction.
No Streamlit code here, so it is easy to test on its own.

IMPORTANT: the vectorizer is only used with .transform() here - it is never
fitted again on user input.
"""
import json
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import sklearn
from sklearn.utils.validation import check_is_fitted

from preprocessing import clean_text

MAX_CHARS = 500
REQUIRED_FILES = ("emotion_model.pkl", "tfidf_vectorizer.pkl", "model_info.json")


@dataclass
class Result:
    status: str                      # ok | empty | too_long | no_letters | no_content | unknown_words
    message: str = ""
    text: str = ""
    cleaned: str = ""
    emotion: str = ""
    confidence: float = 0.0
    probabilities: dict = field(default_factory=dict)
    known_words: int = 0

    @property
    def ok(self):
        return self.status == "ok"


class EmotionPredictor:
    def __init__(self, model, vectorizer, info):
        check_is_fitted(vectorizer)          # must already be fitted
        check_is_fitted(model)
        self.model = model
        self.vectorizer = vectorizer
        self.info = info
        self.stop_words = set(info["stop_words"])
        self.labels = {int(k): v for k, v in info["labels"].items()}
        unknown = set(int(c) for c in model.classes_) - set(self.labels)
        if unknown:
            raise ValueError(f"Model has classes {unknown} that are missing from model_info.json")

    @classmethod
    def load(cls, base_dir):
        base = Path(base_dir)
        missing = [f for f in REQUIRED_FILES if not (base / f).exists()]
        if missing:
            raise FileNotFoundError(
                "Missing model file(s): " + ", ".join(missing) +
                ". Run `python train_model.py` first to create them.")
        model = joblib.load(base / "emotion_model.pkl")
        vectorizer = joblib.load(base / "tfidf_vectorizer.pkl")
        info = json.loads((base / "model_info.json").read_text())
        return cls(model, vectorizer, info)

    @property
    def version_mismatch(self):
        saved = self.info.get("sklearn_version")
        return saved if saved and saved != sklearn.__version__ else None

    def analyze(self, text):
        """Validate -> clean -> vectorize (transform only) -> predict."""
        if not isinstance(text, str) or not text.strip():
            return Result("empty", "Please type a sentence first.")
        text = text.strip()
        if len(text) > MAX_CHARS:
            return Result("too_long", f"Please keep your text under {MAX_CHARS} characters.", text=text)
        if not any(ch.isascii() and ch.isalpha() for ch in text):
            return Result("no_letters", "Please include some English words - numbers, symbols "
                          "or emojis alone cannot express an emotion.", text=text)

        cleaned = clean_text(text, self.stop_words)
        if not cleaned:
            return Result("no_content", "After removing very common words (like 'the', 'is', 'and') "
                          "nothing was left. Try a fuller sentence, e.g. 'I feel happy today'.",
                          text=text, cleaned=cleaned)

        X = self.vectorizer.transform([cleaned])       # transform only - never fit
        if X.nnz == 0:
            return Result("unknown_words", "None of these words appear in the model's vocabulary, so "
                          "it cannot make a reliable guess. Try describing how you feel in simple "
                          "English words.", text=text, cleaned=cleaned)

        proba = self.model.predict_proba(X)[0]
        probs = {self.labels[int(c)]: float(p) for c, p in zip(self.model.classes_, proba)}
        best = max(probs, key=probs.get)
        return Result("ok", text=text, cleaned=cleaned, emotion=best, confidence=probs[best],
                      probabilities=dict(sorted(probs.items(), key=lambda kv: -kv[1])),
                      known_words=int(X.nnz))
