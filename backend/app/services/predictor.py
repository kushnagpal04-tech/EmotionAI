"""Inference pipeline: clean, tokenize, pad, predict."""
import re

import numpy as np
from keras.utils import pad_sequences

from app import config
from app.services.model_loader import Artifacts


class UnprocessableTextError(ValueError):
    """The text has nothing the model can read."""


def preprocess(text: str) -> str:
    """Identical to the training preprocessing. Do not reorder."""
    text = text.lower()
    text = re.sub(r"'", "", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def predict(artifacts: Artifacts, input_text: str, top_k: int) -> dict:
    tokenizer = artifacts.tokenizer
    sequence = tokenizer.texts_to_sequences([preprocess(input_text)])[0]
    if not sequence:
        raise UnprocessableTextError("Please enter text containing English letters or numbers.")

    padded = pad_sequences(
        [sequence], maxlen=config.MAX_SEQUENCE_LENGTH,
        padding=config.PADDING, truncating=config.TRUNCATING,
    )
    output = artifacts.model.predict(padded, verbose=0)[0]
    if output.shape != (len(config.EMOTION_LABELS),) or not np.isfinite(output).all():
        raise RuntimeError("Invalid model output")

    scores = [
        {"emotion": label, "probability": round(float(p) * 100, 2)}
        for label, p in zip(config.EMOTION_LABELS, output)
    ]
    best = int(np.argmax(output))
    oov = tokenizer.word_index.get(tokenizer.oov_token)
    return {
        "input_text": input_text,
        "predicted_emotion": config.EMOTION_LABELS[best],
        "confidence": scores[best]["probability"],
        "probabilities": scores,
        "top_predictions": sorted(scores, key=lambda s: s["probability"], reverse=True)[:top_k],
        "truncated": len(sequence) > config.MAX_SEQUENCE_LENGTH,
        "all_words_unknown": all(token == oov for token in sequence),
    }
