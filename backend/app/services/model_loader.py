"""Loads the trained artifacts. Only load trusted files: pickle can execute code."""
import pickle
from dataclasses import dataclass
from typing import Any

import keras

from app import config


@dataclass(frozen=True)
class Artifacts:
    model: Any
    tokenizer: Any


def load_artifacts() -> Artifacts:
    for path in (config.MODEL_PATH, config.TOKENIZER_PATH):
        if not path.is_file():
            raise FileNotFoundError(f"Missing artifact: {path.name}")
    model = keras.models.load_model(config.MODEL_PATH, compile=False)
    with config.TOKENIZER_PATH.open("rb") as file:
        tokenizer = pickle.load(file)
    expected = (config.MAX_SEQUENCE_LENGTH, len(config.EMOTION_LABELS))
    actual = (model.input_shape[-1], model.output_shape[-1])
    if actual != expected:
        raise ValueError(f"Model shape mismatch: expected {expected}, got {actual}")
    return Artifacts(model, tokenizer)
