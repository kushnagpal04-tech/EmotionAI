"""
test_pipeline.py - quick checks that the saved model works.

Run:  python test_pipeline.py        (or: pytest -q)
"""
from pathlib import Path

import numpy as np

from preprocessing import clean_text
from predictor import MAX_CHARS, EmotionPredictor

predictor = EmotionPredictor.load(Path(__file__).resolve().parent)


def test_cleaning_matches_notebook():
    # Real example from your notebook: df.loc[1]['text'] after cleaning
    raw = "i can go from feeling so hopeless to so damned hopeful just from being around someone who cares and is awake"
    expected = "go feeling hopeless damned hopeful around someone cares awake"
    assert clean_text(raw, predictor.stop_words) == expected


def test_cleaning_rules():
    assert clean_text("I FEEL Great!!! 123 😀", predictor.stop_words) == "feel great"


def test_vectorizer_is_not_refitted():
    before = dict(predictor.vectorizer.vocabulary_)
    predictor.analyze("I feel really happy today")
    assert predictor.vectorizer.vocabulary_ == before


def test_valid_prediction():
    r = predictor.analyze("I feel so happy and grateful today")
    assert r.ok
    assert r.emotion in predictor.labels.values()
    assert abs(sum(r.probabilities.values()) - 1) < 1e-6
    assert r.confidence == max(r.probabilities.values())
    assert np.isfinite(r.confidence)


def test_invalid_inputs():
    assert predictor.analyze("").status == "empty"
    assert predictor.analyze("   \n ").status == "empty"
    assert predictor.analyze(None).status == "empty"
    assert predictor.analyze("12345 !!! ???").status == "no_letters"
    assert predictor.analyze("the is and a").status == "no_content"
    assert predictor.analyze("a" * (MAX_CHARS + 1)).status == "too_long"
    assert predictor.analyze("zzzzqqqq xxyyzz").status == "unknown_words"


def test_all_classes_are_named():
    assert sorted(predictor.labels.values()) == sorted(
        ["sadness", "anger", "love", "surprise", "fear", "joy"])


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print(f"\nAll {len(tests)} checks passed.")
