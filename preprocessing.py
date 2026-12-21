"""
preprocessing.py
----------------
The EXACT text-cleaning steps from your notebook, in the same order.

This one function is imported by BOTH train_model.py (training) and
predictor.py / app.py (prediction). Using the same code in both places
guarantees that a sentence typed in the app is cleaned exactly the way the
training sentences were cleaned.

Notebook order:
    1. lowercase
    2. remove punctuation      (string.punctuation)
    3. remove digits
    4. remove non-ASCII chars  (your remove_emoji function)
    5. remove English stop-words (NLTK list, split on spaces)
"""
import string

_PUNCT_TABLE = str.maketrans("", "", string.punctuation)


def clean_text(text, stop_words):
    """Clean one sentence exactly like the notebook did."""
    text = str(text).lower()                                   # 1
    text = text.translate(_PUNCT_TABLE)                        # 2
    text = "".join(ch for ch in text if not ch.isdigit())      # 3
    text = "".join(ch for ch in text if ch.isascii())          # 4
    words = [w for w in text.split() if w not in stop_words]   # 5
    return " ".join(words)
