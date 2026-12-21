"""
train_model.py
--------------
Re-creates the final model from your notebook and saves it for the web app.

What it does (same as NLP_FIRST_PROJECT.ipynb):
  1. Reads train.txt  (text;emotion)
  2. Maps emotions to numbers in order of first appearance
  3. Cleans text (preprocessing.py)
  4. Splits 80/20 with random_state=42, stratified
  5. Fits TfidfVectorizer on the TRAIN part only
  6. Trains Logistic Regression with the best parameters your
     RandomizedSearchCV found (C=6.7966, class_weight='balanced')
  7. Evaluates on the 20% test part and compares with your notebook
  8. Saves:  emotion_model.pkl, tfidf_vectorizer.pkl, model_info.json

Usage:
    python train_model.py                      # uses ./train.txt
    python train_model.py --data path/to/train.txt
    python train_model.py --search             # re-run the full RandomizedSearchCV
"""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.naive_bayes import MultinomialNB

from preprocessing import clean_text

BASE_DIR = Path(__file__).resolve().parent

# ---- Values copied from YOUR notebook outputs (used only for comparison) ----
NOTEBOOK_BEST_PARAMS = {"C": 6.79657809075816, "class_weight": "balanced", "solver": "lbfgs"}
NOTEBOOK_CV_ACCURACY = 0.8789060226739641
NOTEBOOK_TEST_ACCURACY = 0.888125
NOTEBOOK_EMOTION_ORDER = ["sadness", "anger", "love", "surprise", "fear", "joy"]  # ids 0..5
NOTEBOOK_REPORT = {  # (precision, recall, f1) per class id, from classification_report
    0: (0.93, 0.91, 0.92), 1: (0.87, 0.87, 0.87), 2: (0.78, 0.82, 0.80),
    3: (0.76, 0.85, 0.80), 4: (0.86, 0.83, 0.85), 5: (0.91, 0.91, 0.91),
}


def get_stop_words():
    """Load NLTK English stop-words (downloads them the first time)."""
    import nltk
    from nltk.corpus import stopwords
    try:
        return set(stopwords.words("english"))
    except LookupError:
        nltk.download("stopwords", quiet=True)
        return set(stopwords.words("english"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(BASE_DIR / "train.txt"))
    parser.add_argument("--search", action="store_true",
                        help="re-run RandomizedSearchCV instead of using the known best parameters")
    parser.add_argument("--out", default=str(BASE_DIR), help="folder to save the model files")
    args = parser.parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        sys.exit(f"\n[ERROR] Dataset not found: {data_path}\n"
                 "Download 'Emotions dataset for NLP' (train.txt) from Kaggle:\n"
                 "https://www.kaggle.com/datasets/praveengovi/emotions-dataset-for-nlp\n"
                 "and put train.txt next to this script (or use --data path/to/train.txt).")

    # 1. Load -------------------------------------------------------------
    df = pd.read_csv(data_path, sep=";", header=None, names=["text", "emotions"])
    print(f"Loaded {len(df)} rows from {data_path.name}")

    # 2. Label mapping: order of first appearance (identical to the notebook)
    emotion_number = {emo: i for i, emo in enumerate(df["emotions"].unique())}
    id2label = {i: emo for emo, i in emotion_number.items()}
    print("Label mapping:", emotion_number)
    if [id2label[i] for i in sorted(id2label)] != NOTEBOOK_EMOTION_ORDER:
        print("[WARN] Label order differs from your notebook "
              f"({NOTEBOOK_EMOTION_ORDER}). The app will still work because the "
              "mapping is saved, but metrics may be ordered differently.")
    df["emotions"] = df["emotions"].map(emotion_number)

    # 3. Clean ------------------------------------------------------------
    stop_words = get_stop_words()
    df["text"] = df["text"].apply(lambda t: clean_text(t, stop_words))

    # 4. Split (same settings as the notebook) ------------------------------
    X, y = df["text"].astype(str), df["emotions"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    # 5. TF-IDF: fit on TRAIN only ----------------------------------------
    tfidf = TfidfVectorizer()
    X_train_tfidf = tfidf.fit_transform(X_train)
    X_test_tfidf = tfidf.transform(X_test)

    # Baselines from the notebook (for the comparison table in the app)
    bow = CountVectorizer()
    nb = MultinomialNB().fit(bow.fit_transform(X_train), y_train)
    nb_acc = accuracy_score(y_test, nb.predict(bow.transform(X_test)))
    base_lr = LogisticRegression().fit(X_train_tfidf, y_train)
    base_lr_acc = accuracy_score(y_test, base_lr.predict(X_test_tfidf))

    # 6. Final Logistic Regression ------------------------------------------
    if args.search:
        from scipy.stats import loguniform
        search = RandomizedSearchCV(
            LogisticRegression(max_iter=1000),
            {"C": loguniform(0.01, 100), "solver": ["lbfgs"], "class_weight": [None, "balanced"]},
            n_iter=15, cv=3, scoring="accuracy", n_jobs=-1, random_state=42, verbose=1)
        search.fit(X_train_tfidf, y_train)
        model, best_params, cv_acc = search.best_estimator_, search.best_params_, float(search.best_score_)
        cv_source = "re-computed by RandomizedSearchCV in train_model.py"
    else:
        best_params = NOTEBOOK_BEST_PARAMS
        model = LogisticRegression(max_iter=1000, **best_params).fit(X_train_tfidf, y_train)
        cv_acc = NOTEBOOK_CV_ACCURACY
        cv_source = "from your notebook's RandomizedSearchCV output"

    # 7. Evaluate --------------------------------------------------------------
    pred = model.predict(X_test_tfidf)
    acc = accuracy_score(y_test, pred)
    names = [id2label[i] for i in sorted(id2label)]
    report = classification_report(y_test, pred, target_names=names, output_dict=True)
    print(f"\nTest accuracy: {acc:.6f}   (notebook: {NOTEBOOK_TEST_ACCURACY:.6f})")
    print(classification_report(y_test, pred, target_names=names))

    ok = abs(acc - NOTEBOOK_TEST_ACCURACY) < 0.005
    for i, (p, r, f) in NOTEBOOK_REPORT.items():
        got = report[id2label[i]]
        ok &= all(abs(a - b) <= 0.011 for a, b in
                  zip((p, r, f), (got["precision"], got["recall"], got["f1-score"])))
    print("MATCHES YOUR NOTEBOOK" if ok else
          "[WARN] Results differ from your notebook. Check you are using the same train.txt "
          "(16,000 rows) - the model files are still saved.")

    # 8. Save ------------------------------------------------------------------
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out / "emotion_model.pkl")
    joblib.dump(tfidf, out / "tfidf_vectorizer.pkl")
    info = {
        "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "sklearn_version": sklearn.__version__,
        "dataset": {"rows": int(len(df)), "train_rows": int(len(X_train)), "test_rows": int(len(X_test))},
        "labels": {str(i): n for i, n in id2label.items()},
        "stop_words": sorted(stop_words),
        "hyperparameters": {"C": float(best_params["C"]), "class_weight": best_params["class_weight"],
                            "solver": best_params["solver"], "max_iter": 1000},
        "vocabulary_size": int(len(tfidf.vocabulary_)),
        "metrics": {"accuracy": float(acc), "cv_accuracy": cv_acc, "cv_source": cv_source,
                    "report": report},
        "comparison": [
            {"name": "Bag-of-Words + Naive Bayes", "accuracy": float(nb_acc)},
            {"name": "TF-IDF + Logistic Regression (default)", "accuracy": float(base_lr_acc)},
            {"name": "TF-IDF + Logistic Regression (tuned) - final model", "accuracy": float(acc)},
        ],
    }
    (out / "model_info.json").write_text(json.dumps(info, indent=2))
    print(f"\nSaved to {out}: emotion_model.pkl, tfidf_vectorizer.pkl, model_info.json")


if __name__ == "__main__":
    main()
