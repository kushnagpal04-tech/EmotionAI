<<<<<<< HEAD
# EmotionAI

A full-stack web app that classifies the emotion in English text (sadness, joy, love, anger, fear, surprise) with a pretrained Bidirectional GRU model.

## Features
- Real predictions with all six probabilities
- Input validation and unknown-word warnings
- Responsive React interface with bars and a radar chart

## Tech stack
TensorFlow/Keras, FastAPI, Pydantic, React, Vite, Tailwind CSS, Framer Motion, Recharts

## Architecture
```mermaid
flowchart LR
  A[React app] -->|POST /predict| B[FastAPI]
  B --> C[Clean text] --> D[Tokenize] --> E[Pad to 50, post] --> F[BiGRU model]
  F -->|6 probabilities| B --> A
```

## Model
Embedding (10,000 x 300), BiGRU (128), BiGRU (64), softmax (6), with dropout after each BiGRU. A BiGRU reads a sentence both forwards and backwards.

## Folder structure
```
backend/    app/  artifacts/  tests/
frontend/   src/
```

## Run locally
Backend (Python 3.12):
```bash
cd backend
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
python -m pytest
uvicorn app.main:app --reload
```
If `tensorflow-cpu` will not install (common on Macs), use `tensorflow==2.22.0`.

Frontend (Node.js 20.19+ or 22.12+), in a second terminal:
```bash
cd frontend
npm install
cp .env.example .env           # Windows: copy .env.example .env
npm run dev
```
Open http://localhost:5173.

## API
| Method | Path | Purpose |
|---|---|---|
| GET | `/` | Welcome message |
| GET | `/health` | Model status |
| POST | `/predict` | Classify text |

Interactive docs: http://localhost:8000/docs

```json
{ "input_text": "I am feeling very happy today", "top_k": 6 }
```
The response holds `input_text`, `predicted_emotion` ("joy" for this example), `confidence` (percent), `probabilities`, `top_predictions`, `truncated` and `all_words_unknown`.

## Deploy on Render
**Backend (Web Service)**
- Root directory: `backend`
- Build: `pip install -r requirements.txt`
- Start: `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
- Environment: `PYTHON_VERSION=3.12.8`, `CORS_ORIGINS=<frontend URL>`

**Frontend (Static Site)**
- Root directory: `frontend`
- Build: `npm install && npm run build`
- Publish directory: `dist`
- Environment: `VITE_API_URL=<backend URL>`

Memory: loading and running the model peaked at about 801 MB in a Linux test, so a 512 MB instance is likely too small.

## Screenshots
Add screenshots of the running app here.

## Future improvements
- Lazy-load the chart to shrink the JavaScript bundle
- Reduce backend memory use
=======
# 🧠 EmotionAI – Emotion Detection System

AI-powered emotion detection built with **TF-IDF + Logistic Regression** and a **Streamlit** web app.
It classifies a sentence into one of six emotions: **joy, sadness, anger, fear, love, surprise**.

Model test accuracy: **88.81 %** (3,200 held-out sentences, from the original notebook).

## Project structure

```
emotion-ai/
├── app.py                 # Streamlit user interface
├── predictor.py           # loads the model + makes predictions (no UI code)
├── preprocessing.py       # text cleaning – SAME code for training and prediction
├── train_model.py         # recreates your notebook's final model and saves it
├── test_pipeline.py       # quick checks that everything works
├── requirements.txt       # dependencies
├── .gitignore
├── .streamlit/config.toml # theme settings
│
├── train.txt              # YOU add this (dataset) – not uploaded to GitHub
│
├── emotion_model.pkl      # CREATED by train_model.py  (Logistic Regression)
├── tfidf_vectorizer.pkl   # CREATED by train_model.py  (fitted TF-IDF)
└── model_info.json        # CREATED by train_model.py  (labels, stop-words, metrics)
```

The three generated files **must be committed to GitHub** – the deployed app loads them at start-up.

---

## 1. Run locally in VS Code

You need **Python 3.11 or newer** (check with `python --version`).

1. Put your files in a folder named `emotion-ai` and open it in VS Code (**File → Open Folder**).
2. Download the dataset *"Emotions dataset for NLP"* from Kaggle
   (<https://www.kaggle.com/datasets/praveengovi/emotions-dataset-for-nlp>) and copy **`train.txt`** into the folder.
   This is the same `train.txt` your notebook reads.
3. Open the VS Code terminal (**Terminal → New Terminal**) and run:

**Windows (PowerShell)**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python train_model.py
python test_pipeline.py
streamlit run app.py
```

**macOS / Linux**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python train_model.py
python test_pipeline.py
streamlit run app.py
```

* If PowerShell blocks activation, run `Set-ExecutionPolicy -Scope Process Bypass` first.
* `train_model.py` takes under a minute. At the end it prints **`MATCHES YOUR NOTEBOOK`** when the accuracy
  (88.81 %) and the per-emotion precision/recall/F1 equal your notebook's results. It then writes the three model files.
* `python test_pipeline.py` should print `All 6 checks passed.`
* The app opens at <http://localhost:8501>.

> **Why train inside the same virtual environment?** `.pkl` files can only be loaded safely by the same
> scikit-learn version that created them. Installing from `requirements.txt` first guarantees your local
> model files match the version Streamlit Cloud will install.

### What `train_model.py` does (plain English)
It repeats your notebook's final pipeline: read `train.txt` → turn emotion names into numbers → clean the text
→ 80/20 split (`random_state=42`) → fit TF-IDF on the training part only → train Logistic Regression with the best
settings your RandomizedSearchCV found (`C = 6.7966`, `class_weight = 'balanced'`) → evaluate → save.
Want to re-run the whole search as in the notebook? Use `python train_model.py --search`.

### How the app avoids mistakes
* The **same** `clean_text()` function is used when training and when predicting.
* The TF-IDF vectorizer is **loaded already-fitted** and only calls `.transform()` – it is never refitted on user input.
* Empty text, numbers/symbols only, text with no known words, and over-long text (500+ chars) are handled with clear messages.

---

## 2. Upload to GitHub

1. Create a free account at <https://github.com> and click **New repository**. Name it `emotion-ai`, keep it **Public**
   (required for the free Streamlit Cloud tier), and **don't** tick "Add a README".
2. Install Git (<https://git-scm.com>) if needed, then in the VS Code terminal (inside `emotion-ai/`):

```bash
git init
git add .
git commit -m "EmotionAI: emotion detection Streamlit app"
git branch -M main
git remote add origin https://github.com/<YOUR-USERNAME>/emotion-ai.git
git push -u origin main
```

3. Refresh the GitHub page and **check these files are listed**:
   `app.py`, `predictor.py`, `preprocessing.py`, `requirements.txt`, `emotion_model.pkl`,
   `tfidf_vectorizer.pkl`, `model_info.json`. (`train.txt` is intentionally ignored.)

*(No Git? On the GitHub repo page choose **Add file → Upload files** and drag the files in – each file must be under 25 MB.)*

---

## 3. Deploy on Streamlit Community Cloud

1. Go to <https://share.streamlit.io> and sign in **with GitHub**.
2. Click **Create app** → **Deploy a public app from GitHub**.
3. Choose your repository `emotion-ai`, branch `main`, and main file path **`app.py`**.
4. Open **Advanced settings** and choose **Python 3.12** (3.11–3.13 all work).
5. (Optional) pick a custom sub-domain, e.g. `emotionai-yourname`.
6. Click **Deploy**. The first build takes a few minutes while packages install.
7. Share the `https://<your-subdomain>.streamlit.app` link. Any later `git push` redeploys automatically.

---

## 4. Fixing common errors

| Problem | Fix |
|---|---|
| **"Model files not found"** in the app | The three generated files were not pushed. Run `python train_model.py`, then `git add emotion_model.pkl tfidf_vectorizer.pkl model_info.json`, commit and push. File names are case-sensitive on Streamlit Cloud. |
| **`InconsistentVersionWarning` / "model could not be loaded" / `AttributeError` when unpickling** | The `.pkl` files were created with a different scikit-learn version. Re-create them inside a venv that used `pip install -r requirements.txt`, then commit and push the new files. |
| **`ModuleNotFoundError: No module named ...`** | The package is missing from `requirements.txt`, or the file is not in the repo's **root** folder. Add the package, push, and use **Reboot app** in Streamlit Cloud. |
| **`Could not find a version that satisfies the requirement scikit-learn==...`** locally | Your Python is too old. Install Python 3.11+ and recreate the venv. |
| **`LookupError: Resource stopwords not found`** (training) | `train_model.py` downloads it automatically; if you are offline run `python -c "import nltk; nltk.download('stopwords')"` once. The deployed app does **not** need NLTK data – the stop-word list is stored in `model_info.json`. |
| **`FileNotFoundError: train.txt`** | Put `train.txt` next to `train_model.py`, or run `python train_model.py --data path/to/train.txt`. |
| **Build fails on Streamlit Cloud with a Python-version error** | In the app's **Settings → General**, set Python to 3.12 and reboot (or delete and redeploy the app with that Advanced setting). |
| **App says "You do not have access"** | The GitHub repo is private. Make it public, or grant Streamlit access to private repos in your GitHub settings. |
| **App is "sleeping"** | Free apps sleep after inactivity. Click *Yes, get this app back up!* – it wakes in seconds. |
| **Changes don't show up** | Confirm `git push` succeeded, then use **⋮ → Reboot app**. |
| **`git push` rejected / authentication failed** | GitHub no longer accepts passwords – sign in through the browser prompt, or use a Personal Access Token. |

---

## Model details

* **Dataset:** "Emotions dataset for NLP" – 16,000 labelled English messages, six emotions.
* **Preprocessing:** lowercase → remove punctuation → remove digits → remove non-ASCII characters (emojis) → remove NLTK English stop-words.
* **Features:** `TfidfVectorizer()` (default settings), fitted on the training split only.
* **Classifier:** `LogisticRegression(C=6.7966, class_weight='balanced', solver='lbfgs', max_iter=1000)`.
* **Results (20 % hold-out, from the notebook):** accuracy 88.81 % · macro-average F1 0.86 · weighted F1 0.89.
* **Limitations:** English only; treats words independently (sarcasm and negation can fool it); trained on short,
  tweet-style messages.
>>>>>>> 7078a347aa5388c04e68e2cbe54094c3357c4aea
