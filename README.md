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
