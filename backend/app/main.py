"""Application entry point."""
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app import config
from app.routes.prediction import router
from app.services.model_loader import load_artifacts

logging.basicConfig(level=logging.INFO)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load once at startup. On failure, stay up so /health can report it."""
    try:
        app.state.artifacts = load_artifacts()
    except Exception:
        logging.exception("Could not load model artifacts")
        app.state.artifacts = None
    yield
    app.state.artifacts = None


app = FastAPI(title="EmotionAI API", version="1.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=config.CORS_ORIGINS,
                   allow_methods=["GET", "POST"], allow_headers=["Content-Type"])
app.include_router(router)
