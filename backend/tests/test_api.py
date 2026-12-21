import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services.predictor import preprocess


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_preprocess():
    assert preprocess("  I'm SO   happy!! ") == "im so happy"


def test_health(client):
    assert client.get("/health").json()["model_loaded"] is True


@pytest.mark.parametrize("text,emotion", [
    ("i feel so sad and alone", "sadness"), ("I am feeling very happy today", "joy"),
    ("i feel loved", "love"), ("I am furious at him", "anger"),
    ("I am terrified of the dark", "fear"), ("I am amazed and shocked", "surprise"),
])
def test_predict(client, text, emotion):
    body = client.post("/predict", json={"input_text": text, "top_k": 3}).json()
    assert body["predicted_emotion"] == emotion
    assert len(body["probabilities"]) == 6 and len(body["top_predictions"]) == 3
    assert sum(s["probability"] for s in body["probabilities"]) == pytest.approx(100, abs=0.1)


@pytest.mark.parametrize("payload", [
    {"input_text": "   "}, {"input_text": "!!! ???"}, {"input_text": "a" * 1001},
    {"input_text": "hi", "top_k": 0}, {"input_text": "hi", "top_k": 7}, {},
])
def test_validation(client, payload):
    assert client.post("/predict", json=payload).status_code == 422


def test_unavailable_model(client, monkeypatch):
    monkeypatch.setattr(app.state, "artifacts", None)
    assert client.get("/health").status_code == 503
    assert client.post("/predict", json={"input_text": "hi"}).status_code == 503
