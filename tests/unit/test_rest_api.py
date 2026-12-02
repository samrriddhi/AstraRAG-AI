"""Smoke tests for the FastAPI REST entrypoint."""

from fastapi.testclient import TestClient

from rag.config import settings
from rag.entrypoints.rest import app


client = TestClient(app)


def test_health_endpoint_returns_ok() -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_models_endpoint_returns_configured_model() -> None:
    response = client.get("/api/models")

    assert response.status_code == 200
    assert response.json() == {"data": [settings.groq_model]}


def test_upload_rejects_non_pdf() -> None:
    response = client.post("/api/documents/upload", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert response.status_code == 415


def test_upload_rejects_empty_pdf() -> None:
    response = client.post("/api/documents/upload", files={"file": ("empty.pdf", b"", "application/pdf")})
    assert response.status_code == 400


def test_upload_rejects_invalid_pdf_header() -> None:
    response = client.post("/api/documents/upload", files={"file": ("fake.pdf", b"not a PDF", "application/pdf")})
    assert response.status_code == 415


def test_chat_rejects_unknown_model() -> None:
    response = client.post("/api/chat", json={"model": "unknown", "messages": []})
    assert response.status_code == 400


def test_chat_without_credentials(monkeypatch) -> None:
    monkeypatch.setattr(settings, "groq_api_key", "")
    response = client.post("/api/chat", json={"model": settings.groq_model, "messages": []})
    assert response.status_code == 503


def test_private_instance_requires_authentication(monkeypatch) -> None:
    monkeypatch.setenv("ASTRA_ACCESS_PASSWORD", "test-password")
    assert client.get("/health").status_code == 200
    assert client.get("/api/models").status_code == 401
    assert client.get("/api/models", auth=("astra", "wrong")).status_code == 401
    assert client.get("/api/models", auth=("astra", "test-password")).status_code == 200
