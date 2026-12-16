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
    assert response.json()['data'] == ([settings.groq_model] if settings.groq_api_key else []) + ['Local passage search']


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


def test_successful_upload_uses_index(monkeypatch) -> None:
    from unittest.mock import AsyncMock, Mock
    import rag.entrypoints.rest as rest

    chunks = [{"content": "Example", "source": "example.pdf", "pages": [1]}]
    prepare = Mock(return_value=(chunks, [[0.1, 0.2]]))
    index = Mock()
    index.upsert_chunks = AsyncMock(return_value=1)
    monkeypatch.setattr(rest, "_prepare_pdf", prepare)
    monkeypatch.setattr(rest, "get_qdrant", lambda: index)
    response = client.post("/api/documents/upload", files={"file": ("example.pdf", b"%PDF-1.7\nexample", "application/pdf")})
    assert response.status_code == 201
    assert response.json()["chunks_indexed"] == 1
    index.upsert_chunks.assert_awaited_once()
    assert len(chunks[0]["document_hash"]) == 64
    assert not prepare.call_args.args[0].exists()


def test_chat_json_and_stream_without_network(monkeypatch) -> None:
    import rag.entrypoints.rest as rest

    class FakeAgent:
        system = "Answer from documents."

        def __init__(self, model):
            self.model = model

        async def generate(self, messages):
            assert messages[0]["role"] == "system"
            yield "Hello"
            yield " world"

    monkeypatch.setattr(settings, "groq_api_key", "test-only")
    monkeypatch.setattr(rest, "Agent", FakeAgent)
    body = {"model": settings.groq_model, "messages": [{"role": "user", "content": "Question"}]}
    response = client.post("/api/chat", json=body)
    assert response.status_code == 200
    assert response.json() == {"response": "Hello world"}
    response = client.post("/api/chat?stream=true", json=body)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert 'data: "Hello"' in response.text
    assert 'data: " world"' in response.text


def test_password_loaded_from_dotenv(tmp_path, monkeypatch):
    from rag.config import Settings
    from rag.entrypoints import rest

    monkeypatch.delenv("ASTRA_ACCESS_PASSWORD", raising=False)
    env = tmp_path / ".env"
    env.write_text("ASTRA_ACCESS_PASSWORD=local-fixture")
    monkeypatch.setattr(rest, "settings", Settings(_env_file=env))
    assert client.get("/api/models").status_code == 401
    assert client.get("/api/models", auth=("astra", "local-fixture")).status_code == 200


async def test_retrieved_reference_is_separate_and_unambiguous():
    from rag.entrypoints.rest import cited_response

    ref = "[Source: sample.pdf, Page: 1, Chunk ID: 12]"

    class Model:
        references = {ref}
        answer = "Orchid"

        async def generate(self, messages):
            yield self.answer

    model = Model()

    async def answer():
        return "".join([part async for part in cited_response(model, [])])

    assert await answer() == "Orchid\n\nRetrieved passage (check relevance): " + ref
    model.answer += ref
    assert await answer() == model.answer
    model.answer = "Not enough information"
    model.references.add("another result")
    assert await answer() == model.answer
