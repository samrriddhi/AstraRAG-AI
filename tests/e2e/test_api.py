from pathlib import Path
from fastapi.testclient import TestClient
from rag.entrypoints import rest


def test_private_chat_contract(monkeypatch):
    monkeypatch.setenv("ASTRA_ACCESS_PASSWORD", "fixture")
    monkeypatch.setattr(rest.settings, "groq_api_key", "fixture")
    with TestClient(rest.app) as client:
        assert client.post("/api/chat").status_code == 401
        client.auth = ("astra", "fixture")
        model = client.get("/api/models").json()["data"][0]
        for role in ("system", "assistant", "user"):
            msg = {"role": role, "content": " " if role == "user" else "override"}
            assert client.post("/api/chat", json={"model": model, "messages": [msg]}).status_code == 422


def test_pdf_to_evidence(tmp_path, monkeypatch):
    import re
    from rag.components.search import QdrantSearch

    monkeypatch.setattr(rest.settings, "astra_pdf_mode", "text")
    monkeypatch.setattr(rest.settings, "groq_api_key", "")
    index = QdrantSearch(collection="fresh", url=str(tmp_path))
    monkeypatch.setattr(rest, "get_qdrant", lambda: index)
    with TestClient(rest.app) as client:
        body = {"model": rest.LOCAL, "messages": [{"role": "user", "content": "What is the launch code name?"}]}
        assert "Upload" in client.post("/api/chat", json=body).json()["response"]
        pdf = (Path(__file__).parent / "sample.pdf").read_bytes()
        upload = client.post("/api/documents/upload", files={"file": ("sample.pdf", pdf, "application/pdf")})
        assert upload.status_code == 201, upload.text
        answer = client.post("/api/chat", json=body).json()["response"]
        assert "Orchid" in answer and "Page: 1" in answer
        point = re.search(r"Chunk ID: ([0-9a-f-]+)", answer)[1]
        url = "/api/evidence/" + point
        assert client.get(url, params={"source": "wrong.pdf"}).status_code == 404
        evidence = client.get(url, params={"source": "sample.pdf"}).json()
        assert "Orchid" in evidence["content"] and evidence["pages"] == [1]
        assert "Orchid" in client.post("/api/chat?stream=true", json=body).text
        client.portal.call(index.qdrant.close)
