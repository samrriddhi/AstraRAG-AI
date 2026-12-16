"""Exercise real local retrieval and the SDK with a deterministic HTTP transport."""
import json
import httpx
import pytest
from openai import AsyncOpenAI
from rag.agent import Agent
from rag.config import get_openai_embed
from rag.components.chat import OpenAIChat
from rag.components.search import QdrantSearch


@pytest.fixture
def docs():
    return ["My dog's name is Lua.", "The car was a Honda.", "A book by Dickens."]


@pytest.fixture
def openai_embed():
    return get_openai_embed()


@pytest.fixture
async def qdrant_search(tmp_path, docs, openai_embed):
    index = QdrantSearch(collection="test", url=str(tmp_path))
    try:
        chunks = [dict(content=d, source="test.pdf", pages=[i], document_hash="v1")
                  for i, d in enumerate(docs, 1)]
        vectors = [await openai_embed.generate_embedding(d) for d in docs]
        await index.upsert_chunks(chunks, vectors)
        await index.upsert_chunks(chunks, vectors)
        assert (await index.qdrant.count("test")).count == len(docs)
        yield index
    finally:
        await index.qdrant.close()


def provider(request):
    value = request.headers["mock-response"]
    if json.loads(request.content)["messages"][-1]["role"] == "tool":
        value = "Answer after retrieval"
    delta = {"content": value}
    if value.startswith("f:"):
        function = json.loads(value[2:])
        function["arguments"] = json.dumps(function["arguments"])
        delta = {"tool_calls": [dict(index=0, id="call1", type="function", function=function)]}
    event = json.dumps({"choices": [{"index": 0, "delta": delta}]})
    return httpx.Response(200, headers={"content-type": "text/event-stream"},
                          text=f"data: {event}\n\ndata: [DONE]\n\n")


@pytest.fixture
async def openai_chat():
    async with httpx.AsyncClient(transport=httpx.MockTransport(provider)) as client:
        yield OpenAIChat(api_key="fixture", base_url="https://fixture.invalid/v1",
                         _openai_client_class=lambda **kw: AsyncOpenAI(http_client=client, **kw))


@pytest.fixture
def agent(qdrant_search, openai_chat, openai_embed):
    return Agent(model="fixture", _chat=openai_chat, _search=qdrant_search, _embed=openai_embed)
