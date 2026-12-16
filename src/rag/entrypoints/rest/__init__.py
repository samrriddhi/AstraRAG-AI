
"""REST API entry point for AstraRAG AI.

Exposes the Agent through FastAPI endpoints for model discovery
and document-based question answering.
"""

import asyncio
import threading
from uuid import UUID
import hashlib
import json
import logging
import os
import secrets
import base64
import binascii
import tempfile
from functools import lru_cache
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile, Request
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from rag.agent import Agent
from rag.config import get_openai_embed, get_qdrant, settings

from .models import BaseModel, Messages


logger = logging.getLogger(__name__)


app = FastAPI(
    title="AstraRAG AI",
    description="Document-based question answering using RAG.",
    version="1.0.0",
)


@app.middleware("http")
async def protect_private_instance(request: Request, call_next):
    """Optional browser-compatible HTTP Basic authentication for private hosting."""
    password = os.environ.get("ASTRA_ACCESS_PASSWORD", settings.astra_access_password)
    if password and request.url.path != "/health":
        authorization = request.headers.get("authorization", "")
        valid = False
        if authorization.startswith("Basic "):
            try:
                decoded = base64.b64decode(authorization[6:], validate=True)
                username, separator, supplied = decoded.partition(b":")
                valid = bool(separator) and secrets.compare_digest(username, b"astra") and secrets.compare_digest(supplied, password.encode("utf-8"))
            except (ValueError, binascii.Error):
                pass
        if not valid:
            return JSONResponse({"detail": "Authentication required."}, status_code=401, headers={"WWW-Authenticate": 'Basic realm="AstraRAG", charset="UTF-8"'})
    return await call_next(request)


class Data(BaseModel):
    """Request body for the chat endpoint."""

    model: str
    messages: Messages


@app.get("/health")
async def health_check() -> JSONResponse:
    """Return a lightweight liveness response for deployment health checks."""
    return JSONResponse({"status": "ok"})


LOCAL = "Local passage search"
pdf_lock = threading.Lock()


@app.get("/api/models")
async def get_models() -> JSONResponse:
    """Offer local retrieval and optionally configured generation."""
    return JSONResponse(
        {
            "data": ([settings.groq_model] if settings.groq_api_key else []) + [LOCAL]
        }
    )


MAX_UPLOAD_BYTES = 25 * 1024 * 1024
ALLOWED_UPLOAD_SUFFIXES = {".pdf"}
EMBEDDING_TOKEN_LIMIT = 480
CHUNK_TOKEN_LIMIT = 350


@lru_cache(maxsize=1)
def _get_embedding_tokenizer() -> Any:
    """Load the tokenizer used by the configured embedding model."""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(settings.embedding_model)


def _truncate_embedding_text(
    text: str,
    tokenizer: Any,
    max_tokens: int = EMBEDDING_TOKEN_LIMIT,
) -> str:
    """Ensure final contextualized text fits safely within the embedding window."""
    token_ids = tokenizer.encode(text, add_special_tokens=False)
    special_token_count = tokenizer.num_special_tokens_to_add(pair=False)
    content_token_limit = max_tokens - special_token_count

    if len(token_ids) + special_token_count <= max_tokens:
        return text
    if content_token_limit <= 0:
        raise ValueError("max_tokens must leave room for special tokens.")

    return tokenizer.decode(
        token_ids[:content_token_limit],
        skip_special_tokens=True,
    ).strip()


def _extract_chunk_pages(chunk: Any) -> list[int]:
    """Extract unique one-based PDF page numbers from Docling provenance."""
    pages: set[int] = set()
    metadata = getattr(chunk, "meta", None)
    for item in getattr(metadata, "doc_items", None) or []:
        for provenance in getattr(item, "prov", None) or []:
            page_number = getattr(provenance, "page_no", None)
            if isinstance(page_number, int) and page_number > 0:
                pages.add(page_number)
    return sorted(pages)


def _prepare_pdf(path: Path, filename: str) -> tuple[list[dict[str, Any]], list[list[float]]]:
    """Convert, chunk, and embed a PDF using local models."""
    if settings.astra_pdf_mode == "text":
        import pypdfium2 as pdfium

        # PDFium requires serialized access across threads.
        chunks = []
        with pdf_lock, pdfium.PdfDocument(str(path)) as pdf:
            for number in range(len(pdf)):
                page = pdf[number]
                try:
                    text = page.get_textpage().get_text_bounded().strip()
                    words = text.split()
                    for offset in range(0, len(words), 140):
                        chunks.append(dict(content=" ".join(words[offset:offset+160]),
                                           source=filename, pages=[number + 1]))
                        if offset + 160 >= len(words):
                            break
                finally:
                    page.close()
        if not chunks:
            raise HTTPException(422, "No readable text. Try Docling mode for scans.")
        encoder = get_openai_embed().embedder
        return chunks, [v.tolist() for v in encoder.embed([c["content"] for c in chunks])]

    from docling.document_converter import DocumentConverter
    from docling_core.transforms.chunker.hybrid_chunker import HybridChunker

    if os.name == "nt":
        from docling.backend.pypdfium2_backend import PyPdfiumDocumentBackend
        from docling.datamodel.base_models import InputFormat
        from docling.document_converter import PdfFormatOption

        converter = DocumentConverter(format_options={
            InputFormat.PDF: PdfFormatOption(backend=PyPdfiumDocumentBackend)
        })
    else:
        converter = DocumentConverter()
    converted = converter.convert(str(path))
    # Context headings are added after chunking, so enforce the limit again
    # on the final text that will actually be sent to the embedding model.
    chunker = HybridChunker(max_tokens=CHUNK_TOKEN_LIMIT)
    tokenizer = _get_embedding_tokenizer()
    chunks: list[dict[str, Any]] = []
    for chunk in chunker.chunk(dl_doc=converted.document):
        text = chunker.contextualize(chunk=chunk).strip()
        if text:
            text = _truncate_embedding_text(text, tokenizer)
            if text:
                chunks.append({"content": text, "source": filename, "pages": _extract_chunk_pages(chunk)})

    if not chunks:
        raise ValueError("No readable text chunks were found in this PDF.")

    embedder = get_openai_embed().embedder
    vectors = [
        next(iter(embedder.embed([chunk["content"]]))).tolist()
        for chunk in chunks
    ]
    return chunks, vectors


@app.post("/api/documents/upload")
async def upload_document(file: UploadFile = File(...)) -> JSONResponse:
    """Convert and index one PDF in the configured local Qdrant collection."""
    filename = Path(file.filename or "").name
    if Path(filename).suffix.lower() not in ALLOWED_UPLOAD_SUFFIXES:
        raise HTTPException(status_code=415, detail="Only PDF files are supported.")

    contents = await file.read(MAX_UPLOAD_BYTES + 1)
    if not contents:
        raise HTTPException(status_code=400, detail="The uploaded PDF is empty.")
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="PDF exceeds the 25 MB upload limit.")

    if b"%PDF-" not in contents[:1024]:
        raise HTTPException(status_code=415, detail="Invalid PDF file header.")

    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as temporary_file:
            temporary_file.write(contents)
            temporary_path = Path(temporary_file.name)

        document_hash = hashlib.sha256(contents).hexdigest()
        chunks, dense_vectors = await asyncio.to_thread(
            _prepare_pdf, temporary_path, filename
        )
        for chunk in chunks:
            chunk["document_hash"] = document_hash

        indexed_count = await get_qdrant().upsert_chunks(chunks, dense_vectors)
        return JSONResponse(
            {
                "filename": filename,
                "chunks_indexed": indexed_count,
                "collection": settings.qdrant_collection,
                "message": "PDF indexed successfully.",
            },
            status_code=201,
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("PDF indexing failed.")
        raise HTTPException(
            status_code=500,
            detail="Could not index PDF. Check the server logs.",
        ) from exc
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        await file.close()


@app.get("/api/evidence/{chunk_id}")
async def evidence(chunk_id: UUID | int, source: str):
    """Only return indexed text when both the point and source match."""
    index = get_qdrant()
    point = str(chunk_id) if isinstance(chunk_id, UUID) else chunk_id
    if isinstance(point, int) and not 0 <= point < 2**64:
        raise HTTPException(422, "Invalid point ID.")
    missing = HTTPException(404, "Citation unavailable in the current index.")
    if not await index.qdrant.collection_exists(index.collection):
        raise missing
    records = await index.qdrant.retrieve(
        collection_name=index.collection, ids=[point],
        with_payload=True, with_vectors=False,
    )
    payload = records[0].payload if records else None
    if not payload or payload.get("source") != source:
        raise missing
    return JSONResponse(
        {"content": payload["content"], "pages": payload.get("pages", [])},
        headers={"Cache-Control": "no-store"},
    )


async def local_passages(question: str) -> AsyncGenerator[str, None]:
    """Retrieve exact passages without invoking a chat provider."""
    index = get_qdrant()
    if not await index.qdrant.collection_exists(index.collection):
        yield "Upload a PDF before searching."
        return
    vector = await get_openai_embed().generate_embedding(question)
    hits = await index.hybrid_search(query=vector, keywords=[question], limit=3)
    if not hits:
        yield "No passages found."
        return
    yield "Closest indexed passages. Check the source for relevance.\n\n"
    for hit in hits:
        data = hit["data"]
        pages = ", ".join(map(str, data.get("pages", [])))
        suffix = f", Page: {pages}" if pages else ""
        yield (f'{data["content"]}\n[Source: {data["source"]}{suffix}, '
               f'Chunk ID: {data["chunk_id"]}]\n\n')


async def cited_response(agent: Agent, messages) -> AsyncGenerator[str, None]:
    """Expose a sole retrieval result separately from model-authored citations."""
    parts = []
    async for fragment in agent.generate(messages):
        parts.append(fragment)
        yield fragment
    references = getattr(agent, "references", set())
    if parts and len(references) == 1:
        reference = next(iter(references))
        if reference not in "".join(parts):
            yield "\n\nRetrieved passage (check relevance): " + reference


@app.post("/api/chat")
async def send_messages(data: Data, stream: bool = False):
    """Generate an answer using the AstraRAG agent.

    The system prompt is automatically added if it is not
    already included in the incoming conversation.

    Args:
        data: Request containing the model and conversation messages.
        stream: Whether to stream the response using SSE.

    Returns:
        A JSON response or a server-sent event stream.
    """

    if data.model not in (LOCAL, settings.groq_model):
        raise HTTPException(
            status_code=400,
            detail="The requested model is not configured for this application.",
        )

    if data.model != LOCAL and not settings.groq_api_key:
        raise HTTPException(
            status_code=503,
            detail="GROQ_API_KEY is not configured. Add it to your local .env file.",
        )

    if not data.messages.root:
        raise HTTPException(
            status_code=422,
            detail="At least one conversation message is required.",
        )

    for i, item in enumerate(data.messages.root):
        expected = "user" if i % 2 == 0 else "assistant"
        if (item.role != expected or getattr(item, "tool_calls", None)
                or not (item.content or "").strip()):
            raise HTTPException(422, "Expected alternating user and assistant text.")
    if data.messages.root[-1].role != "user":
        raise HTTPException(422, "The final message must be a question.")
    if data.model == LOCAL:
        response = local_passages(data.messages.root[-1].content)
    else:
        agent = Agent(model=data.model)
        messages = data.messages.model_dump(exclude_none=True)
        messages.insert(0, {"role": "system", "content": agent.system})
        response = cited_response(agent, messages)

    if stream:

        async def stream_response() -> AsyncGenerator[str, None]:
            try:
                async for chunk in response:
                    yield f"data: {json.dumps(chunk)}\n\n"
            except Exception:
                logger.exception("Chat response stream failed.")
                yield (
                    "event: error\n"
                    'data: {"error": "The response stream encountered an error. Please try again."}\n\n'
                )

        return StreamingResponse(
            stream_response(),
            media_type="text/event-stream",
        )

    buffer = ""

    try:
        async for chunk in response:
            buffer += chunk
    except Exception as exc:
        logger.exception("Chat generation failed.")
        raise HTTPException(status_code=502, detail="Chat generation failed. Check API availability and quota.") from exc

    return JSONResponse(
        {
            "response": buffer
        }
    )


# Mount after API routes so the production UI shares the API origin.
frontend_dir = os.environ.get("ASTRA_FRONTEND_DIR")
if frontend_dir:
    app.mount("/", StaticFiles(directory=frontend_dir, html=True), name="frontend")


def api() -> None:
    """Run the FastAPI application using Uvicorn."""

    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8000"))

    uvicorn.run(
        app,
        host=host,
        port=port,
    )
