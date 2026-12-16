# AstraRAG AI

A local-first document question-answering application built with retrieval-augmented generation (RAG). It indexes documents into Qdrant and answers questions using retrieved passages, with source and chunk citations.

> **Try it without a chat API key.** Set `ASTRA_PDF_MODE=text` in `.env`, leave `GROQ_API_KEY` blank and start the API and UI below. Upload `tests/e2e/sample.pdf`, ask "What is the launch code name?" and select **Inspect passage**. Page 1 contains Orchid. Initial embedding model downloads need internet access.

## Current capabilities

- FastAPI chat API with streaming Server-Sent Events.
- Groq chat completions through the OpenAI-compatible API.
- Local dense embeddings using FastEmbed and `BAAI/bge-small-en-v1.5` (384 dimensions).
- Local persistent Qdrant storage.
- Dense semantic search, BM25 keyword search, and hybrid retrieval with Reciprocal Rank Fusion.
- PDF conversion and chunking with Docling through the browser upload API or Marimo notebook.
- Source filename, PDF page numbers (when available), and Qdrant chunk ID included in retrieved context.
- Idempotent PDF uploads using a SHA-256 document hash and deterministic chunk IDs.
- Re-uploading a changed PDF with the same filename indexes the new version before deleting older chunks for that filename.
- Streaming chat errors are logged by the API and surfaced to the chat UI.
- React + Vite chat interface with Markdown-rendered answers.
- Browser-based PDF upload and local ingestion into the configured Qdrant collection (25 MB per file).
- Deterministic abstention for requests requiring unavailable live information or private account access, plus document-grounded abstention when retrieval has no supporting content.

## Architecture

- **Frontend:** React, TypeScript, Vite
- **API:** Python, FastAPI
- **LLM:** Groq API (requires a Groq API key; free-tier availability and limits are controlled by Groq)
- **Embeddings:** FastEmbed running locally
- **Vector store:** Qdrant local mode
- **Document processing:** Docling and Marimo

No paid hosting, hosted embedding API, or managed vector database is required for local development. The first run downloads the embedding model to the local machine.

## Requirements

- Python 3.13+
- [uv](https://docs.astral.sh/uv/)
- Node.js and npm
- A Groq API key for answer generation

## Setup

### 1. Clone and configure

```powershell
git clone https://github.com/samrriddhi/AstraRAG-AI.git
cd AstraRAG-AI
Copy-Item .env.example .env
```

For generated answers only, set `GROQ_API_KEY` in `.env`. The default model and local Qdrant settings are already provided in `.env.example`.

### 2. Install Python dependencies

```powershell
uv sync --all-groups
```

### 3. Start the API

```powershell
uv run uvicorn rag.entrypoints.rest:app --reload --host 127.0.0.1 --port 8000
```

API documentation: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

### 4. Start the React interface

In a second terminal:

```powershell
cd rag-ui
npm install
npm run dev
```

Open the local URL printed by Vite. Its development proxy forwards `/api` requests to the FastAPI server on port 8000.

## Index documents

The React chat interface includes an **Upload PDF** control. Select a PDF (up to 25 MB); the API converts it with Docling, chunks it with `HybridChunker`, generates dense and BM25 embeddings locally, and indexes the chunks in the configured Qdrant collection. The upload endpoint is `POST /api/documents/upload` and returns the number of chunks indexed.

The Marimo notebook remains available for batch ingestion and alternative chunking strategies:

```powershell
# From the repository root
uv run marimo edit notebooks/create_collection.py
```

**Important:** Stop the FastAPI process before running the Marimo notebook. Both processes use Qdrant local storage, which should not be opened by two processes at the same time.

The browser upload path is idempotent per filename and file content: re-uploading the same PDF reuses deterministic chunk IDs, while uploading changed content under the same filename indexes the new version first and then removes older chunks for that filename. Other filenames are not targeted by that cleanup. The Marimo notebook is a separate batch-ingestion path and does not currently share this replacement workflow. Keep a backup of `qdrant_storage/` before experimenting with ingestion or collection settings.

## Tests

Run the backend suite from the project root:

```powershell
uv run pytest tests -q
```

Integration tests use temporary local Qdrant storage, real FastEmbed models and a simulated chat provider. The PDF test exercises the lightweight text path. To run the browser test from `rag-ui`, run `npm ci`, `npm run build`, `npx playwright install chromium` and `npx playwright test`. This uses the production build with simulated API responses.

## Retrieval evaluation (Phase 2)

A small offline evaluation module is available at `src/rag/evaluation/metrics.py`. It provides:

- **Precision@K:** proportion of the top-K retrieved chunks that are relevant.
- **Recall@K:** proportion of labelled relevant chunks found in the top-K results.
- **Reciprocal Rank (RR):** inverse rank of the first relevant chunk.
- **Mean Reciprocal Rank (MRR):** average RR across evaluation queries.

These metrics use human-labelled relevant chunk IDs; they do not call an LLM or require an external service. Add a representative set of questions and their relevant chunk IDs before interpreting scores. The current unit tests validate metric calculations, not AstraRAG's retrieval quality on a labelled corpus.

Run the metric tests with:

```powershell
uv run pytest tests/unit/evaluation -q
```

### Run retrieval evaluation on your local index

The starter dataset is at `data/evaluation/retrieval_dataset.json`. Its ocean-related questions are examples only; confirm they are answerable from the PDF you indexed, then add the relevant Qdrant chunk IDs to each `relevant_chunk_ids` array. You can find chunk IDs in the source citations returned by AstraRAG when you ask each question.

After labelling at least one relevant chunk ID per query, run from the repository root:

```powershell
uv run python scripts/evaluate_retrieval.py
```

The runner uses the configured local embedding model and Qdrant collection to compare dense, sparse (BM25), and hybrid retrieval. It evaluates hybrid candidate pools of 5, 10, and 20 while keeping the final result count at five, then reports Precision@5, Recall@5, and MRR for each configuration. The current dataset contains 19 manually labelled questions based on the indexed ocean document. Treat the labels as an initial benchmark and inspect chunk text before extending or changing them.

Initial local baseline (19 queries):

| Strategy | Precision@5 | Recall@5 | MRR |
|---|---:|---:|---:|
| Dense | 0.2316 | 0.9474 | 1.0000 |
| Sparse (BM25) | 0.2526 | 1.0000 | 0.9737 |
| Hybrid, prefetch 5 | 0.2526 | 1.0000 | 1.0000 |
| Hybrid, prefetch 10 | 0.2526 | 1.0000 | 1.0000 |
| Hybrid, prefetch 20 | 0.2526 | 1.0000 | 1.0000 |

On this dataset, larger hybrid candidate pools did not improve the measured metrics. The agent's default hybrid retrieval returns five chunks, so prefetch 5 is the measured baseline with the least candidate retrieval work. These scores describe this small labelled dataset only; they are not a general guarantee of retrieval quality.

### Answer-quality evaluation (Phase 2B)

The answer-quality runner exercises the actual RAG agent against the local Qdrant index and configured chat model:

```powershell
# Run a small smoke test first (3 model calls)
uv run python scripts/evaluate_answer_quality.py --limit 3

# Run the full answer-quality dataset (22 model calls)
uv run python scripts/evaluate_answer_quality.py
```

The dataset is `data/evaluation/answer_quality_dataset.json`. It contains 19 answerable questions and 3 questions expected to be outside the indexed knowledge base. The runner records each generated answer, retrieved chunk IDs, parsed source/page/chunk citations, whether citations refer to chunks retrieved during that answer, and a simple abstention-language check. It writes the detailed results to `data/evaluation/answer_quality_report.json`.

This script exercises the configured Groq chat model for each question. Agent tool-calling can require multiple model requests per question, so the run may consume API quota or incur charges according to the account's Groq plan. Start with `--limit 3` before running the full set. It does not upload, delete, or modify Qdrant points.

**Important evaluation limitation:** citation validity and abstention are automatic heuristics, not a semantic correctness judge. Review the generated answers against the source PDF before claiming answer accuracy, completeness, or groundedness. The report marks every case for manual review. The three unanswerable prompts cover live weather, private bank-account balance, and latest stock price. Requests requiring live external information or private account access are rejected before retrieval because this local RAG app has no live-data or financial-account integrations.

## Configuration

| Variable | Purpose | Default |
|---|---|---|
| `GROQ_API_KEY` | Groq chat authentication | unset |
| `GROQ_MODEL` | Chat model | `openai/gpt-oss-120b` |
| `EMBEDDING_MODEL` | Local dense embedding model | `BAAI/bge-small-en-v1.5` |
| `QDRANT_COLLECTION` | Qdrant collection | `astra-rag` |
| `QDRANT_LOCAL_PATH` | Local Qdrant data directory | `./qdrant_storage` |
| `HOST` | API bind address | `127.0.0.1` |
| `PORT` | API port | `8000` |

## Container deployment (local/private)

The Docker image packages both the React production build and the FastAPI API on the same origin. Copy `.env.example` to `.env` and configure a free-tier Groq key before starting.

```sh
docker compose up --build -d
```

Open http://127.0.0.1:8000. The Compose configuration binds only to loopback and uses a separate named volume for Qdrant. It does not import or overwrite an existing host Qdrant directory. Do not run `docker compose down -v` if you want to retain indexed documents.

For private remote hosting, set a strong unique `ASTRA_ACCESS_PASSWORD` in `.env` (username `astra`) and configure HTTPS before exposing the service. HTTP Basic authentication protects the UI and API, except the liveness endpoint. It is not a multi-user account system. Never expose the unauthenticated API directly to the internet. No paid hosting or API plan is required for local use; free-tier quotas still apply.

GitHub Actions runs the backend suite, production UI build, Chromium test and Docker smoke test. The container check uploads a sample PDF and searches it using local embeddings.

## Choosing a workflow

- **Local passage search** ranks up to three passages for the current question using dense and BM25 retrieval. It works without Groq and returns excerpts even if relevance is weak. The first upload creates the collection from the embedding dimension.
- **Groq** sends conversation and retrieved text to the configured provider for generation. Switching models clears the conversation after confirmation. Use only data you are permitted to share.
- **Inspect passage** looks up a chunk ID and filename in the current index and highlights page discrepancies. An existing passage alone cannot establish that a claim is supported.
- **Save last 20 exchanges** stores plain text in this browser profile. It is off by default. Uncheck to remove saved history or use Clear chat to reset the conversation. Avoid saving on shared machines.
- **PDF modes** use Docling by default. Set `ASTRA_PDF_MODE=text` for lightweight extraction of selectable text with PDFium. This mode skips OCR and complex layout analysis. Restart the server after changing settings.
- **Privacy** uses a single shared index. Keep it private. Everyone with instance access can read indexed passages. The API accepts alternating user and assistant text ending in a user message. System and tool messages are server-managed.

## License

MIT


### Inspect retrieved chunks before assigning relevance labels

Before treating a chunk as relevant or irrelevant, inspect its actual text. From the repository root, run:

```powershell
uv run python scripts/inspect_retrieval.py
```

This prints the top five hybrid-search results for each question in the evaluation dataset, including rank, chunk ID, source, page, score, and full chunk text. Use the question and displayed text to decide which chunk IDs genuinely answer it, then update `relevant_chunk_ids` in `data/evaluation/retrieval_dataset.json`. Do not label every result as irrelevant merely because it was not the first result.

## Live Windows verification

On Windows, Docling uses its PDFium backend so that the native docling-parse extension is optional. Docling still performs layout analysis and hybrid chunking. Leave ASTRA_PDF_MODE set to docling, configure GROQ_API_KEY privately and start the application. Select the configured Groq model and upload tests/e2e/sample.pdf. Ask for the launch code name with a citation. Check for Orchid and inspect page 1. Only use documents you can send to the provider.

Generated citations can vary. When exactly one passage was retrieved and its full reference is missing, the API labels that passage separately. This identifies retrieval provenance and does not establish that every generated claim follows from the passage.
