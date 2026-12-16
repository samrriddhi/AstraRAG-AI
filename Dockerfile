FROM node:22-bookworm-slim AS frontend
WORKDIR /ui
COPY rag-ui/package.json rag-ui/package-lock.json ./
RUN npm ci
COPY rag-ui/ ./
RUN npm run build

FROM ghcr.io/astral-sh/uv:python3.13-bookworm-slim AS builder

ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy
ENV UV_PYTHON_DOWNLOADS=0

RUN apt-get update && apt-get install curl build-essential -y

RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y

ENV PATH="/root/.cargo/bin:${PATH}"

WORKDIR /app

RUN --mount=type=cache,target=/root/.cache/uv \
  --mount=type=bind,source=uv.lock,target=uv.lock \
  --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
  uv sync --frozen --no-install-project --no-dev

RUN touch README.md

COPY pyproject.toml uv.lock ./
COPY src ./src

RUN --mount=type=cache,target=/root/.cache/uv \
  uv sync --frozen --no-dev

FROM python:3.13-slim-bookworm

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*

# Create the runtime user before assigning ownership of the application files.
RUN useradd --create-home --uid 10001 app

WORKDIR /app
COPY --from=builder --chown=app:app /app /app

ENV PATH="/app/.venv/bin:$PATH" HOST="0.0.0.0"

# Local Qdrant storage is written under /app by default; keep it writable.
RUN mkdir -p /app/qdrant_storage && chown -R app:app /app/qdrant_storage

COPY --from=frontend --chown=app:app /ui/dist /app/frontend
ENV ASTRA_FRONTEND_DIR=/app/frontend

USER app

CMD ["api"]
