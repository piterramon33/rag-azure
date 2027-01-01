# Public demo of rag-azure on Hugging Face Spaces (Docker SDK).
# Local mode only: local embeddings and the extractive answerer, no API keys and no Azure.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MODEL_PROVIDER=local \
    EMBEDDING_PROVIDER=fastembed \
    SEARCH_BACKEND=memory \
    FASTEMBED_CACHE_DIR=/app/models \
    INDEX_PATH=/app/index/index.json \
    DOCS_DIR=/app/sample_docs \
    QUERY_RATE_LIMIT_PER_MINUTE=20

WORKDIR /app

COPY pyproject.toml README.md ./
COPY rag_azure ./rag_azure
RUN pip install ".[semantic]"

COPY sample_docs ./sample_docs

# Build the index into the image: the embedding model is downloaded once here,
# and the Space answers on its first request.
RUN python -m rag_azure.ingest /app/sample_docs --full

RUN useradd --create-home --uid 1000 app && chown -R app /app
USER app

EXPOSE 7860
# A random admin key per start keeps POST /ingest closed to visitors.
CMD ["sh", "-c", "ADMIN_API_KEY=$(python -c 'import secrets; print(secrets.token_hex(24))') exec uvicorn rag_azure.api:app --host 0.0.0.0 --port 7860"]
