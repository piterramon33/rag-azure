FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    INDEX_PATH=/tmp/index/index.json

WORKDIR /app

COPY pyproject.toml README.md ./
COPY rag_azure ./rag_azure
RUN pip install ".[azure]"

# Lets the image answer out of the box in local mode (POST /ingest, then /query).
COPY sample_docs ./sample_docs

RUN useradd --create-home --uid 10001 app
USER app

EXPOSE 8000
CMD ["uvicorn", "rag_azure.api:app", "--host", "0.0.0.0", "--port", "8000"]
