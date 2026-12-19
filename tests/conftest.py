"""Every test runs in local mode: no network, no credentials, no cost."""
from pathlib import Path

import pytest

from rag_azure.config import Settings
from rag_azure.index.memory import MemoryIndex
from rag_azure.pipeline import RagPipeline

ROOT = Path(__file__).resolve().parent.parent
SAMPLE_DOCS = ROOT / "sample_docs"

_PROVIDER_VARS = (
    "MODEL_PROVIDER EMBEDDING_PROVIDER SEARCH_BACKEND SEARCH_MODE ADMIN_API_KEY DOCS_STORAGE_ACCOUNT_URL "
    "AZURE_OPENAI_ENDPOINT AZURE_OPENAI_API_KEY OPENROUTER_API_KEY AZURE_SEARCH_ENDPOINT AZURE_SEARCH_API_KEY "
    "CHUNK_SIZE CHUNK_OVERLAP TOP_K DOCS_DIR QUERY_API_KEY QUERY_RATE_LIMIT_PER_MINUTE HYBRID_VECTOR_WEIGHT "
    "RERANKER RERANKER_MODEL RERANKER_MODEL_PATH RERANK_CANDIDATES"
).split()


@pytest.fixture(autouse=True)
def local_env(monkeypatch, tmp_path):
    for name in _PROVIDER_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("INDEX_PATH", str(tmp_path / "index.json"))
    monkeypatch.setenv("DOCS_DIR", str(SAMPLE_DOCS))
    # The limiter is cached for the life of the app; start every test with a fresh one.
    from rag_azure.api import get_query_limiter

    get_query_limiter.cache_clear()
    yield
    get_query_limiter.cache_clear()


@pytest.fixture
def pipeline() -> RagPipeline:
    p = RagPipeline(Settings(), index=MemoryIndex(path=None))
    p.ingest(str(SAMPLE_DOCS))
    return p
