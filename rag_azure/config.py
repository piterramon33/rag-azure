"""Settings, read from the environment (a .env file is loaded if present).

Two independent switches decide where things run:

    MODEL_PROVIDER   local | azure_openai | openrouter   (chat model)
    SEARCH_BACKEND   memory | azure_search               (index)

EMBEDDING_PROVIDER defaults to MODEL_PROVIDER but can be set on its own,
e.g. OpenRouter for chat with local embeddings. It also accepts `fastembed`:
a small semantic model that runs on the CPU, free, after a one-time download.
"""
import os
from dataclasses import dataclass, field

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # python-dotenv is optional at runtime
    pass

PROVIDERS = ("local", "azure_openai", "openrouter")
EMBEDDING_PROVIDERS = (*PROVIDERS, "fastembed")
BACKENDS = ("memory", "azure_search")
RERANKERS = ("none", "fastembed")
IDK = "I don't know"


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


@dataclass(frozen=True)
class Settings:
    model_provider: str = field(default_factory=lambda: _env("MODEL_PROVIDER", "local").lower())
    embedding_provider: str = field(
        default_factory=lambda: (_env("EMBEDDING_PROVIDER") or _env("MODEL_PROVIDER", "local")).lower()
    )
    search_backend: str = field(default_factory=lambda: _env("SEARCH_BACKEND", "memory").lower())

    # Azure OpenAI
    azure_openai_endpoint: str = field(default_factory=lambda: _env("AZURE_OPENAI_ENDPOINT"))
    azure_openai_api_key: str = field(default_factory=lambda: _env("AZURE_OPENAI_API_KEY"))
    azure_openai_api_version: str = field(default_factory=lambda: _env("AZURE_OPENAI_API_VERSION", "2024-10-21"))
    azure_openai_chat_deployment: str = field(
        default_factory=lambda: _env("AZURE_OPENAI_CHAT_DEPLOYMENT", "gpt-4o-mini")
    )
    azure_openai_embedding_deployment: str = field(
        default_factory=lambda: _env("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "text-embedding-3-small")
    )

    # OpenRouter (any OpenAI-compatible endpoint works)
    openrouter_base_url: str = field(default_factory=lambda: _env("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"))
    openrouter_api_key: str = field(default_factory=lambda: _env("OPENROUTER_API_KEY"))
    openrouter_chat_model: str = field(default_factory=lambda: _env("OPENROUTER_CHAT_MODEL", "openai/gpt-4o-mini"))
    openrouter_embedding_model: str = field(
        default_factory=lambda: _env("OPENROUTER_EMBEDDING_MODEL", "openai/text-embedding-3-small")
    )

    # fastembed (EMBEDDING_PROVIDER=fastembed): ONNX model, downloaded once
    fastembed_model: str = field(default_factory=lambda: _env("FASTEMBED_MODEL", "BAAI/bge-small-en-v1.5"))
    fastembed_cache_dir: str = field(default_factory=lambda: _env("FASTEMBED_CACHE_DIR"))

    # Optional cross-encoder pass over the retrieved passages (see rerank.py)
    reranker: str = field(default_factory=lambda: _env("RERANKER", "none").lower())
    reranker_model: str = field(default_factory=lambda: _env("RERANKER_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2"))
    # A folder that already holds the model (onnx/model.onnx plus tokenizer files), to skip the download.
    reranker_model_path: str = field(default_factory=lambda: _env("RERANKER_MODEL_PATH"))
    rerank_candidates: int = field(default_factory=lambda: int(_env("RERANK_CANDIDATES", "20")))

    # Azure AI Search
    azure_search_endpoint: str = field(default_factory=lambda: _env("AZURE_SEARCH_ENDPOINT"))
    azure_search_api_key: str = field(default_factory=lambda: _env("AZURE_SEARCH_API_KEY"))
    azure_search_index: str = field(default_factory=lambda: _env("AZURE_SEARCH_INDEX", "rag-chunks"))

    # In-memory index (persisted as one JSON file so the CLI and the API share it)
    index_path: str = field(default_factory=lambda: _env("INDEX_PATH", ".index/index.json"))

    # Documents: a local folder, or a blob container when DOCS_STORAGE_ACCOUNT_URL is set
    docs_dir: str = field(default_factory=lambda: _env("DOCS_DIR", "sample_docs"))
    docs_storage_account_url: str = field(default_factory=lambda: _env("DOCS_STORAGE_ACCOUNT_URL"))
    docs_container: str = field(default_factory=lambda: _env("DOCS_CONTAINER", "docs"))

    chunk_size: int = field(default_factory=lambda: int(_env("CHUNK_SIZE", "160")))
    chunk_overlap: int = field(default_factory=lambda: int(_env("CHUNK_OVERLAP", "30")))
    top_k: int = field(default_factory=lambda: int(_env("TOP_K", "5")))
    search_mode: str = field(default_factory=lambda: _env("SEARCH_MODE", "hybrid").lower())
    # How much the vector ranking counts against BM25 when hybrid results are fused.
    # 1 treats them as equals; a semantic embedder earns more (see the evaluation).
    hybrid_vector_weight: float = field(default_factory=lambda: float(_env("HYBRID_VECTOR_WEIGHT", "1.0")))

    # If set, POST /ingest requires the header "X-Admin-Key: <value>".
    admin_api_key: str = field(default_factory=lambda: _env("ADMIN_API_KEY"))

    # If set, POST /query requires the header "X-API-Key: <value>".
    query_api_key: str = field(default_factory=lambda: _env("QUERY_API_KEY"))
    # Global cap on POST /query, across all callers. 0 disables it.
    query_rate_limit_per_minute: int = field(
        default_factory=lambda: int(_env("QUERY_RATE_LIMIT_PER_MINUTE", "60"))
    )

    def __post_init__(self) -> None:
        if self.model_provider not in PROVIDERS:
            raise ValueError(f"MODEL_PROVIDER must be one of {PROVIDERS}, got {self.model_provider!r}")
        if self.embedding_provider not in EMBEDDING_PROVIDERS:
            raise ValueError(
                f"EMBEDDING_PROVIDER must be one of {EMBEDDING_PROVIDERS}, got {self.embedding_provider!r}"
            )
        if self.query_rate_limit_per_minute < 0:
            raise ValueError("QUERY_RATE_LIMIT_PER_MINUTE must be 0 (disabled) or positive")
        if not self.hybrid_vector_weight > 0:
            raise ValueError("HYBRID_VECTOR_WEIGHT must be a number greater than 0")
        if self.reranker not in RERANKERS:
            raise ValueError(f"RERANKER must be one of {RERANKERS}, got {self.reranker!r}")
        if self.rerank_candidates < 1:
            raise ValueError("RERANK_CANDIDATES must be at least 1")
        if self.search_backend not in BACKENDS:
            raise ValueError(f"SEARCH_BACKEND must be one of {BACKENDS}, got {self.search_backend!r}")
