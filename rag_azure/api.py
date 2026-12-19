"""FastAPI app.

    uvicorn rag_azure.api:app --reload

    GET  /         a one-page web UI over /query (rag_azure/web)
    GET  /health   liveness + which providers are active
    POST /query    {"question": "...", "mode": "hybrid", "top_k": 5}
                   header X-API-Key when QUERY_API_KEY is set; global rate limit
    POST /ingest   sync the index with DOCS_DIR or the blob container (?full=true rebuilds it)
                   header X-Admin-Key when ADMIN_API_KEY is set
"""
import hmac
from functools import lru_cache
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import __version__
from .config import Settings
from .pipeline import RagPipeline
from .ratelimit import SlidingWindowLimiter

app = FastAPI(title="rag-azure", version=__version__)

WEB_DIR = Path(__file__).parent / "web"
# The page loads only its own script and stylesheet and talks only to this origin.
UI_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
        "img-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
    ),
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
}
app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")


@lru_cache(maxsize=1)
def get_pipeline() -> RagPipeline:
    return RagPipeline()


@lru_cache(maxsize=1)
def get_query_limiter() -> SlidingWindowLimiter:
    return SlidingWindowLimiter(Settings().query_rate_limit_per_minute)


def _key_matches(given: str | None, expected: str) -> bool:
    return hmac.compare_digest((given or "").encode(), expected.encode())


def require_query_access(
    pipeline: RagPipeline = Depends(get_pipeline),
    limiter: SlidingWindowLimiter = Depends(get_query_limiter),
    x_api_key: str | None = Header(default=None),
) -> None:
    """Key first, then the rate limit, so unauthenticated calls never use up the budget."""
    s = pipeline.settings
    if s.query_api_key:
        if not _key_matches(x_api_key, s.query_api_key):
            raise HTTPException(status_code=401, detail="missing or wrong X-API-Key header")
    elif s.search_backend != "memory":
        # A deployed API answers with paid models: never leave it open by accident.
        raise HTTPException(status_code=403, detail="set QUERY_API_KEY to enable /query on this backend")
    retry_after = limiter.acquire()
    if retry_after:
        raise HTTPException(
            status_code=429,
            detail=f"rate limit of {limiter.limit} queries per minute reached",
            headers={"Retry-After": str(retry_after)},
        )


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    mode: Literal["hybrid", "vector", "keyword"] | None = None
    top_k: int | None = Field(default=None, ge=1, le=20)


class CitationOut(BaseModel):
    n: int
    source: str
    page: int | None
    chunk_id: str
    score: float
    text: str


class QueryResponse(BaseModel):
    answer: str
    citations: list[CitationOut]
    grounded: bool
    mode: str
    latency_ms: float


class IngestResponse(BaseModel):
    chunks: int  # in the index afterwards
    added: list[str]
    updated: list[str]
    removed: list[str]
    unchanged: int
    no_text: list[str]  # files with nothing to index, e.g. a scanned PDF
    rebuilt: bool


@app.get("/", include_in_schema=False)
def ui() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html", headers=UI_HEADERS)


@app.get("/health")
def health(pipeline: RagPipeline = Depends(get_pipeline)) -> dict:
    s = pipeline.settings
    return {
        "status": "ok",
        "model_provider": s.model_provider,
        "embedding_provider": s.embedding_provider,
        "search_backend": s.search_backend,
        "reranker": s.reranker,
    }


@app.post("/query", response_model=QueryResponse, dependencies=[Depends(require_query_access)])
def query(req: QueryRequest, pipeline: RagPipeline = Depends(get_pipeline)) -> QueryResponse:
    answer = pipeline.query(req.question, mode=req.mode, top_k=req.top_k)
    return QueryResponse(
        answer=answer.text,
        citations=[CitationOut(**vars(c)) for c in answer.citations],
        grounded=answer.grounded,
        mode=answer.mode,
        latency_ms=round(answer.latency_ms, 2),
    )


@app.post("/ingest", response_model=IngestResponse)
def ingest(
    full: bool = False,
    pipeline: RagPipeline = Depends(get_pipeline),
    x_admin_key: str | None = Header(default=None),
) -> IngestResponse:
    s = pipeline.settings
    if s.admin_api_key:
        if not _key_matches(x_admin_key, s.admin_api_key):
            raise HTTPException(status_code=401, detail="missing or wrong X-Admin-Key header")
    elif s.search_backend != "memory":
        # Never leave a cloud index rebuildable by anyone who finds the URL.
        raise HTTPException(status_code=403, detail="set ADMIN_API_KEY to enable /ingest on this backend")
    try:
        return IngestResponse(**vars(pipeline.ingest(full=full)))
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
