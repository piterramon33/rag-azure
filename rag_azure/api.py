"""FastAPI app.

    uvicorn rag_azure.api:app --reload

    GET  /health   liveness + which providers are active
    POST /query    {"question": "...", "mode": "hybrid", "top_k": 5}
    POST /ingest   rebuild the index from DOCS_DIR or the blob container
"""
import hmac
from functools import lru_cache
from typing import Literal

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from . import __version__
from .pipeline import RagPipeline

app = FastAPI(title="rag-azure", version=__version__)


@lru_cache(maxsize=1)
def get_pipeline() -> RagPipeline:
    return RagPipeline()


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
    chunks: int


@app.get("/health")
def health(pipeline: RagPipeline = Depends(get_pipeline)) -> dict:
    s = pipeline.settings
    return {
        "status": "ok",
        "model_provider": s.model_provider,
        "embedding_provider": s.embedding_provider,
        "search_backend": s.search_backend,
    }


@app.post("/query", response_model=QueryResponse)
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
    pipeline: RagPipeline = Depends(get_pipeline),
    x_admin_key: str | None = Header(default=None),
) -> IngestResponse:
    s = pipeline.settings
    if s.admin_api_key:
        if not hmac.compare_digest((x_admin_key or "").encode(), s.admin_api_key.encode()):
            raise HTTPException(status_code=401, detail="missing or wrong X-Admin-Key header")
    elif s.search_backend != "memory":
        # Never leave a cloud index rebuildable by anyone who finds the URL.
        raise HTTPException(status_code=403, detail="set ADMIN_API_KEY to enable /ingest on this backend")
    try:
        return IngestResponse(chunks=pipeline.ingest())
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
