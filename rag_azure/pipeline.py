"""Ingest (load -> chunk -> embed -> index) and query (embed -> search -> answer with citations)."""
import re
import tempfile
import time
from dataclasses import dataclass, field

from .chunk import chunk
from .config import IDK, Settings
from .embeddings import Embedder, make_embedder
from .index import Hit, SearchIndex, make_index
from .llm import Answerer, make_answerer
from .load import load
from .rerank import Reranker, make_reranker


@dataclass
class Citation:
    n: int  # the [n] used in the answer
    source: str
    page: int | None
    chunk_id: str
    score: float
    text: str


@dataclass
class Answer:
    text: str
    citations: list[Citation] = field(default_factory=list)
    hits: list[Hit] = field(default_factory=list)
    mode: str = "hybrid"
    latency_ms: float = 0.0

    @property
    def refused(self) -> bool:
        return self.text.strip().lower().startswith(IDK.lower())

    @property
    def grounded(self) -> bool:
        """True if it refuses, or cites at least one passage and only passages it was given."""
        if self.refused:
            return True
        cited = {int(n) for n in re.findall(r"\[(\d+)\]", self.text)}
        return bool(cited) and cited <= set(range(1, len(self.hits) + 1))


class RagPipeline:
    def __init__(
        self,
        settings: Settings | None = None,
        index: SearchIndex | None = None,
        embedder: Embedder | None = None,
        answerer: Answerer | None = None,
        reranker: Reranker | None = None,
    ):
        self.settings = settings or Settings()
        self.index = index or make_index(self.settings)
        self.embedder = embedder or make_embedder(self.settings)
        self._answerer = answerer
        self.reranker = reranker if reranker is not None else make_reranker(self.settings)

    @property
    def answerer(self) -> Answerer:
        # Built on first use so ingestion never needs chat-model credentials.
        if self._answerer is None:
            self._answerer = make_answerer(self.settings)
        return self._answerer

    def ingest(self, folder: str | None = None) -> int:
        """Rebuild the index from a folder, or from the blob container if one is configured."""
        s = self.settings
        if folder is None and s.docs_storage_account_url:
            from .blob import download_container

            with tempfile.TemporaryDirectory() as tmp:
                download_container(s.docs_storage_account_url, s.docs_container, tmp)
                return self._ingest_folder(tmp)
        return self._ingest_folder(folder or s.docs_dir)

    def _ingest_folder(self, folder: str) -> int:
        s = self.settings
        chunks = chunk(load(folder), s.chunk_size, s.chunk_overlap)
        if not chunks:
            raise ValueError(f"no .pdf, .md or .txt content found in {folder}")
        vecs = self.embedder.embed([c.text for c in chunks])
        self.index.reset(len(vecs[0]))
        self.index.add(chunks, vecs)
        return len(chunks)

    def retrieve(self, question: str, mode: str | None = None, top_k: int | None = None) -> list[Hit]:
        mode = mode or self.settings.search_mode
        # A keyword query needs no vector, so skip the (possibly paid) embedding call.
        vec = [] if mode == "keyword" else self.embedder.embed_query(question)
        k = top_k or self.settings.top_k
        # With a reranker, fetch a wider pool and let it pick the final k.
        depth = max(k, self.settings.rerank_candidates) if self.reranker else k
        hits = self.index.search(question, vec, k=depth, mode=mode, vector_weight=self.settings.hybrid_vector_weight)
        return self.reranker.rerank(question, hits, k) if self.reranker else hits

    def query(self, question: str, mode: str | None = None, top_k: int | None = None) -> Answer:
        mode = mode or self.settings.search_mode
        start = time.perf_counter()
        hits = self.retrieve(question, mode, top_k)
        text = self.answerer.answer(question, hits) if hits else IDK
        answer = Answer(text, hits=hits, mode=mode)
        if not answer.refused:
            cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", text)})
            answer.citations = [
                Citation(n, h.chunk.source, h.chunk.page, h.chunk.id, h.score, h.chunk.text)
                for n in cited
                if 1 <= n <= len(hits)
                for h in [hits[n - 1]]
            ]
        answer.latency_ms = (time.perf_counter() - start) * 1000
        return answer
