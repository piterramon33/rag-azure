"""Ingest (load -> chunk -> embed -> index) and query (embed -> search -> answer with citations)."""
import hashlib
import re
import tempfile
import time
from dataclasses import dataclass, field

from .chunk import chunk
from .config import IDK, Settings
from .embeddings import Embedder, make_embedder
from .index import Hit, SearchIndex, make_index
from .llm import Answerer, make_answerer
from .load import list_files, load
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


@dataclass
class IngestReport:
    chunks: int  # chunks in the index afterwards
    added: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    unchanged: int = 0
    no_text: list[str] = field(default_factory=list)  # nothing to index, e.g. a scanned PDF
    rebuilt: bool = False  # True when the whole index was rebuilt instead of patched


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

    def ingest(self, folder: str | None = None, full: bool = False) -> IngestReport:
        """Bring the index in line with a folder, or with the blob container if one is configured.

        Only files whose content changed are chunked and embedded again; files that are gone
        are removed. full=True rebuilds everything, which also happens on its own when the
        chunking or embedding settings changed since the index was built.
        """
        s = self.settings
        if folder is None and s.docs_storage_account_url:
            from .blob import download_container

            with tempfile.TemporaryDirectory() as tmp:
                download_container(s.docs_storage_account_url, s.docs_container, tmp)
                return self._ingest_folder(tmp, full)
        return self._ingest_folder(folder or s.docs_dir, full)

    def index_signature(self) -> str:
        """Changes whenever a setting that shapes the stored chunks or vectors changes."""
        s = self.settings
        model = {
            "local": "hash-v1",
            "fastembed": s.fastembed_model,
            "azure_openai": s.azure_openai_embedding_deployment,
            "openrouter": s.openrouter_embedding_model,
        }[s.embedding_provider]
        raw = f"{s.chunk_size}|{s.chunk_overlap}|{s.embedding_provider}|{model}"
        return hashlib.sha256(raw.encode()).hexdigest()[:12]

    def _ingest_folder(self, folder: str, full: bool) -> IngestReport:
        s = self.settings
        sig = self.index_signature()
        # Files are identified by name, so same-named files in different subfolders share a digest.
        digests = {}
        for p in list_files(folder):
            digests.setdefault(p.name, hashlib.sha256()).update(hashlib.sha256(p.read_bytes()).digest())
        if not digests:
            raise ValueError(f"no .pdf, .md or .txt content found in {folder}")
        current = {name: f"{sig}:{h.hexdigest()[:16]}" for name, h in digests.items()}
        stored = {} if full else self.index.fingerprints()
        marks = [fp for fp in stored.values() if fp]
        if not marks or any(not fp.startswith(f"{sig}:") for fp in marks):
            chunks = chunk(load(folder), s.chunk_size, s.chunk_overlap)
            if not chunks:
                raise ValueError(f"no .pdf, .md or .txt content found in {folder}")
            vecs = self.embedder.embed([c.text for c in chunks])
            self.index.reset(len(vecs[0]))
            self.index.add(chunks, vecs, current)
            with_text = {c.source for c in chunks}
            return IngestReport(
                self.index.count(), added=sorted(with_text), no_text=sorted(set(current) - with_text), rebuilt=True
            )

        removed = sorted(set(stored) - set(current))
        changed = {name for name, fp in current.items() if stored.get(name) != fp}
        chunks = chunk(load(folder, only=changed), s.chunk_size, s.chunk_overlap) if changed else []
        # Embed before deleting anything: if the embedding call fails, the old chunks stay.
        vecs = self.embedder.embed([c.text for c in chunks]) if chunks else []
        with_text = {c.source for c in chunks}
        updated = sorted(changed & set(stored))
        if removed or updated:
            self.index.delete_sources(removed + updated)
        if chunks:
            self.index.add(chunks, vecs, current)
        return IngestReport(
            self.index.count(),
            added=sorted(with_text - set(stored)),
            updated=updated,
            removed=removed,
            unchanged=len(current) - len(changed),
            no_text=sorted(changed - with_text),
        )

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
