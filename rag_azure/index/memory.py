"""Free in-memory index: cosine vector search, BM25 keyword search, and RRF hybrid.

It mirrors what Azure AI Search does for a hybrid query: run the keyword and
the vector query separately, then merge the two rankings with Reciprocal Rank
Fusion (score = sum of 1 / (60 + rank)). A vector weight multiplies the vector
side's term. Azure applies its `weight` inside its own fusion, so weighted
results are close to the service's, not identical. Brute force, pure Python:
fine for thousands of chunks, not for millions.
"""
import json
import math
from collections import Counter
from pathlib import Path

from ..chunk import Chunk
from ..embeddings import tokenize
from .base import Hit, check_mode

RRF_K = 60
BM25_K1 = 1.2
BM25_B = 0.75
CANDIDATES = 50  # how deep each ranking goes before fusion


class MemoryIndex:
    def __init__(self, path: str | None = None):
        self._path = Path(path) if path else None
        self._dim = 0
        self._chunks: list[Chunk] = []
        self._vecs: list[list[float]] = []
        self._fps: list[str | None] = []
        self._tf: list[Counter] = []
        self._df: Counter = Counter()
        self._total_len = 0
        if self._path and self._path.exists():
            self._load()

    # -- storage ---------------------------------------------------------

    def reset(self, dim: int) -> None:
        self._dim = dim
        self._chunks, self._vecs, self._tf, self._fps = [], [], [], []
        self._df = Counter()
        self._total_len = 0
        self._save()

    def add(self, chunks: list[Chunk], vecs: list[list[float]], fingerprints: dict[str, str] | None = None) -> None:
        if len(chunks) != len(vecs):
            raise ValueError("chunks and vecs must have the same length")
        for c, v in zip(chunks, vecs):
            if len(v) != self._dim:
                raise ValueError(f"expected vectors of dimension {self._dim}, got {len(v)}")
            self._index_one(c, v, (fingerprints or {}).get(c.source))
        self._save()

    def fingerprints(self) -> dict[str, str]:
        return {c.source: fp or "" for c, fp in zip(self._chunks, self._fps)}

    def delete_sources(self, sources: list[str]) -> None:
        drop = set(sources)
        kept = [(c, v, fp) for c, v, fp in zip(self._chunks, self._vecs, self._fps) if c.source not in drop]
        self._chunks, self._vecs, self._tf, self._fps = [], [], [], []
        self._df = Counter()
        self._total_len = 0
        for c, v, fp in kept:
            self._index_one(c, v, fp)
        self._save()

    def count(self) -> int:
        return len(self._chunks)

    def _index_one(self, c: Chunk, v: list[float], fingerprint: str | None = None) -> None:
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        tf = Counter(tokenize(c.text))
        self._chunks.append(c)
        self._vecs.append([x / norm for x in v])
        self._tf.append(tf)
        self._fps.append(fingerprint)
        self._df.update(tf.keys())
        self._total_len += sum(tf.values())

    def _save(self) -> None:
        if not self._path:
            return
        self._path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "dim": self._dim,
            "chunks": [
                {"text": c.text, "source": c.source, "page": c.page, "n": c.n, "vec": v, "fingerprint": fp}
                for c, v, fp in zip(self._chunks, self._vecs, self._fps)
            ],
        }
        self._path.write_text(json.dumps(data), encoding="utf-8")

    def _load(self) -> None:
        data = json.loads(self._path.read_text(encoding="utf-8"))
        self._dim = data["dim"]
        for row in data["chunks"]:
            chunk = Chunk(row["text"], row["source"], row["page"], row["n"])
            self._index_one(chunk, row["vec"], row.get("fingerprint"))

    # -- ranking ---------------------------------------------------------

    def _vector_rank(self, vec: list[float]) -> list[tuple[int, float]]:
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        scored = [(i, sum(a * b for a, b in zip(vec, v)) / norm) for i, v in enumerate(self._vecs)]
        return sorted(scored, key=lambda s: (-s[1], s[0]))

    def _keyword_rank(self, text: str) -> list[tuple[int, float]]:
        n = len(self._chunks)
        avg_len = self._total_len / n
        scores: dict[int, float] = {}
        for term in set(tokenize(text)):
            df = self._df.get(term, 0)
            if not df:
                continue
            idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
            for i, tf in enumerate(self._tf):
                f = tf.get(term, 0)
                if f:
                    length = sum(tf.values())
                    denom = f + BM25_K1 * (1 - BM25_B + BM25_B * length / avg_len)
                    scores[i] = scores.get(i, 0.0) + idf * f * (BM25_K1 + 1) / denom
        return sorted(scores.items(), key=lambda s: (-s[1], s[0]))

    def search(
        self, text: str, vec: list[float], k: int = 5, mode: str = "hybrid", vector_weight: float = 1.0
    ) -> list[Hit]:
        check_mode(mode)
        if not self._chunks:
            return []
        if mode == "vector":
            ranked = self._vector_rank(vec)
        elif mode == "keyword":
            ranked = self._keyword_rank(text)
        else:
            depth = max(CANDIDATES, k)
            fused: dict[int, float] = {}
            rankings = ((vector_weight, self._vector_rank(vec)[:depth]), (1.0, self._keyword_rank(text)[:depth]))
            for weight, ranking in rankings:
                for rank, (i, _) in enumerate(ranking, start=1):
                    fused[i] = fused.get(i, 0.0) + weight / (RRF_K + rank)
            ranked = sorted(fused.items(), key=lambda s: (-s[1], s[0]))
        return [Hit(self._chunks[i], score) for i, score in ranked[:k]]
