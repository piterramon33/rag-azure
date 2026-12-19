"""The contract both index backends implement."""
from dataclasses import dataclass
from typing import Protocol

from ..chunk import Chunk

MODES = ("vector", "hybrid", "keyword")


@dataclass
class Hit:
    chunk: Chunk
    score: float  # backend-specific: cosine, BM25 or RRF. Only the order is comparable.


class SearchIndex(Protocol):
    def reset(self, dim: int) -> None:
        """Drop everything and get ready for vectors of this dimension."""

    def add(self, chunks: list[Chunk], vecs: list[list[float]], fingerprints: dict[str, str] | None = None) -> None:
        """fingerprints maps a source file name to the fingerprint stored with its chunks."""

    def fingerprints(self) -> dict[str, str]:
        """Source file name -> stored fingerprint, "" for a file whose upload never finished.

        Empty when the index is missing or predates fingerprints.
        """

    def delete_sources(self, sources: list[str]) -> None:
        """Remove every chunk of these source files."""

    def count(self) -> int: ...

    def search(
        self, text: str, vec: list[float], k: int = 5, mode: str = "hybrid", vector_weight: float = 1.0
    ) -> list[Hit]:
        """vector_weight scales the vector ranking when hybrid results are fused; other modes ignore it."""


def check_mode(mode: str) -> str:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    return mode
