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

    def add(self, chunks: list[Chunk], vecs: list[list[float]]) -> None: ...

    def count(self) -> int: ...

    def search(self, text: str, vec: list[float], k: int = 5, mode: str = "hybrid") -> list[Hit]: ...


def check_mode(mode: str) -> str:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    return mode
