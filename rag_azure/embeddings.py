"""Turn text into vectors.

Three interchangeable embedders, picked by EMBEDDING_PROVIDER:

    local         hashed character n-grams, pure Python, no download, no cost
    azure_openai  an Azure OpenAI embedding deployment
    openrouter    any OpenAI-compatible /embeddings endpoint

The local embedder is lexical, not semantic: it matches spelling variants
("calibrate" / "calibration") but knows nothing about synonyms. It exists so
the whole system runs and is testable without an account.
"""
import math
import re
import zlib
from typing import Protocol

from .config import Settings

STOP = set(
    "a an the of to in on at for and or is are was were be been do does did what which who "
    "when where how why it its this that with as by from can should must i you we they".split()
)

LOCAL_DIM = 1024
BATCH = 64


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _features(word: str) -> list[tuple[str, float]]:
    """The word itself plus its character 3- and 4-grams (with boundary markers)."""
    feats = [("w:" + word, 1.0)]
    padded = f"<{word}>"
    for size in (3, 4):
        for i in range(len(padded) - size + 1):
            feats.append((f"{size}:" + padded[i : i + size], 0.35))
    return feats


class LocalEmbedder:
    """Signed feature hashing over words and character n-grams, L2-normalised."""

    def __init__(self, dim: int = LOCAL_DIM):
        self.dim = dim

    def _one(self, text: str) -> list[float]:
        counts: dict[int, float] = {}
        for word in tokenize(text):
            if word in STOP:
                continue
            for feat, weight in _features(word):
                h = zlib.crc32(feat.encode())
                sign = 1.0 if (h >> 31) & 1 else -1.0
                slot = h % self.dim
                counts[slot] = counts.get(slot, 0.0) + sign * weight
        vec = [0.0] * self.dim
        for slot, value in counts.items():
            # Sub-linear term frequency so a repeated word does not dominate the chunk.
            vec[slot] = math.copysign(math.log1p(abs(value)), value)
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._one(t) for t in texts]


class OpenAIEmbedder:
    """Works for Azure OpenAI and OpenRouter: both expose the OpenAI embeddings API."""

    def __init__(self, client, model: str):
        self._client = client
        self._model = model

    def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), BATCH):
            resp = self._client.embeddings.create(model=self._model, input=texts[i : i + BATCH])
            out.extend(item.embedding for item in sorted(resp.data, key=lambda d: d.index))
        return out


def make_embedder(settings: Settings) -> Embedder:
    provider = settings.embedding_provider
    if provider == "local":
        return LocalEmbedder()
    from .llm import make_client

    if provider == "azure_openai":
        return OpenAIEmbedder(make_client(settings, provider), settings.azure_openai_embedding_deployment)
    return OpenAIEmbedder(make_client(settings, provider), settings.openrouter_embedding_model)
