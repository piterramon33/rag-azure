"""Turn text into vectors.

Four interchangeable embedders, picked by EMBEDDING_PROVIDER:

    local         hashed character n-grams, pure Python, no download, no cost
    fastembed     a small semantic ONNX model on the CPU (pip install ".[semantic]")
    azure_openai  an Azure OpenAI embedding deployment
    openrouter    any OpenAI-compatible /embeddings endpoint

The local embedder is lexical, not semantic: it matches spelling variants
("calibrate" / "calibration") but knows nothing about synonyms. It exists so
the whole system runs and is testable without an account or a download.
fastembed is the free option that understands paraphrases.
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
    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed passages (chunks) for the index."""

    def embed_query(self, text: str) -> list[float]:
        """Embed a search query. Asymmetric models encode queries differently from passages."""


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

    def embed_query(self, text: str) -> list[float]:
        return self._one(text)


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

    def embed_query(self, text: str) -> list[float]:
        return self.embed([text])[0]


class FastEmbedEmbedder:
    """Semantic embeddings on the CPU with fastembed (ONNX runtime, no PyTorch).

    The default model, BAAI/bge-small-en-v1.5, has 384 dimensions and is downloaded
    once (about 70 MB) into FASTEMBED_CACHE_DIR or fastembed's default cache.
    BGE models are asymmetric: queries go through query_embed, chunks through passage_embed.
    """

    def __init__(self, model_name: str, cache_dir: str = "", model=None):
        if model is None:
            try:
                from fastembed import TextEmbedding
            except ImportError as exc:
                raise RuntimeError('EMBEDDING_PROVIDER=fastembed needs: pip install -e ".[semantic]"') from exc
            model = TextEmbedding(model_name=model_name, cache_dir=cache_dir or None)
        self._model = model

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[float(x) for x in v] for v in self._model.passage_embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        return [float(x) for x in next(iter(self._model.query_embed([text])))]


def make_embedder(settings: Settings) -> Embedder:
    provider = settings.embedding_provider
    if provider == "local":
        return LocalEmbedder()
    if provider == "fastembed":
        return FastEmbedEmbedder(settings.fastembed_model, settings.fastembed_cache_dir)
    from .llm import make_client

    if provider == "azure_openai":
        return OpenAIEmbedder(make_client(settings, provider), settings.azure_openai_embedding_deployment)
    return OpenAIEmbedder(make_client(settings, provider), settings.openrouter_embedding_model)
