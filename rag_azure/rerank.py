"""Optional second pass over the retrieved passages with a cross-encoder.

Retrieval scores each passage on its own (a vector or BM25 match). A cross-encoder
reads the question and the passage together, which is slower but much better at
telling "mentions the same words" from "answers the question". So the pipeline
fetches RERANK_CANDIDATES passages and keeps the top_k the reranker prefers.

    RERANKER=none       (default) keep the retrieval order
    RERANKER=fastembed  Xenova/ms-marco-MiniLM-L-6-v2 on the CPU, about 90 MB, downloaded once
"""
from typing import Protocol

from .config import Settings
from .index import Hit


class Reranker(Protocol):
    def rerank(self, question: str, hits: list[Hit], k: int) -> list[Hit]: ...


class FastEmbedReranker:
    """Cross-encoder reranking with fastembed's TextCrossEncoder (ONNX runtime, no PyTorch)."""

    def __init__(self, model_name: str, cache_dir: str = "", model_path: str = "", model=None):
        if model is None:
            try:
                from fastembed.rerank.cross_encoder import TextCrossEncoder
            except ImportError as exc:
                raise RuntimeError('RERANKER=fastembed needs: pip install -e ".[semantic]"') from exc
            model = TextCrossEncoder(
                model_name=model_name, cache_dir=cache_dir or None, specific_model_path=model_path or None
            )
        self._model = model

    def rerank(self, question: str, hits: list[Hit], k: int) -> list[Hit]:
        if not hits:
            return []
        scores = [float(s) for s in self._model.rerank(question, [h.chunk.text for h in hits])]
        # Stable: equal scores keep the retrieval order.
        order = sorted(range(len(hits)), key=lambda i: (-scores[i], i))
        return [Hit(hits[i].chunk, scores[i]) for i in order[:k]]


def make_reranker(settings: Settings) -> Reranker | None:
    if settings.reranker == "fastembed":
        return FastEmbedReranker(settings.reranker_model, settings.fastembed_cache_dir, settings.reranker_model_path)
    return None
