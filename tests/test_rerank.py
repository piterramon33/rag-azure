import os

import pytest

from rag_azure.chunk import Chunk
from rag_azure.config import Settings
from rag_azure.index import Hit
from rag_azure.pipeline import RagPipeline
from rag_azure.rerank import FastEmbedReranker, make_reranker

from .conftest import SAMPLE_DOCS


def hits(*texts):
    return [Hit(Chunk(t, f"{i}.md", None, 0), 1.0 / (i + 1)) for i, t in enumerate(texts)]


class FakeCrossEncoder:
    """Scores a passage by how many words it shares with the question."""

    def rerank(self, query, documents):
        q = set(query.lower().split())
        return [len(q & set(d.lower().split())) for d in documents]


def test_reranker_reorders_by_cross_encoder_score_and_keeps_k():
    r = FastEmbedReranker("unused", model=FakeCrossEncoder())
    out = r.rerank("door open alarm", hits("nothing here", "door open alarm", "alarm"), k=2)
    assert [h.chunk.text for h in out] == ["door open alarm", "alarm"]
    assert [h.score for h in out] == [3.0, 1.0]


def test_reranker_keeps_retrieval_order_on_ties_and_handles_no_hits():
    r = FastEmbedReranker("unused", model=FakeCrossEncoder())
    assert [h.chunk.text for h in r.rerank("x", hits("a", "b", "c"), k=3)] == ["a", "b", "c"]
    assert r.rerank("x", [], k=3) == []


def test_no_reranker_by_default():
    assert make_reranker(Settings()) is None


def test_unknown_reranker_is_rejected(monkeypatch):
    monkeypatch.setenv("RERANKER", "cohere")
    with pytest.raises(ValueError, match="RERANKER"):
        Settings()


def test_reranker_without_the_package_explains_the_install(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def no_fastembed(name, *args, **kwargs):
        if name.startswith("fastembed"):
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_fastembed)
    with pytest.raises(RuntimeError, match=r"\.\[semantic\]"):
        FastEmbedReranker("Xenova/ms-marco-MiniLM-L-6-v2")


def test_pipeline_fetches_candidates_then_keeps_top_k(monkeypatch):
    monkeypatch.setenv("RERANK_CANDIDATES", "12")

    class Spy:
        def __init__(self):
            self.k = None

        def rerank(self, question, found, k):
            self.seen = len(found)
            self.k = k
            return found[::-1][:k]

    spy = Spy()
    p = RagPipeline(Settings(), reranker=spy)
    p.ingest(str(SAMPLE_DOCS))
    out = p.retrieve("What does alarm code D-315 mean?", mode="hybrid", top_k=3)
    assert spy.seen == 12 and spy.k == 3 and len(out) == 3


@pytest.mark.skipif(os.environ.get("RAG_TEST_FASTEMBED") != "1", reason="downloads a model; set RAG_TEST_FASTEMBED=1")
def test_real_reranker_puts_the_answer_first():
    # conftest clears RERANKER_* before each test, so a local copy of the model comes in its own variable.
    r = FastEmbedReranker("Xenova/ms-marco-MiniLM-L-6-v2", model_path=os.environ.get("RAG_TEST_RERANKER_PATH", ""))
    found = hits(
        "Forklifts must not exceed 6 km/h inside the freezer chambers.",
        "D-315 Door open. A chamber door has been open for more than 4 minutes.",
        "Employees get 25 working days of paid annual leave.",
    )
    assert r.rerank("What does alarm code D-315 mean?", found, k=1)[0].chunk.text.startswith("D-315")
