import math

import pytest

from rag_azure.chunk import chunk, split_text
from rag_azure.config import Settings
from rag_azure.embeddings import LocalEmbedder, OpenAIEmbedder, make_embedder
from rag_azure.load import Page, load

from .conftest import SAMPLE_DOCS


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def test_load_reads_pdf_pages_and_markdown():
    pages = load(SAMPLE_DOCS)
    pdf = [p for p in pages if p.source == "cold_chain_handbook.pdf"]
    assert [p.page for p in pdf] == [1, 2, 3]
    assert any(p.source == "alarm_codes.md" and p.page is None for p in pages)


def test_load_rejects_missing_folder(tmp_path):
    with pytest.raises(FileNotFoundError):
        load(tmp_path / "nope")


def test_split_respects_size_and_overlap():
    text = " ".join(f"w{i}" for i in range(1000))
    parts = split_text(text, size=400, overlap=50)
    assert all(len(p.split()) <= 300 for p in parts)  # 400 tokens ~ 300 words
    assert parts[0].split()[-37:] == parts[1].split()[:37]  # 50 tokens ~ 37 words shared
    assert parts[0].startswith("w0 ") and parts[-1].endswith("w999")


def test_split_rejects_overlap_not_smaller_than_size():
    with pytest.raises(ValueError):
        split_text("a b c", size=10, overlap=10)


def test_chunks_keep_source_and_page():
    cs = chunk([Page("alpha beta", "a.pdf", 3), Page("gamma", "n.md", None)])
    assert cs[0].label == "a.pdf, p. 3"
    assert cs[1].label == "n.md"
    assert len({c.id for c in cs}) == 2


def test_local_embedder_is_normalised_and_deterministic():
    e = LocalEmbedder()
    a, b = e.embed(["frozen storage temperature", "frozen storage temperature"])
    assert a == b
    assert len(a) == e.dim
    assert math.isclose(dot(a, a), 1.0, rel_tol=1e-9)


def test_local_embedder_matches_spelling_variants_better_than_unrelated_text():
    e = LocalEmbedder()
    q, variant, unrelated = e.embed(
        ["thermometer calibration", "thermometers are calibrated monthly", "the canteen closes in the afternoon"]
    )
    assert dot(q, variant) > dot(q, unrelated)


def test_openai_embedder_batches_and_keeps_input_order():
    class Item:
        def __init__(self, index, text):
            self.index, self.embedding = index, [float(len(text))]

    class Embeddings:
        calls = 0

        def create(self, model, input):
            Embeddings.calls += 1
            items = [Item(i, t) for i, t in enumerate(input)]
            return type("Resp", (), {"data": list(reversed(items))})

    client = type("Client", (), {"embeddings": Embeddings()})()
    texts = ["x" * (i + 1) for i in range(70)]
    vecs = OpenAIEmbedder(client, "some-model").embed(texts)
    assert [v[0] for v in vecs] == [float(i + 1) for i in range(70)]
    assert Embeddings.calls == 2  # 64 + 6


def test_remote_providers_fail_fast_without_credentials(monkeypatch):
    monkeypatch.setenv("MODEL_PROVIDER", "azure_openai")
    with pytest.raises(RuntimeError, match="AZURE_OPENAI"):
        make_embedder(Settings())
    monkeypatch.setenv("MODEL_PROVIDER", "openrouter")
    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY"):
        make_embedder(Settings())


def test_settings_reject_unknown_provider(monkeypatch):
    monkeypatch.setenv("MODEL_PROVIDER", "bedrock")
    with pytest.raises(ValueError):
        Settings()


def test_embedding_provider_can_differ_from_model_provider(monkeypatch):
    monkeypatch.setenv("MODEL_PROVIDER", "openrouter")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "local")
    assert isinstance(make_embedder(Settings()), LocalEmbedder)
