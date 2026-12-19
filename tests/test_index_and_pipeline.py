import pytest

from rag_azure.chunk import Chunk
from rag_azure.config import IDK, Settings
from rag_azure.evaluation import Case, evaluate_mode, first_hit_rank, load_cases, to_markdown, write_into_readme
from rag_azure.index import Hit
from rag_azure.index.memory import MemoryIndex
from rag_azure.llm import ChatAnswerer, ExtractiveAnswerer, build_context
from rag_azure.pipeline import Answer, RagPipeline

from .conftest import ROOT, SAMPLE_DOCS


def small_index(path=None) -> MemoryIndex:
    ix = MemoryIndex(path)
    ix.reset(2)
    ix.add(
        [
            Chunk("alarm E-204 means compressor pressure", "a.md", None, 0),
            Chunk("the canteen closes at half past three", "b.md", None, 0),
            Chunk("compressor oil is checked weekly", "c.md", None, 0),
        ],
        [[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]],
    )
    return ix


def test_vector_mode_ranks_by_cosine():
    hits = small_index().search("ignored", [0.0, 2.0], k=3, mode="vector")
    assert [h.chunk.source for h in hits] == ["b.md", "c.md", "a.md"]
    assert hits[0].score == pytest.approx(1.0)


def test_keyword_mode_only_returns_chunks_sharing_a_term():
    hits = small_index().search("E-204 compressor", [], k=3, mode="keyword")
    assert [h.chunk.source for h in hits] == ["a.md", "c.md"]


def test_hybrid_fuses_both_rankings():
    # Vector ranking: b, c, a. Keyword ranking: a, c (b shares no word).
    # RRF: a = 1/61 + 1/63, c = 1/62 + 1/62, b = 1/61 -> a, c, b.
    hits = small_index().search("compressor pressure", [0.0, 1.0], k=3, mode="hybrid")
    assert [h.chunk.source for h in hits] == ["a.md", "c.md", "b.md"]
    assert hits[0].score == pytest.approx(1 / 61 + 1 / 63)
    assert hits[2].score == pytest.approx(1 / 61)


def test_vector_weight_scales_the_vector_side_of_hybrid_fusion():
    # Same rankings as above. With weight 3: b = 3/61, a = 3/63 + 1/61, c = 3/62 + 1/62 -> c, a, b.
    hits = small_index().search("compressor pressure", [0.0, 1.0], k=3, mode="hybrid", vector_weight=3)
    assert [h.chunk.source for h in hits] == ["c.md", "a.md", "b.md"]
    assert hits[0].score == pytest.approx(3 / 62 + 1 / 62)


def test_vector_weight_does_not_change_single_mode_results():
    ix = small_index()
    for mode, vec in (("vector", [0.0, 1.0]), ("keyword", [])):
        plain = ix.search("compressor pressure", vec, k=3, mode=mode)
        weighted = ix.search("compressor pressure", vec, k=3, mode=mode, vector_weight=5)
        assert [(h.chunk.id, h.score) for h in plain] == [(h.chunk.id, h.score) for h in weighted]


def test_hybrid_vector_weight_must_be_positive(monkeypatch):
    monkeypatch.setenv("HYBRID_VECTOR_WEIGHT", "0")
    with pytest.raises(ValueError, match="HYBRID_VECTOR_WEIGHT"):
        Settings()


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError):
        small_index().search("x", [1.0, 0.0], mode="semantic")


def test_add_rejects_wrong_dimension():
    ix = small_index()
    with pytest.raises(ValueError):
        ix.add([Chunk("x", "d.md", None, 0)], [[1.0, 0.0, 0.0]])


def test_index_survives_a_restart(tmp_path):
    path = tmp_path / "ix" / "index.json"
    small_index(str(path))
    reloaded = MemoryIndex(str(path))
    assert reloaded.count() == 3
    assert reloaded.search("canteen", [0.0, 1.0], k=1, mode="hybrid")[0].chunk.source == "b.md"


def test_empty_index_returns_nothing():
    assert MemoryIndex().search("x", [1.0], k=3) == []


def test_ingest_cli_and_a_new_pipeline_share_the_index_file():
    assert RagPipeline(Settings()).ingest(str(SAMPLE_DOCS)).chunks > 20
    assert RagPipeline(Settings()).index.count() > 20


def test_ingest_fails_loudly_on_an_empty_folder(tmp_path):
    with pytest.raises(ValueError, match="no .pdf"):
        RagPipeline(Settings(), index=MemoryIndex()).ingest(str(tmp_path))


def test_query_returns_answer_with_the_cited_fragment(pipeline):
    a = pipeline.query("How much does it cost to replace a lost access card?")
    assert "15 euros" in a.text
    assert a.grounded and not a.refused
    assert len(a.citations) == 1
    c = a.citations[0]
    assert c.source == "onboarding_notes.md" and "15 euros" in c.text
    assert f"[{c.n}]" in a.text


def test_pdf_answers_cite_the_page(pipeline):
    a = pipeline.query("How often are probe thermometers calibrated?")
    assert a.citations[0].source == "cold_chain_handbook.pdf"
    assert a.citations[0].page == 2


def test_unrelated_question_is_refused_without_citations(pipeline):
    a = pipeline.query("Who won the 2022 FIFA World Cup?")
    assert a.refused and a.citations == [] and a.grounded


def test_keyword_mode_never_calls_the_embedder(pipeline):
    class Boom:
        def embed(self, texts):
            raise AssertionError("embedder must not be called")

    pipeline.embedder = Boom()
    assert pipeline.retrieve("alarm E-204", mode="keyword")[0].chunk.source == "alarm_codes.md"


def test_retrieve_passes_the_configured_vector_weight(monkeypatch):
    monkeypatch.setenv("HYBRID_VECTOR_WEIGHT", "2.5")

    class Spy:
        def search(self, text, vec, k=5, mode="hybrid", vector_weight=1.0):
            self.weight = vector_weight
            return []

    spy = Spy()
    RagPipeline(Settings(), index=spy).retrieve("anything", mode="hybrid")
    assert spy.weight == 2.5


def test_grounded_flag():
    hit = Hit(Chunk("t", "s.md", None, 0), 1.0)
    assert Answer(IDK).grounded
    assert not Answer("It is 4 C.").grounded  # no citation
    assert not Answer("It is 4 C [3].", hits=[hit]).grounded  # cites a passage it never saw
    assert Answer("It is 4 C [1].", hits=[hit]).grounded


def test_out_of_range_citations_are_dropped():
    class Liar:
        def answer(self, question, hits):
            return "Sure [1] and also [9]."

    p = RagPipeline(Settings(), index=small_index(), answerer=Liar())
    p.embedder = type("E", (), {"embed_query": lambda self, text: [1.0, 0.0]})()
    a = p.query("compressor")
    assert [c.n for c in a.citations] == [1]
    assert not a.grounded


def test_chat_answerer_sends_numbered_context_and_rules():
    seen = {}

    class Completions:
        def create(self, **kwargs):
            seen.update(kwargs)
            msg = type("M", (), {"content": " Frozen is -18 C [1]. "})
            return type("R", (), {"choices": [type("C", (), {"message": msg})]})

    client = type("Client", (), {"chat": type("Chat", (), {"completions": Completions()})()})()
    hits = [Hit(Chunk("Frozen products at -18 C.", "h.pdf", 1, 0), 0.9)]
    assert ChatAnswerer(client, "dep").answer("How cold?", hits) == "Frozen is -18 C [1]."
    assert seen["model"] == "dep" and seen["temperature"] == 0
    assert IDK in seen["messages"][0]["content"]
    assert "[1] (h.pdf, p. 1)" in seen["messages"][1]["content"]
    assert build_context(hits).startswith("[1] (h.pdf, p. 1)")


def test_extractive_answerer_refuses_on_a_single_stray_word():
    hits = [Hit(Chunk("The canteen closes at 15:30.", "n.md", None, 0), 1.0)]
    assert ExtractiveAnswerer().answer("Which football club closes the season first?", hits) == IDK


# -- evaluation ----------------------------------------------------------------


QUESTION_FILES = {"questions.jsonl": 20, "paraphrases.jsonl": 6}


@pytest.mark.parametrize("filename, size", QUESTION_FILES.items())
def test_question_sets_point_at_real_documents(filename, size):
    cases = load_cases(ROOT / "eval" / filename)
    assert len(cases) == size
    assert {c.source for c in cases} <= {p.name for p in SAMPLE_DOCS.iterdir()}


@pytest.mark.parametrize("filename", QUESTION_FILES)
def test_every_gold_passage_exists_in_the_corpus(pipeline, filename):
    """Guards the eval itself: a typo in `match` would silently count as a retrieval miss."""
    everything = pipeline.index.search("", [0.0] * 1024, k=10_000, mode="vector")
    for case in load_cases(ROOT / "eval" / filename):
        assert first_hit_rank(case, everything), case.question


def test_first_hit_rank_needs_both_source_and_text():
    case = Case("q", "a", "right.md", "36 hours")
    wrong_source = Hit(Chunk("runs for 36 hours", "other.md", None, 0), 1.0)
    wrapped = Hit(Chunk("runs for 36\nhours", "right.md", None, 0), 0.5)
    assert first_hit_rank(case, [wrong_source]) is None
    assert first_hit_rank(case, [wrong_source, wrapped]) == 2


def test_evaluate_mode_reports_rates_and_latency(pipeline):
    cases = load_cases(ROOT / "eval" / "questions.jsonl")
    r = evaluate_mode(pipeline, cases, "hybrid", repeats=1)
    assert 0.5 <= r.hit_at[1] <= r.hit_at[3] <= r.hit_at[5] <= 1.0
    assert r.hit_at[1] <= r.mrr <= r.hit_at[5]
    assert 0 < r.mean_ms and r.mean_ms <= r.p95_ms * 20
    table = to_markdown([("local hash", r)], "**Main set**")
    assert table.startswith("**Main set**")
    assert "| local hash | Hybrid (vector + BM25, RRF) | " in table


def test_write_into_readme_replaces_only_the_marked_block(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text("before\n<!-- eval:start -->\nold\n<!-- eval:end -->\nafter\n", encoding="utf-8")
    write_into_readme(readme, "NEW TABLE")
    assert readme.read_text(encoding="utf-8") == "before\n<!-- eval:start -->\nNEW TABLE\n<!-- eval:end -->\nafter\n"
    (tmp_path / "bare.md").write_text("nothing here", encoding="utf-8")
    with pytest.raises(ValueError):
        write_into_readme(tmp_path / "bare.md", "x")
