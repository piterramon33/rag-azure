"""Incremental ingestion: only changed files are embedded again, deleted files leave the index."""
import dataclasses

import pytest

from rag_azure.config import Settings
from rag_azure.embeddings import LocalEmbedder
from rag_azure.index.memory import MemoryIndex
from rag_azure.pipeline import RagPipeline


class CountingEmbedder(LocalEmbedder):
    def __init__(self):
        super().__init__()
        self.embedded: list[str] = []

    def embed(self, texts):
        self.embedded.extend(texts)
        return super().embed(texts)


@pytest.fixture
def docs(tmp_path):
    folder = tmp_path / "docs"
    folder.mkdir()
    (folder / "alarms.md").write_text("Alarm D-315 means a chamber door has been open too long.", encoding="utf-8")
    (folder / "leave.md").write_text("Full-time employees get 25 days of paid annual leave.", encoding="utf-8")
    (folder / "forklifts.md").write_text("Forklifts must not exceed 6 km/h in the freezer.", encoding="utf-8")
    return folder


def make(index_path, settings=None):
    embedder = CountingEmbedder()
    return RagPipeline(settings or Settings(), index=MemoryIndex(path=str(index_path)), embedder=embedder), embedder


def sources(pipeline):
    return sorted(pipeline.index.fingerprints())


def test_first_ingestion_builds_everything(docs, tmp_path):
    p, emb = make(tmp_path / "ix.json")
    r = p.ingest(str(docs))
    assert r.rebuilt and r.added == ["alarms.md", "forklifts.md", "leave.md"] and r.chunks == 3
    assert len(emb.embedded) == 3


def test_a_second_run_with_no_changes_embeds_nothing(docs, tmp_path):
    make(tmp_path / "ix.json")[0].ingest(str(docs))
    p, emb = make(tmp_path / "ix.json")  # a new process reading the saved index
    r = p.ingest(str(docs))
    assert not r.rebuilt and (r.added, r.updated, r.removed, r.unchanged) == ([], [], [], 3)
    assert emb.embedded == [] and r.chunks == 3


def test_only_the_edited_file_is_embedded_again(docs, tmp_path):
    p, emb = make(tmp_path / "ix.json")
    p.ingest(str(docs))
    emb.embedded.clear()
    (docs / "leave.md").write_text("Full-time employees get 30 days of paid annual leave.", encoding="utf-8")
    r = p.ingest(str(docs))
    assert (r.added, r.updated, r.removed, r.unchanged) == ([], ["leave.md"], [], 2)
    assert emb.embedded == ["Full-time employees get 30 days of paid annual leave."]
    texts = [h.chunk.text for h in p.retrieve("paid annual leave days", mode="keyword", top_k=5)]
    assert any("30 days" in t for t in texts) and not any("25 days" in t for t in texts)


def test_new_and_deleted_files(docs, tmp_path):
    p, emb = make(tmp_path / "ix.json")
    p.ingest(str(docs))
    emb.embedded.clear()
    (docs / "forklifts.md").unlink()
    (docs / "backups.md").write_text("Database backups are kept for 35 days.", encoding="utf-8")
    r = p.ingest(str(docs))
    assert (r.added, r.updated, r.removed) == (["backups.md"], [], ["forklifts.md"])
    assert emb.embedded == ["Database backups are kept for 35 days."]
    assert sources(p) == ["alarms.md", "backups.md", "leave.md"] and r.chunks == 3


def test_changed_chunk_settings_force_a_rebuild(docs, tmp_path):
    make(tmp_path / "ix.json")[0].ingest(str(docs))
    p, emb = make(tmp_path / "ix.json", dataclasses.replace(Settings(), chunk_size=80, chunk_overlap=10))
    r = p.ingest(str(docs))
    assert r.rebuilt and len(emb.embedded) == 3


def test_full_rebuilds_even_when_nothing_changed(docs, tmp_path):
    make(tmp_path / "ix.json")[0].ingest(str(docs))
    p, emb = make(tmp_path / "ix.json")
    assert p.ingest(str(docs), full=True).rebuilt and len(emb.embedded) == 3


def test_an_index_from_before_fingerprints_is_rebuilt(docs, tmp_path):
    p, _ = make(tmp_path / "ix.json")
    p.ingest(str(docs))
    old = MemoryIndex(path=str(tmp_path / "ix.json"))
    old._fps = [None] * len(old._fps)  # what an index.json written by an older version loads as
    p.index = old
    assert set(p.index.fingerprints().values()) == {""} and p.ingest(str(docs)).rebuilt


def test_a_file_left_unmarked_by_an_interrupted_run_is_redone(docs, tmp_path):
    p, emb = make(tmp_path / "ix.json")
    p.ingest(str(docs))
    emb.embedded.clear()
    p.index._fps[0] = None  # alarms.md
    r = p.ingest(str(docs))
    assert not r.rebuilt and r.updated == ["alarms.md"] and r.chunks == 3 and len(emb.embedded) == 1


def test_a_failed_embedding_call_keeps_the_old_chunks(docs, tmp_path, monkeypatch):
    p, emb = make(tmp_path / "ix.json")
    p.ingest(str(docs))
    (docs / "leave.md").write_text("Changed.", encoding="utf-8")

    def down(texts):
        raise ConnectionError("embedding service down")

    monkeypatch.setattr(emb, "embed", down)
    with pytest.raises(ConnectionError):
        p.ingest(str(docs))
    assert p.index.count() == 3 and "leave.md" in p.index.fingerprints()


def test_same_named_files_in_subfolders_are_both_tracked(docs, tmp_path):
    for sub in ("a", "b"):
        (docs / sub).mkdir()
        (docs / sub / "readme.md").write_text(f"Readme of {sub}.", encoding="utf-8")
    p, _ = make(tmp_path / "ix.json")
    p.ingest(str(docs))
    (docs / "a" / "readme.md").write_text("Readme of a, edited.", encoding="utf-8")
    r = p.ingest(str(docs))
    assert r.updated == ["readme.md"] and r.chunks == 5


def test_a_file_without_text_is_reported_and_not_counted_as_added(docs, tmp_path):
    (docs / "blank.md").write_text("  ", encoding="utf-8")
    p, emb = make(tmp_path / "ix.json")
    assert p.ingest(str(docs)).no_text == ["blank.md"]
    emb.embedded.clear()
    r = p.ingest(str(docs))
    assert (r.added, r.updated, r.no_text, r.unchanged) == ([], [], ["blank.md"], 3) and emb.embedded == []


def test_an_emptied_folder_is_refused_rather_than_wiping_the_index(docs, tmp_path):
    p, _ = make(tmp_path / "ix.json")
    p.ingest(str(docs))
    for f in docs.iterdir():
        f.unlink()
    with pytest.raises(ValueError, match="no .pdf"):
        p.ingest(str(docs))
    assert p.index.count() == 3


def test_memory_index_delete_sources_keeps_search_consistent(docs, tmp_path):
    p, _ = make(tmp_path / "ix.json")
    p.ingest(str(docs))
    p.index.delete_sources(["alarms.md"])
    assert p.index.count() == 2
    assert all(h.chunk.source != "alarms.md" for h in p.retrieve("alarm door open", mode="keyword", top_k=5))
    reloaded = MemoryIndex(path=str(tmp_path / "ix.json"))
    assert reloaded.count() == 2 and sorted(reloaded.fingerprints()) == ["forklifts.md", "leave.md"]
