"""The Azure adapters, exercised against fakes: real SDK models, no network."""
import re

import pytest

pytest.importorskip("azure.search.documents")

from azure.core.exceptions import HttpResponseError, ResourceNotFoundError  # noqa: E402

from rag_azure.blob import download_container, upload_folder  # noqa: E402
from rag_azure.chunk import Chunk  # noqa: E402
from rag_azure.config import Settings  # noqa: E402
from rag_azure.index import make_index  # noqa: E402
from rag_azure.index.azure_search import AzureSearchIndex, build_index, doc_key  # noqa: E402


class FakeIndexClient:
    def __init__(self, exists=True):
        self.exists, self.created, self.deleted = exists, [], []

    def delete_index(self, name):
        if not self.exists:
            raise ResourceNotFoundError("no such index")
        self.deleted.append(name)

    def create_index(self, index):
        self.created.append(index)


class FakeSearchClient:
    def __init__(self, fail=False):
        self.fail, self.batches, self.search_kwargs = fail, [], None

    def upload_documents(self, documents):
        self.batches.append(documents)
        return [type("R", (), {"key": d["id"], "succeeded": not self.fail}) for d in documents]

    def get_document_count(self):
        return sum(len(b) for b in self.batches)

    def search(self, **kwargs):
        self.search_kwargs = kwargs
        return [
            {"content": "Frozen at -18 C.", "source": "h.pdf", "page": 1, "n": 0, "@search.score": 0.03},
            {"content": "Canteen closes 15:30.", "source": "n.md", "page": 0, "n": 2, "@search.score": 0.01},
        ]


def make(index_client=None, search_client=None):
    return AzureSearchIndex(Settings(), index_client or FakeIndexClient(), search_client or FakeSearchClient())


def test_index_schema_has_text_and_vector_fields():
    index = build_index("rag-chunks", 1536)
    fields = {f.name: f for f in index.fields}
    assert fields["id"].key is True
    assert fields["content"].searchable is True
    assert fields["vector"].vector_search_dimensions == 1536
    profile = index.vector_search.profiles[0]
    assert fields["vector"].vector_search_profile_name == profile.name
    assert profile.algorithm_configuration_name == index.vector_search.algorithms[0].name


def test_reset_recreates_the_index_with_the_embedder_dimension():
    ic = FakeIndexClient()
    make(ic).reset(1024)
    assert ic.deleted == ["rag-chunks"]
    assert ic.created[0].fields[-1].vector_search_dimensions == 1024


def test_reset_tolerates_a_missing_index():
    ic = FakeIndexClient(exists=False)
    make(ic).reset(8)
    assert len(ic.created) == 1


def test_add_uploads_documents_with_safe_keys():
    sc = FakeSearchClient()
    ix = make(search_client=sc)
    chunks = [Chunk("text one", "cold chain handbook.pdf", 2, 0), Chunk("text two", "notes.md", None, 1)]
    ix.add(chunks, [[0.1, 0.2], [0.3, 0.4]])
    [batch] = sc.batches
    assert all(re.fullmatch(r"[A-Za-z0-9_\-=]+", d["id"]) for d in batch)
    assert batch[0]["id"] == doc_key(chunks[0]) != batch[1]["id"]
    assert batch[0] | {"id": ""} == {
        "id": "", "content": "text one", "source": "cold chain handbook.pdf", "page": 2, "n": 0, "fingerprint": None,
        "vector": [0.1, 0.2],
    }
    assert batch[1]["page"] == 0  # Int32 field: "no page" is stored as 0
    assert ix.count() == 2


def test_add_raises_when_the_service_rejects_documents():
    with pytest.raises(RuntimeError, match="rejected 1 documents"):
        make(search_client=FakeSearchClient(fail=True)).add([Chunk("t", "s.md", None, 0)], [[0.0]])


def test_hybrid_sends_text_and_vector_in_one_request():
    sc = FakeSearchClient()
    hits = make(search_client=sc).search("frozen temperature", [0.5, 0.5], k=2, mode="hybrid")
    kw = sc.search_kwargs
    assert kw["search_text"] == "frozen temperature" and kw["top"] == 2
    [vq] = kw["vector_queries"]
    assert vq.vector == [0.5, 0.5] and vq.fields == "vector" and vq.k_nearest_neighbors >= 2
    assert [(h.chunk.source, h.chunk.page, h.score) for h in hits] == [("h.pdf", 1, 0.03), ("n.md", None, 0.01)]


def test_hybrid_sends_the_vector_weight_only_when_it_is_not_neutral():
    sc = FakeSearchClient()
    ix = make(search_client=sc)
    ix.search("q", [1.0], mode="hybrid", vector_weight=2.0)
    assert sc.search_kwargs["vector_queries"][0].weight == 2.0
    ix.search("q", [1.0], mode="hybrid")
    assert sc.search_kwargs["vector_queries"][0].weight is None
    ix.search("q", [1.0], mode="vector", vector_weight=2.0)
    assert sc.search_kwargs["vector_queries"][0].weight is None


def test_vector_mode_sends_no_text_and_keyword_mode_sends_no_vector():
    sc = FakeSearchClient()
    ix = make(search_client=sc)
    ix.search("q", [1.0], mode="vector")
    assert sc.search_kwargs["search_text"] is None and sc.search_kwargs["vector_queries"]
    ix.search("q", [], mode="keyword")
    assert sc.search_kwargs["search_text"] == "q" and sc.search_kwargs["vector_queries"] is None


def test_backend_fails_fast_without_credentials(monkeypatch):
    monkeypatch.setenv("SEARCH_BACKEND", "azure_search")
    with pytest.raises(RuntimeError, match="AZURE_SEARCH_ENDPOINT"):
        make_index(Settings())


class FakeContainer:
    def __init__(self, blobs=None):
        self.blobs = dict(blobs or {})

    def list_blobs(self):
        return [type("B", (), {"name": name}) for name in self.blobs]

    def download_blob(self, name):
        data = self.blobs[name]
        return type("D", (), {"readall": lambda self: data})()

    def upload_blob(self, name, data, overwrite=False):
        self.blobs[name] = data


def test_blob_download_keeps_documents_only_and_stays_inside_dest(tmp_path):
    container = FakeContainer({"a.md": b"# a", "sub/b.txt": b"b", "../../evil.md": b"x", "logo.png": b"\x89"})
    dest = tmp_path / "docs"
    assert download_container("https://x", "docs", str(dest), client=container) == 3
    assert sorted(p.name for p in tmp_path.rglob("*") if p.is_file()) == ["a.md", "b.txt", "evil.md"]
    assert all(p.parent == dest for p in tmp_path.rglob("*") if p.is_file())


def test_blob_upload_sends_only_documents(tmp_path):
    (tmp_path / "a.md").write_text("a", encoding="utf-8")
    (tmp_path / "skip.exe").write_bytes(b"x")
    container = FakeContainer()
    assert upload_folder("https://x", "docs", str(tmp_path), client=container) == 1
    assert container.blobs == {"a.md": b"a"}


class StatefulSearchClient:
    """Keeps uploaded documents and honours the select/filter calls the adapter makes."""

    def __init__(self, search_status=None, fail_upload_at=None):
        self.docs, self.filters = {}, []
        self.search_status, self.fail_upload_at, self.uploads = search_status, fail_upload_at, 0

    def upload_documents(self, documents):
        self.uploads += 1
        if self.uploads == self.fail_upload_at:
            raise ConnectionError("connection lost")
        self.docs.update({d["id"]: d for d in documents})
        return [type("R", (), {"key": d["id"], "succeeded": True}) for d in documents]

    def delete_documents(self, documents):
        for d in documents:
            del self.docs[d["id"]]
        return [type("R", (), {"key": d["id"], "succeeded": True}) for d in documents]

    def get_document_count(self):
        return len(self.docs)

    def search(self, search_text=None, filter=None, select=None):
        if self.search_status:
            error = HttpResponseError("search failed")
            error.status_code = self.search_status
            raise error
        self.filters.append(filter)
        rows = list(self.docs.values())
        if filter:
            wanted = re.fullmatch(r"source eq '(.*)'", filter).group(1).replace("''", "'")
            rows = [d for d in rows if d["source"] == wanted]
        return [{k: d[k] for k in select} for d in rows]


NOTES = "O'Brien notes.md"
THREE = [Chunk("a", NOTES, None, 0), Chunk("b", NOTES, None, 1), Chunk("c", "x.md", None, 0)]
PRINTS = {NOTES: "sig:1", "x.md": "sig:2"}


def test_fingerprints_and_delete_sources_round_trip():
    sc = StatefulSearchClient()
    ix = make(search_client=sc)
    ix.add(THREE, [[0.1], [0.2], [0.3]], PRINTS)
    assert ix.fingerprints() == PRINTS
    ix.delete_sources([NOTES])
    assert "source eq 'O''Brien notes.md'" in sc.filters  # quote escaped as an OData literal
    assert ix.count() == 1 and ix.fingerprints() == {"x.md": "sig:2"}


def test_an_interrupted_upload_leaves_the_file_unmarked():
    ix = make(search_client=StatefulSearchClient(fail_upload_at=2))
    with pytest.raises(ConnectionError):
        ix.add(THREE, [[0.1], [0.2], [0.3]], PRINTS)
    assert ix.count() == 1 and ix.fingerprints() == {NOTES: ""}


@pytest.mark.parametrize("status", [400, 404])
def test_a_missing_or_older_index_reports_no_fingerprints(status):
    assert make(search_client=StatefulSearchClient(search_status=status)).fingerprints() == {}


@pytest.mark.parametrize("status", [403, 503])
def test_other_service_errors_do_not_look_like_an_empty_index(status):
    with pytest.raises(HttpResponseError):
        make(search_client=StatefulSearchClient(search_status=status)).fingerprints()


def test_index_schema_stores_the_fingerprint():
    assert "fingerprint" in {f.name for f in build_index("rag-chunks", 8).fields}
