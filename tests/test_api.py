import pytest
from fastapi.testclient import TestClient

from rag_azure.api import app, get_pipeline
from rag_azure.config import Settings
from rag_azure.index.memory import MemoryIndex
from rag_azure.pipeline import RagPipeline


@pytest.fixture
def client(pipeline):
    app.dependency_overrides[get_pipeline] = lambda: pipeline
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_health_reports_active_providers(client):
    assert client.get("/health").json() == {
        "status": "ok",
        "model_provider": "local",
        "embedding_provider": "local",
        "search_backend": "memory",
        "reranker": "none",
    }


def test_query_returns_answer_and_cited_fragments(client):
    r = client.post("/query", json={"question": "What does alarm code D-315 mean?"})
    assert r.status_code == 200
    body = r.json()
    assert body["mode"] == "hybrid" and body["grounded"] is True
    assert body["latency_ms"] > 0
    [citation] = body["citations"]
    assert citation["source"] == "alarm_codes.md"
    assert "D-315" in citation["text"]
    assert set(citation) == {"n", "source", "page", "chunk_id", "score", "text"}


@pytest.mark.parametrize("mode", ["vector", "hybrid", "keyword"])
def test_query_accepts_every_search_mode(client, mode):
    r = client.post("/query", json={"question": "What is the minimum password length?", "mode": mode, "top_k": 3})
    assert r.status_code == 200 and r.json()["mode"] == mode


@pytest.mark.parametrize(
    "payload",
    [{}, {"question": ""}, {"question": "x", "mode": "semantic"}, {"question": "x", "top_k": 0}],
)
def test_query_validates_input(client, payload):
    assert client.post("/query", json=payload).status_code == 422


def test_ingest_is_open_in_local_mode(client):
    r = client.post("/ingest")
    body = r.json()
    assert r.status_code == 200 and body["chunks"] > 20
    # The fixture already indexed these documents, so there is nothing to do.
    assert not body["rebuilt"] and body["added"] == body["updated"] == body["removed"] == []
    assert client.post("/ingest?full=true").json()["rebuilt"]


def test_ingest_requires_the_admin_key_when_one_is_set(monkeypatch):
    monkeypatch.setenv("ADMIN_API_KEY", "s3cret-for-tests")
    app.dependency_overrides[get_pipeline] = lambda: RagPipeline(Settings(), index=MemoryIndex())
    try:
        c = TestClient(app)
        assert c.post("/ingest").status_code == 401
        assert c.post("/ingest", headers={"X-Admin-Key": "wrong"}).status_code == 401
        assert c.post("/ingest", headers={"X-Admin-Key": "s3cret-for-tests"}).status_code == 200
    finally:
        app.dependency_overrides.clear()


def test_ingest_is_closed_on_a_cloud_backend_without_admin_key(monkeypatch):
    monkeypatch.setenv("SEARCH_BACKEND", "azure_search")
    app.dependency_overrides[get_pipeline] = lambda: RagPipeline(Settings(), index=MemoryIndex())
    try:
        assert TestClient(app).post("/ingest").status_code == 403
    finally:
        app.dependency_overrides.clear()


def test_ui_is_served_with_a_strict_content_security_policy(client):
    res = client.get("/")
    assert res.status_code == 200 and res.headers["content-type"].startswith("text/html")
    csp = res.headers["content-security-policy"]
    assert "script-src 'self'" in csp and "unsafe-inline" not in csp and "frame-ancestors 'none'" in csp
    assert '<script src="/static/app.js"' in res.text


def test_ui_assets_are_served(client):
    js = client.get("/static/app.js")
    assert js.status_code == 200 and "javascript" in js.headers["content-type"]
    assert "innerHTML" not in js.text  # server text must only ever go in via textContent
    assert client.get("/static/app.css").status_code == 200
