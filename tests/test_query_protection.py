import threading

import pytest
from fastapi.testclient import TestClient

from rag_azure.api import app, get_pipeline
from rag_azure.config import Settings
from rag_azure.pipeline import RagPipeline
from rag_azure.ratelimit import SlidingWindowLimiter

QUESTION = {"question": "What does alarm code D-315 mean?"}


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


# -- limiter -------------------------------------------------------------------


def test_limiter_allows_up_to_the_limit_then_reports_the_wait():
    clock = FakeClock()
    limiter = SlidingWindowLimiter(2, window_s=60, clock=clock)
    assert limiter.acquire() == 0
    clock.now += 10
    assert limiter.acquire() == 0
    clock.now += 5
    assert limiter.acquire() == 45  # the first hit leaves the window 60 s after it happened


def test_limiter_frees_a_slot_when_the_oldest_hit_expires():
    clock = FakeClock()
    limiter = SlidingWindowLimiter(1, window_s=60, clock=clock)
    assert limiter.acquire() == 0
    clock.now += 59.5
    assert limiter.acquire() == 1  # never asks to wait 0 seconds
    clock.now += 0.5
    assert limiter.acquire() == 0


def test_blocked_attempts_do_not_extend_the_wait():
    clock = FakeClock()
    limiter = SlidingWindowLimiter(1, window_s=60, clock=clock)
    limiter.acquire()
    for _ in range(100):
        limiter.acquire()
    clock.now += 60
    assert limiter.acquire() == 0


def test_limit_zero_disables_the_limiter():
    limiter = SlidingWindowLimiter(0)
    assert not limiter.enabled
    assert all(limiter.acquire() == 0 for _ in range(1000))


def test_negative_limit_is_rejected(monkeypatch):
    with pytest.raises(ValueError):
        SlidingWindowLimiter(-1)
    monkeypatch.setenv("QUERY_RATE_LIMIT_PER_MINUTE", "-5")
    with pytest.raises(ValueError, match="QUERY_RATE_LIMIT_PER_MINUTE"):
        Settings()


def test_limiter_is_exact_under_concurrency():
    limiter = SlidingWindowLimiter(10, window_s=60)
    results = []
    barrier = threading.Barrier(50)

    def hit():
        barrier.wait()
        results.append(limiter.acquire())

    threads = [threading.Thread(target=hit) for _ in range(50)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert results.count(0) == 10


# -- API -------------------------------------------------------------------------


@pytest.fixture
def client_for(pipeline):
    """Builds a client whose settings come from the environment set by the test."""

    def make() -> TestClient:
        p = RagPipeline(Settings(), index=pipeline.index)
        app.dependency_overrides[get_pipeline] = lambda: p
        return TestClient(app)

    yield make
    app.dependency_overrides.clear()


def test_query_is_open_in_local_mode_without_a_key(client_for):
    assert client_for().post("/query", json=QUESTION).status_code == 200


def test_query_requires_the_key_when_one_is_set(monkeypatch, client_for):
    monkeypatch.setenv("QUERY_API_KEY", "q-key-for-tests")
    c = client_for()
    assert c.post("/query", json=QUESTION).status_code == 401
    assert c.post("/query", json=QUESTION, headers={"X-API-Key": "wrong"}).status_code == 401
    assert c.post("/query", json=QUESTION, headers={"X-Admin-Key": "q-key-for-tests"}).status_code == 401
    ok = c.post("/query", json=QUESTION, headers={"X-API-Key": "q-key-for-tests"})
    assert ok.status_code == 200 and ok.json()["citations"]


def test_health_stays_open_for_the_readiness_probe(monkeypatch, client_for):
    monkeypatch.setenv("QUERY_API_KEY", "q-key-for-tests")
    assert client_for().get("/health").status_code == 200


def test_query_is_closed_on_a_cloud_backend_without_a_key(monkeypatch, client_for):
    monkeypatch.setenv("SEARCH_BACKEND", "azure_search")
    assert client_for().post("/query", json=QUESTION).status_code == 403


def test_rate_limit_returns_429_with_retry_after(monkeypatch, client_for):
    monkeypatch.setenv("QUERY_RATE_LIMIT_PER_MINUTE", "2")
    c = client_for()
    assert [c.post("/query", json=QUESTION).status_code for _ in range(2)] == [200, 200]
    blocked = c.post("/query", json=QUESTION)
    assert blocked.status_code == 429
    assert 1 <= int(blocked.headers["Retry-After"]) <= 60
    assert "2 queries per minute" in blocked.json()["detail"]


def test_rejected_keys_do_not_use_up_the_budget(monkeypatch, client_for):
    monkeypatch.setenv("QUERY_API_KEY", "q-key-for-tests")
    monkeypatch.setenv("QUERY_RATE_LIMIT_PER_MINUTE", "1")
    c = client_for()
    for _ in range(5):
        assert c.post("/query", json=QUESTION, headers={"X-API-Key": "wrong"}).status_code == 401
    assert c.post("/query", json=QUESTION, headers={"X-API-Key": "q-key-for-tests"}).status_code == 200


def test_invalid_requests_still_count_against_the_limit(monkeypatch, client_for):
    """Validation runs after the access check, so a flood of bad bodies is also capped."""
    monkeypatch.setenv("QUERY_RATE_LIMIT_PER_MINUTE", "1")
    c = client_for()
    assert c.post("/query", json={"question": ""}).status_code == 422
    assert c.post("/query", json=QUESTION).status_code == 429
