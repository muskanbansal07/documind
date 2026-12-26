import httpx2

from google.genai import errors
from unittest.mock import Mock
import pytest
from fastapi.testclient import TestClient

from documind.api import app, get_client, get_conn, get_model, get_limiters
from documind.answer import Answer, Source
from documind.ratelimit import FixedWindowLimiter
from documind.sse import format_event, parse_events


@pytest.fixture
def api():
    app.dependency_overrides[get_conn] = lambda: Mock()
    app.dependency_overrides[get_client] = lambda: Mock()
    app.dependency_overrides[get_model] = lambda: "fake-model"
    app.dependency_overrides[get_limiters] = lambda: (FixedWindowLimiter(limit=1000, window_seconds=60), FixedWindowLimiter(limit=1000, window_seconds=86400))
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_health_returns_ok(api):
    r = api.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_ask_rejects_blank_question(api, monkeypatch):
    fake_answer = Mock()
    monkeypatch.setattr("documind.api.answer", fake_answer)
    r = api.post("/ask", json={"question": "    "})
    assert r.status_code == 422
    fake_answer.assert_not_called()


def test_ask_returns_answer_with_sources(api, monkeypatch):
    fake_answer = Mock(return_value=Answer(answer="14 days", sources=[Source(document="guide.pdf", page=1)], refused=False))
    monkeypatch.setattr("documind.api.answer", fake_answer)
    r = api.post("/ask", json={"question": "How long can I borrow a book?"})
    assert r.status_code == 200
    fake_answer.assert_called_once()
    assert r.json() == {"answer": "14 days", "sources": [{"document": "guide.pdf", "page": 1}], "refused": False}


@pytest.mark.parametrize(
    "error, expected_status",
    [
        (errors.ClientError(429, {"error": {"message": "quota"}}), 503),
        (errors.ClientError(400, {"error": {"message": "bad request"}}), 500),
        (errors.ServerError(500, {"error": {"message": "down"}}), 502),
        (httpx2.ConnectError("SSL EOF"), 503),
    ]
)
def test_ask_maps_errors(api, monkeypatch, error, expected_status):
    fake_answer = Mock(side_effect=error)
    monkeypatch.setattr("documind.api.answer", fake_answer)
    r = api.post("/ask", json={"question": "How long can I borrow a book?"})
    assert r.status_code == expected_status


def test_ask_stream_sends_error_event_mid_stream(api, monkeypatch):
    def fake_stream(*args, **kwargs):
        yield format_event("token", "Late returns are")
        raise errors.ClientError(429, {"error": {"message": "quota"}})

    monkeypatch.setattr("documind.api.answer_stream", fake_stream)
    r = api.post("/ask/stream", json={"question": "What is the late fee?"})
    assert r.status_code == 200
    assert parse_events(r.text) == [("token", "Late returns are"), ("error", {"detail": "Busy, please try again shortly."})]


def test_ask_stream_rejects_blank_question(api, monkeypatch):
    fake_answer = Mock()
    monkeypatch.setattr("documind.api.answer_stream", fake_answer)
    r = api.post("/ask/stream", json={"question": "    "})
    assert r.status_code == 422
    fake_answer.assert_not_called()


def test_ask_returns_429_when_client_over_limit(api, monkeypatch):
    limiters = (FixedWindowLimiter(limit=1, window_seconds=60), FixedWindowLimiter(limit=1000, window_seconds=86400))
    app.dependency_overrides[get_limiters] = lambda: limiters

    fake_answer = Mock(return_value=Answer(answer="14 days", sources=[Source(document="guide.pdf", page=1)], refused=False))
    monkeypatch.setattr("documind.api.answer", fake_answer)

    r = api.post("/ask", json={"question": "How long can I borrow a book?"})
    assert r.status_code == 200

    r = api.post("/ask", json={"question": "How long can I borrow a book?"})
    assert r.status_code == 429
    assert r.headers["Retry-After"] == "60"

    fake_answer.assert_called_once()


def test_ask_returns_429_when_daily_cap_reached(api, monkeypatch):
    limiters = (FixedWindowLimiter(limit=1000, window_seconds=60), FixedWindowLimiter(limit=1, window_seconds=86400))
    app.dependency_overrides[get_limiters] = lambda: limiters

    fake_answer = Mock(return_value=Answer(answer="14 days", sources=[Source(document="guide.pdf", page=1)], refused=False))
    monkeypatch.setattr("documind.api.answer", fake_answer)

    r = api.post("/ask", json={"question": "How long can I borrow a book?"})
    assert r.status_code == 200

    r = api.post("/ask", json={"question": "How long can I borrow a book?"})
    assert r.status_code == 429
    assert r.json()["detail"] == "Daily demo limit reached, please try again tomorrow."

    fake_answer.assert_called_once()


def test_ask_rejects_too_long_question(api, monkeypatch):
    fake_answer = Mock()
    monkeypatch.setattr("documind.api.answer", fake_answer)

    r = api.post("/ask", json={"question": "a" * 501})
    assert r.status_code == 422
    fake_answer.assert_not_called()








