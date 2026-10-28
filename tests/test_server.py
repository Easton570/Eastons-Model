"""Test FastAPI validation, lifecycle, conversation isolation, and concurrency without weights."""

from concurrent.futures import ThreadPoolExecutor
import re
from threading import Event
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import server


@pytest.fixture
def api(tmp_path, monkeypatch):
    web_dir = tmp_path / "web"
    web_dir.mkdir()
    (web_dir / "index.html").write_text("<!doctype html><title>GPT-2 test</title>", encoding="utf-8")
    (web_dir / "styles.css").write_text("body { color: black; }", encoding="utf-8")
    calls = []
    loads = []
    model = SimpleNamespace(
        config=SimpleNamespace(vocab_size=50257, n_layers=12, d_model=768),
        num_parameters=lambda: 124439808,
    )
    tokenizer = object()

    def loader():
        loads.append(True)
        return model, tokenizer, "cpu"

    def infer(actual_model, actual_tokenizer, history, message, **kwargs):
        assert actual_model is model and actual_tokenizer is tokenizer
        calls.append({"history": list(history), "message": message, **kwargs})
        return "A real-shaped response", list(history) + [(message, "A real-shaped response")]

    monkeypatch.setattr(server, "reply", infer)
    app = server.create_app(runtime_loader=loader, web_dir=web_dir)
    return SimpleNamespace(app=app, calls=calls, loads=loads, model=model, tokenizer=tokenizer)


def test_import_and_app_creation_do_not_load_model(api):
    assert api.loads == []
    with TestClient(api.app) as client:
        assert api.loads == [True]
        for _ in range(3):
            assert client.get("/api/health").status_code == 200
            assert client.post("/api/chat", json={"message": "Hello"}).status_code == 200
        assert api.loads == [True]


def test_health_reports_loaded_runtime_and_static_files_are_served(api):
    with TestClient(api.app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json() == {
            "status": "ready", "model": "GPT-2 small", "device": "cpu", "parameters": 124439808,
        }
        page = client.get("/")
        assert page.status_code == 200 and "GPT-2 test" in page.text
        assert "text/html" in page.headers["content-type"]
        stylesheet = client.get("/static/styles.css")
        assert stylesheet.status_code == 200 and "color: black" in stylesheet.text
        assert client.get("/static/nonexistent.js").status_code == 404
        assert client.get("/api/nonexistent").status_code == 404


def test_request_is_trimmed_and_parameters_and_history_reach_handwritten_reply(api):
    with TestClient(api.app) as client:
        response = client.post("/api/chat", json={
            "message": "  Hello again!  ",
            "history": [{"user": "Hello", "assistant": "Hi"}],
            "temperature": 0, "top_k": 0, "max_new_tokens": 8, "do_sample": False,
        })
    assert response.status_code == 200
    assert api.calls == [{
        "history": [("Hello", "Hi")], "message": "Hello again!",
        "temperature": 0, "top_k": 0, "max_new_tokens": 8, "do_sample": False,
    }]
    data = response.json()
    assert data["reply"] == "A real-shaped response"
    assert data["history"] == [
        {"user": "Hello", "assistant": "Hi"},
        {"user": "Hello again!", "assistant": "A real-shaped response"},
    ]
    assert isinstance(data["elapsed_ms"], (int, float)) and data["elapsed_ms"] >= 0


def test_default_sampling_parameters_and_stateless_histories(api):
    with TestClient(api.app) as client:
        first = client.post("/api/chat", json={"message": "first user's message"})
        second = client.post("/api/chat", json={"message": "another user's message"})
    assert first.status_code == second.status_code == 200
    assert [call["history"] for call in api.calls] == [[], []]
    for call in api.calls:
        assert call["temperature"] == .8
        assert call["top_k"] == 50
        assert call["max_new_tokens"] == 64
        assert call["do_sample"] is True
    assert second.json()["history"] == [
        {"user": "another user's message", "assistant": "A real-shaped response"},
    ]


def test_server_returns_canonical_history_from_model_instead_of_rebuilding_old_turns(api, monkeypatch):
    def infer(*args, **kwargs):
        return "short answer", [("newest", "short answer")]
    monkeypatch.setattr(server, "reply", infer)
    with TestClient(api.app) as client:
        response = client.post("/api/chat", json={
            "message": "newest", "history": [{"user": "old", "assistant": "old answer"}],
        })
    assert response.status_code == 200
    assert response.json()["history"] == [{"user": "newest", "assistant": "short answer"}]


def test_empty_model_reply_is_preserved_and_not_replaced_with_fabricated_text(api, monkeypatch):
    monkeypatch.setattr(server, "reply", lambda *args, **kwargs: ("", [("Hello", "")]))
    with TestClient(api.app) as client:
        response = client.post("/api/chat", json={"message": "Hello"})
    assert response.status_code == 200
    assert response.json()["reply"] == ""
    assert response.json()["history"] == [{"user": "Hello", "assistant": ""}]


def test_response_history_keeps_latest_32_turns_and_is_valid_for_next_request(api, monkeypatch):
    turns = [(f"user {i}", f"answer {i}") for i in range(33)]
    monkeypatch.setattr(server, "reply", lambda *args, **kwargs: (turns[-1][1], turns))
    with TestClient(api.app) as client:
        first = client.post("/api/chat", json={"message": "user 32"})
        assert first.status_code == 200
        history = first.json()["history"]
        assert len(history) == 32
        assert history[0] == {"user": "user 1", "assistant": "answer 1"}
        assert history[-1] == {"user": "user 32", "assistant": "answer 32"}
        assert client.post("/api/chat", json={"message": "next", "history": history}).status_code == 200


@pytest.mark.parametrize("body", [
    {}, {"message": ""}, {"message": "  \n\t "}, {"message": "x" * 4001},
    {"message": 123}, {"message": None},
    {"message": "Hi", "unknown": True},
    {"message": "Hi", "history": "not a list"},
    {"message": "Hi", "history": [{"user": "old"}]},
    {"message": "Hi", "history": [{"user": "", "assistant": "old"}]},
    {"message": "Hi", "history": [{"user": "old", "assistant": 123}]},
    {"message": "Hi", "history": [{"user": "x" * 4001, "assistant": "old"}]},
    {"message": "Hi", "history": [{"user": "old", "assistant": "x" * 8001}]},
    {"message": "Hi", "history": [{"user": "old", "assistant": "old", "system": "extra"}]},
    {"message": "Hi", "history": [{"user": "old", "assistant": "old"}] * 33},
    {"message": "Hi", "temperature": -0.1},
    {"message": "Hi", "temperature": 2.1},
    {"message": "Hi", "temperature": True},
    {"message": "Hi", "top_k": -1},
    {"message": "Hi", "top_k": 50258},
    {"message": "Hi", "top_k": 1.5},
    {"message": "Hi", "top_k": True},
    {"message": "Hi", "max_new_tokens": 0},
    {"message": "Hi", "max_new_tokens": 129},
    {"message": "Hi", "max_new_tokens": True},
    {"message": "Hi", "do_sample": "true"},
])
def test_invalid_requests_are_rejected_before_inference(api, body):
    with TestClient(api.app) as client:
        response = client.post("/api/chat", json=body)
    assert response.status_code == 422
    assert api.calls == []


@pytest.mark.parametrize("value", ["NaN", "Infinity", "-Infinity"])
def test_nonfinite_temperature_is_rejected(api, value):
    with TestClient(api.app, raise_server_exceptions=False) as client:
        response = client.post(
            "/api/chat", content='{"message":"Hello", "temperature":' + value + '}',
            headers={"Content-Type": "application/json"},
        )
    assert response.status_code == 422
    assert api.calls == []


def test_concurrent_inference_is_rejected_and_health_stays_responsive(api, monkeypatch):
    entered, release = Event(), Event()
    calls = []

    def blocked_infer(*args, **kwargs):
        calls.append(True)
        entered.set()
        assert release.wait(10), "test did not release blocked inference"
        return "done", [("one", "done")]

    monkeypatch.setattr(server, "reply", blocked_infer)
    with TestClient(api.app) as client, ThreadPoolExecutor(max_workers=1) as executor:
        pending = executor.submit(client.post, "/api/chat", json={"message": "one"})
        try:
            assert entered.wait(5), "inference did not start"
            health = client.get("/api/health")
            busy = client.post("/api/chat", json={"message": "two"})
            assert health.status_code == 200
            assert busy.status_code == 429
            assert isinstance(busy.json()["detail"], str) and busy.json()["detail"]
            assert not re.search(r"[\u3400-\u4dbf\u4e00-\u9fff]", busy.json()["detail"])
            assert calls == [True]
        finally:
            release.set()
        assert pending.result(timeout=5).status_code == 200


def test_inference_failure_releases_lock_for_next_request(api, monkeypatch):
    calls = []

    def infer(*args, **kwargs):
        calls.append(True)
        if len(calls) == 1:
            raise RuntimeError("intentional inference failure")
        return "recovered", [("retry", "recovered")]

    monkeypatch.setattr(server, "reply", infer)
    with TestClient(api.app, raise_server_exceptions=False) as client:
        failed = client.post("/api/chat", json={"message": "one"})
        recovered = client.post("/api/chat", json={"message": "retry"})
    assert failed.status_code == 500
    assert not re.search(r"[\u3400-\u4dbf\u4e00-\u9fff]", failed.json()["detail"])
    assert recovered.status_code == 200
    assert recovered.json()["reply"] == "recovered"


def test_startup_failure_is_not_silently_replaced_with_fake_model(tmp_path):
    (tmp_path / "index.html").write_text("<title>test</title>", encoding="utf-8")
    def failed_loader():
        raise RuntimeError("weights are unavailable")
    app = server.create_app(runtime_loader=failed_loader, web_dir=tmp_path)
    with pytest.raises(RuntimeError, match="weights are unavailable"):
        with TestClient(app):
            pass
