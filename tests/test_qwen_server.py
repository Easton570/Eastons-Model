"""Exercise the streaming API with a small deterministic runtime, without weights."""

from concurrent.futures import ThreadPoolExecutor
import json
from threading import Event, get_ident

from fastapi.testclient import TestClient
import pytest

import server
from qwen_runtime import PromptTooLong


class Runtime:
    info = {"status": "ready", "model": "Easton", "streaming": True, "backend": "mlx"}

    def __init__(self):
        self.threads = [get_ident()]
        self.fail = False

    def prepare(self, payload):
        self.threads.append(get_ident())
        if payload.message == "oversized":
            raise PromptTooLong("Shorten your message.")
        return payload.message

    def stream(self, prepared, payload, stop):
        self.threads.append(get_ident())
        yield {"type": "delta", "text": "Hello "}
        if self.fail:
            raise RuntimeError("test failure")
        yield {"type": "delta", "text": "world"}
        yield {"type": "done", "reply": "Hello world", "history": [{"user": prepared, "assistant": "Hello world"}]}


@pytest.fixture
def app():
    return server.create_app(runtime_loader=Runtime)


def test_stream_and_json_routes_share_one_worker_and_model(app):
    with TestClient(app) as client:
        response = client.post("/api/chat/stream", json={"message": "Hi", "max_new_tokens": 256})
        assert response.status_code == 200
        assert "application/x-ndjson" in response.headers["content-type"]
        events = [json.loads(line) for line in response.iter_lines()]
        assert [event["type"] for event in events] == ["delta", "delta", "done"]
        assert "".join(event["text"] for event in events[:-1]) == events[-1]["reply"]
        assert events[-1]["history"] == [{"user": "Hi", "assistant": "Hello world"}]
        assert events[-1]["elapsed_ms"] >= 0
        assert client.get("/api/health").json()["backend"] == "mlx"
        assert client.post("/api/chat", json={"message": "Again"}).json()["reply"] == "Hello world"
        assert len(set(app.state.runtime.threads)) == 1


@pytest.mark.parametrize("endpoint", ["/api/chat", "/api/chat/stream"])
def test_prompt_errors_are_http_errors_before_streaming_and_release_lock(app, endpoint):
    with TestClient(app) as client:
        response = client.post(endpoint, json={"message": "oversized"})
        assert response.status_code == 413
        assert client.post(endpoint, json={"message": "ok"}).status_code == 200


def test_stream_failure_is_explicit_and_next_request_recovers(app):
    with TestClient(app) as client:
        app.state.runtime.fail = True
        response = client.post("/api/chat/stream", json={"message": "Hi"})
        events = [json.loads(line) for line in response.iter_lines()]
        assert events[-1]["type"] == "error"
        assert all(event["type"] != "done" for event in events)
        app.state.runtime.fail = False
        assert client.post("/api/chat", json={"message": "Again"}).status_code == 200


def test_streaming_rejects_parallel_generation_without_blocking_health(app):
    entered, release = Event(), Event()
    with TestClient(app) as client, ThreadPoolExecutor(max_workers=1) as pool:
        original = app.state.runtime.stream

        def blocked(*args):
            entered.set()
            assert release.wait(10)
            yield from original(*args)

        app.state.runtime.stream = blocked
        pending = pool.submit(client.post, "/api/chat/stream", json={"message": "first"})
        try:
            assert entered.wait(5)
            assert client.get("/api/health").status_code == 200
            assert client.post("/api/chat", json={"message": "second"}).status_code == 429
            assert client.post("/api/chat/stream", json={"message": "third"}).status_code == 429
        finally:
            release.set()
        assert pending.result(5).status_code == 200


def test_unknown_backend_fails_without_loading_a_different_model(monkeypatch):
    monkeypatch.setenv("CHAT_BACKEND", "mistyped")
    with pytest.raises(ValueError, match="CHAT_BACKEND"):
        server.default_runtime_loader()


def test_default_backend_loads_easton_without_requiring_an_environment_setting(monkeypatch):
    import qwen_runtime
    runtime = object()
    monkeypatch.delenv("CHAT_BACKEND", raising=False)
    monkeypatch.setattr(qwen_runtime, "load_qwen_runtime", lambda: runtime)
    assert server.default_runtime_loader() is runtime
