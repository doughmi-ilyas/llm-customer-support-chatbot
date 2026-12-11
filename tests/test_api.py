"""API tests with a stubbed model, so they run without torch or a GPU."""

import sys
import types
from dataclasses import dataclass

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")


@dataclass
class FakeResult:
    text: str = "Sure, I can help with that."
    new_tokens: int = 7
    latency_s: float = 0.25


class FakeGenerator:
    model = None

    def generate(self, message, max_new_tokens=256):
        self.last = (message, max_new_tokens)
        return FakeResult()

    @classmethod
    def from_pretrained(cls, _name):
        return cls()


@pytest.fixture()
def server(monkeypatch):
    stub = types.ModuleType("src.inference.generate")
    stub.SupportGenerator = FakeGenerator
    monkeypatch.setitem(sys.modules, "src.inference.generate", stub)
    monkeypatch.delitem(sys.modules, "src.api.server", raising=False)
    import src.api.server as module

    yield module
    sys.modules.pop("src.api.server", None)


def test_health_and_chat(server):
    from fastapi.testclient import TestClient

    with TestClient(server.app) as client:
        assert client.get("/health").json() == {"status": "ok", "model_loaded": True}
        response = client.post("/chat", json={"message": "Where is my order?", "max_new_tokens": 64})
        assert response.status_code == 200
        assert response.json() == {
            "answer": "Sure, I can help with that.",
            "new_tokens": 7,
            "latency_s": 0.25,
        }
        assert server._generator.last == ("Where is my order?", 64)


def test_chat_returns_503_before_model_is_loaded(server):
    from fastapi.testclient import TestClient

    client = TestClient(server.app)  # no context manager: startup does not run
    assert client.get("/health").json()["model_loaded"] is False
    assert client.post("/chat", json={"message": "hi"}).status_code == 503
