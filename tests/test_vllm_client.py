import pytest

pytest.importorskip("requests")

from src.config import SYSTEM_PROMPT
from src.inference import vllm_client


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def json(self):
        return self.payload

    def raise_for_status(self):
        pass


def test_chat_builds_openai_request_and_parses_answer(monkeypatch):
    seen = {}

    def fake_post(url, json, timeout):
        seen.update(url=url, json=json)
        return FakeResponse(
            {"choices": [{"message": {"content": " Happy to help. "}}], "usage": {"completion_tokens": 4}}
        )

    monkeypatch.setattr(vllm_client.requests, "post", fake_post)
    answer = vllm_client.chat("http://host:8001/", "qlora", "Where is my order?", max_tokens=64)

    assert seen["url"] == "http://host:8001/v1/chat/completions"
    assert seen["json"]["model"] == "qlora"
    assert seen["json"]["max_tokens"] == 64
    assert seen["json"]["messages"] == [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "Where is my order?"},
    ]
    assert answer.text == "Happy to help."
    assert answer.new_tokens == 4


def test_list_models(monkeypatch):
    monkeypatch.setattr(
        vllm_client.requests, "get",
        lambda url, timeout: FakeResponse({"data": [{"id": "base"}, {"id": "lora"}]}),
    )
    assert vllm_client.list_models("http://host:8001") == ["base", "lora"]


def test_list_models_unreachable_returns_empty(monkeypatch):
    def boom(url, timeout):
        raise vllm_client.requests.ConnectionError("down")

    monkeypatch.setattr(vllm_client.requests, "get", boom)
    assert vllm_client.list_models("http://host:8001") == []
