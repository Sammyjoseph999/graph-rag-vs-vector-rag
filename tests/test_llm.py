import pytest
import requests

from ragbench import llm


class FakeResp:
    def __init__(self, payload, status=200):
        self.payload, self.status_code = payload, status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))

    def json(self):
        return self.payload


OK = {"choices": [{"message": {"content": "thrips"}}],
      "usage": {"prompt_tokens": 12, "completion_tokens": 2}}


def test_generate_parses_reply_and_usage(monkeypatch):
    calls = []

    def fake_post(url, json, timeout):
        calls.append((url, json))
        return FakeResp(OK)

    monkeypatch.setattr(llm.requests, "post", fake_post)
    reply = llm.generate("Q?", base_url="http://x/v1", model="m", max_tokens=5)
    assert reply.text == "thrips"
    assert (reply.prompt_tokens, reply.completion_tokens) == (12, 2)
    assert calls[0][0] == "http://x/v1/chat/completions"
    assert calls[0][1]["messages"] == [{"role": "user", "content": "Q?"}]


def test_generate_retries_then_raises(monkeypatch):
    replies = [FakeResp({}, 500), FakeResp(OK)]
    monkeypatch.setattr(llm.requests, "post", lambda url, json, timeout: replies.pop(0))
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    assert llm.generate("Q?", base_url="http://x/v1", model="m").text == "thrips"

    monkeypatch.setattr(llm.requests, "post", lambda url, json, timeout: FakeResp({"bad": 1}))
    with pytest.raises(llm.LLMError):
        llm.generate("Q?", base_url="http://x/v1", model="m", retries=2)


def test_model_defaults_to_first_served(monkeypatch):
    monkeypatch.delenv("LLM_MODEL", raising=False)
    llm._served_models.clear()
    monkeypatch.setattr(llm.requests, "get",
                        lambda url, timeout: FakeResp({"data": [{"id": "qwen"}, {"id": "other"}]}))
    sent = []
    monkeypatch.setattr(llm.requests, "post",
                        lambda url, json, timeout: sent.append(json["model"]) or FakeResp(OK))
    llm.generate("Q?", base_url="http://y/v1")
    assert sent == ["qwen"]
