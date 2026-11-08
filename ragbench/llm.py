"""A small client for an OpenAI-compatible chat endpoint.

Part A only needs the local model served by `mlx_lm.server`. Part B grows this
into a provider-agnostic `generate()` (local mlx-lm, Groq, other
OpenAI-compatible endpoints) with the same interface.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass

import requests

DEFAULT_BASE_URL = "http://127.0.0.1:8080/v1"


class LLMError(Exception):
    """The endpoint could not produce a reply."""


@dataclass
class Reply:
    text: str
    prompt_tokens: int
    completion_tokens: int
    seconds: float


_served_models: dict[str, str] = {}


def served_model(base_url: str) -> str:
    """The first model the endpoint lists (cached per endpoint)."""
    if base_url not in _served_models:
        try:
            resp = requests.get(f"{base_url}/models", timeout=30)
            resp.raise_for_status()
            _served_models[base_url] = resp.json()["data"][0]["id"]
        except (requests.RequestException, KeyError, IndexError, ValueError) as exc:
            raise LLMError(f"cannot list models at {base_url}: {exc}") from exc
    return _served_models[base_url]


def generate(prompt: str, max_tokens: int = 512, temperature: float = 0.0,
             base_url: str | None = None, model: str | None = None,
             retries: int = 3, timeout: float = 300) -> Reply:
    base_url = base_url or os.environ.get("LLM_BASE_URL", DEFAULT_BASE_URL)
    model = model or os.environ.get("LLM_MODEL") or served_model(base_url)
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": temperature}
    last: Exception | None = None
    for attempt in range(retries):
        start = time.perf_counter()
        try:
            resp = requests.post(f"{base_url}/chat/completions", json=body, timeout=timeout)
            resp.raise_for_status()
            data = resp.json()
            usage = data.get("usage") or {}
            return Reply(text=data["choices"][0]["message"]["content"] or "",
                         prompt_tokens=int(usage.get("prompt_tokens", 0)),
                         completion_tokens=int(usage.get("completion_tokens", 0)),
                         seconds=time.perf_counter() - start)
        except (requests.RequestException, KeyError, ValueError) as exc:
            last = exc
            time.sleep(2 ** attempt)
    raise LLMError(f"no reply after {retries} attempts: {last}")
