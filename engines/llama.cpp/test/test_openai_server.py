"""Checks of a running llama-server through its HTTP API.

Start a server first (``engines/llama.cpp/doc/architecture.md``, Online serving), then from the repository root:

    ENGINE_BASE_URL=http://127.0.0.1:8080 uv run pytest -m engine engines/llama.cpp
"""

import json
import urllib.request
from typing import Any

import pytest

pytestmark = pytest.mark.engine

MESSAGES = [{"role": "user", "content": "Name the three primary colors."}]


def _get(url: str) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=60) as response:
        return json.load(response)


def _post(url: str, payload: dict[str, Any]) -> dict[str, Any]:
    request = urllib.request.Request(
        url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)


@pytest.fixture(scope="module")
def model(engine_base_url: str) -> str:
    """Return the name of the first model that the server serves."""
    return _get(f"{engine_base_url}/v1/models")["data"][0]["id"]


def _chat(engine_base_url: str, model: str) -> dict[str, Any]:
    payload = {"model": model, "messages": MESSAGES, "temperature": 0.0, "max_tokens": 16}
    return _post(f"{engine_base_url}/v1/chat/completions", payload)


def test_prompt_tokens_match_tokenize_endpoint(engine_base_url: str, model: str) -> None:
    """The prompt length that a completion reports equals the token count of the templated prompt.

    llama-server has no tokenize endpoint for messages. ``/apply-template`` gives the prompt text that the chat
    template makes, and ``/tokenize`` counts its tokens. The chat completion tokenizes in its own code path, so the
    match is exact.
    """
    usage = _chat(engine_base_url, model)["usage"]
    prompt = _post(f"{engine_base_url}/apply-template", {"messages": MESSAGES})["prompt"]
    tokens = _post(f"{engine_base_url}/tokenize", {"content": prompt, "parse_special": True})["tokens"]

    assert usage["prompt_tokens"] == len(tokens)
    assert usage["completion_tokens"] <= 16


def test_greedy_decode_repeats(engine_base_url: str, model: str) -> None:
    """Two identical requests at temperature 0 return the same text."""
    first = _chat(engine_base_url, model)["choices"][0]["message"]["content"]
    second = _chat(engine_base_url, model)["choices"][0]["message"]["content"]

    assert first == second
