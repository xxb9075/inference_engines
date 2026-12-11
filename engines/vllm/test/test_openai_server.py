"""Checks of a running vLLM server through its HTTP API.

Start a server first (``engines/vllm/doc/architecture.md``, Online serving), then from the repository root:

    ENGINE_BASE_URL=http://127.0.0.1:8000 uv run pytest -m engine engines/vllm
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


def _chat_stream(engine_base_url: str, model: str) -> str:
    """Send the request of ``_chat`` as a stream and join the text of its server-sent events."""
    payload = {"model": model, "messages": MESSAGES, "temperature": 0.0, "max_tokens": 16, "stream": True}
    request = urllib.request.Request(
        f"{engine_base_url}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    pieces = []
    with urllib.request.urlopen(request, timeout=60) as response:
        for line in response:
            data = line.decode().removeprefix("data: ").strip()
            if data and data != "[DONE]":
                pieces.extend(choice["delta"].get("content") or "" for choice in json.loads(data)["choices"])
    return "".join(pieces)


def test_prompt_tokens_match_tokenize_endpoint(engine_base_url: str, model: str) -> None:
    """The prompt length that a completion reports equals the count of the tokenize endpoint.

    The two numbers come from two code paths of the server, so the match is exact.
    """
    usage = _chat(engine_base_url, model)["usage"]
    tokenized = _post(f"{engine_base_url}/tokenize", {"model": model, "messages": MESSAGES})

    assert usage["prompt_tokens"] == tokenized["count"]
    assert usage["completion_tokens"] <= 16


def test_greedy_decode_repeats(engine_base_url: str, model: str) -> None:
    """Two identical requests at temperature 0 return the same text."""
    first = _chat(engine_base_url, model)["choices"][0]["message"]["content"]
    second = _chat(engine_base_url, model)["choices"][0]["message"]["content"]

    assert first == second


def test_stream_matches_non_stream(engine_base_url: str, model: str) -> None:
    """At temperature 0, the joined chunks of a stream equal the text of the same request without a stream.

    The stream path detokenizes the output in pieces, and the other path detokenizes it once.
    """
    assert _chat_stream(engine_base_url, model) == _chat(engine_base_url, model)["choices"][0]["message"]["content"]
