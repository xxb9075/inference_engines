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


def _stream_chunks(engine_base_url: str, model: str) -> list[dict[str, Any]]:
    """Send one chat request as a stream with a usage chunk, and return the JSON of each server-sent event."""
    payload = {
        "model": model,
        "messages": MESSAGES,
        "temperature": 0.0,
        "max_tokens": 64,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    request = urllib.request.Request(
        f"{engine_base_url}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    chunks = []
    with urllib.request.urlopen(request, timeout=60) as response:
        for line in response:
            data = line.decode().removeprefix("data: ").strip()
            if data and data != "[DONE]":
                chunks.append(json.loads(data))
    return chunks


def test_stream_has_role_text_finish_and_usage_chunks(engine_base_url: str, model: str) -> None:
    """A stream is one role chunk, the text chunks, one finish chunk, and one usage chunk, in this order.

    The role chunk has no text, and the usage chunk has no choice. Each text chunk carries one token or more,
    so the count of the text chunks is not larger than ``completion_tokens``.
    """
    chunks = _stream_chunks(engine_base_url, model)
    first, body, finish, usage_chunk = chunks[0], chunks[1:-2], chunks[-2], chunks[-1]

    assert first["choices"][0]["delta"]["role"] == "assistant"
    assert not first["choices"][0]["delta"].get("content")
    assert all(chunk["choices"][0]["finish_reason"] is None for chunk in [first, *body])
    assert finish["choices"][0]["finish_reason"] in ("stop", "length")
    assert usage_chunk["choices"] == []

    usage = usage_chunk["usage"]
    text_chunks = [chunk for chunk in body if chunk["choices"][0]["delta"].get("content")]
    assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]
    assert 0 < len(text_chunks) <= usage["completion_tokens"]


def test_same_seed_repeats_a_sampled_reply(engine_base_url: str, model: str) -> None:
    """At temperature 0.8, two requests with the same seed return the same text.

    The sampler takes its random numbers from the seed of the request and the position of the token,
    so a sampled reply does not depend on the requests before it.
    """
    payload = {"model": model, "messages": MESSAGES, "temperature": 0.8, "seed": 7, "max_tokens": 24}
    first = _post(f"{engine_base_url}/v1/chat/completions", payload)["choices"][0]["message"]["content"]
    second = _post(f"{engine_base_url}/v1/chat/completions", payload)["choices"][0]["message"]["content"]

    assert first
    assert first == second


def test_server_answers_after_a_closed_stream(engine_base_url: str, model: str) -> None:
    """A client that closes its stream early does not block the next request.

    The server aborts the request of the closed stream, and the engine removes it from its batch.
    """
    payload = {"model": model, "messages": MESSAGES, "temperature": 0.0, "max_tokens": 256, "stream": True}
    request = urllib.request.Request(
        f"{engine_base_url}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        for _ in range(4):
            response.readline()

    choice = _chat(engine_base_url, model)["choices"][0]
    assert choice["message"]["content"]
    assert choice["finish_reason"] in ("stop", "length")
