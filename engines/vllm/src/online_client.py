"""Send one request of each kind to a running ``vllm serve`` through the OpenAI Python SDK.

Start the server first (``engines/vllm/doc/entrypoints.md``, Online serving). The ``openai`` package is in the
vLLM environment, so the script runs with that Python. From the repository root:

    engines/vllm/env/.venv/bin/python engines/vllm/src/online_client.py --mode chat
    engines/vllm/env/.venv/bin/python engines/vllm/src/online_client.py --mode stream

Modes:
    chat        /v1/chat/completions, one reply and its usage
    stream      the same request as a stream: time to the first token and the time between chunks
    completion  /v1/completions: raw text, no chat template
    json        a reply constrained by a JSON schema (structured outputs)
    thinking    enable_thinking in the chat template; with --reasoning-parser on the server the
                reasoning comes back in a separate field
"""

import argparse
import itertools
import json
import time
from typing import Any

from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam

QUESTION = "In one sentence, what is a KV cache in LLM inference?"

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {"term": {"type": "string"}, "definition": {"type": "string"}},
    "required": ["term", "definition"],
}


def parse_args() -> argparse.Namespace:
    """Parse the command line.

    Returns:
        The parsed arguments.
    """
    parser = argparse.ArgumentParser(description="Send one request of each kind to a running vllm serve.")
    parser.add_argument("--mode", choices=["chat", "stream", "completion", "json", "thinking"], default="chat")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--max-tokens", type=int, default=128)
    return parser.parse_args()


def chat(client: OpenAI, model: str, max_tokens: int, **extra: Any) -> None:
    """Send one chat completion and print the reply, the reasoning if any, and the usage.

    Args:
        client: The OpenAI client of the server.
        model: The name that the server serves.
        max_tokens: The limit of generated tokens.
        **extra: Fields that the OpenAI API does not define, sent in the body as they are (``extra_body``).
    """
    messages: list[ChatCompletionMessageParam] = [{"role": "user", "content": QUESTION}]
    response = client.chat.completions.create(
        model=model, messages=messages, max_tokens=max_tokens, temperature=0.0, extra_body=extra or None
    )
    message = response.choices[0].message
    reasoning = getattr(message, "reasoning", None)
    if reasoning:
        print(f"reasoning: {reasoning.strip()}")
    print(f"content: {(message.content or '').strip()}")
    print(f"finish_reason: {response.choices[0].finish_reason}, usage: {response.usage}")


def stream(client: OpenAI, model: str, max_tokens: int) -> None:
    """Stream one chat completion and print the time to the first token and the time between chunks.

    Args:
        client: The OpenAI client of the server.
        model: The name that the server serves.
        max_tokens: The limit of generated tokens.
    """
    start = time.perf_counter()
    arrivals: list[float] = []
    pieces: list[str] = []
    for chunk in client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": QUESTION}],
        max_tokens=max_tokens,
        temperature=0.0,
        stream=True,
        stream_options={"include_usage": True},
    ):
        if chunk.choices and chunk.choices[0].delta.content:
            arrivals.append(time.perf_counter())
            pieces.append(chunk.choices[0].delta.content)
        if chunk.usage:
            print(f"usage: {chunk.usage}")
    print(f"content: {''.join(pieces).strip()}")
    gaps = [later - earlier for earlier, later in itertools.pairwise(arrivals)]
    print(f"{len(arrivals)} chunks, first after {1000 * (arrivals[0] - start):.1f} ms, ", end="")
    print(f"mean gap {1000 * sum(gaps) / len(gaps):.2f} ms")


def completion(client: OpenAI, model: str, max_tokens: int) -> None:
    """Complete a raw text prompt. The server applies no chat template.

    Args:
        client: The OpenAI client of the server.
        model: The name that the server serves.
        max_tokens: The limit of generated tokens.
    """
    prompt = "The KV cache of a transformer decoder stores"
    response = client.completions.create(model=model, prompt=prompt, max_tokens=max_tokens, temperature=0.0)
    print(f"text: {prompt}{response.choices[0].text}")
    print(f"finish_reason: {response.choices[0].finish_reason}, usage: {response.usage}")


def structured(client: OpenAI, model: str, max_tokens: int) -> None:
    """Ask for a reply that matches a JSON schema, and parse it.

    Args:
        client: The OpenAI client of the server.
        model: The name that the server serves.
        max_tokens: The limit of generated tokens.
    """
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": QUESTION + " Reply in JSON."}],
        max_tokens=max_tokens,
        temperature=0.0,
        response_format={"type": "json_schema", "json_schema": {"name": "answer", "schema": ANSWER_SCHEMA}},
    )
    print(json.dumps(json.loads(response.choices[0].message.content or ""), indent=2))


def main() -> None:
    """Ask the server for the name of its model, then send the request of the selected mode."""
    args = parse_args()
    client = OpenAI(base_url=args.base_url, api_key="EMPTY")
    model = client.models.list().data[0].id
    if args.mode == "chat":
        chat(client, model, args.max_tokens)
    elif args.mode == "stream":
        stream(client, model, args.max_tokens)
    elif args.mode == "completion":
        completion(client, model, args.max_tokens)
    elif args.mode == "json":
        structured(client, model, args.max_tokens)
    else:
        chat(client, model, max(args.max_tokens, 1024), chat_template_kwargs={"enable_thinking": True})


if __name__ == "__main__":
    main()
