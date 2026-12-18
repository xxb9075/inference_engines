"""Ask a running server for a fact hidden at a depth of a long prompt, at each prompt length, and score it.

The prompts come from `needle.py`. The script sends each prompt as one chat request to the
OpenAI-compatible API of a server, at temperature 0 and with thinking off, and writes one JSON line per
request: the length, the depth, the reply, the finish reason, the score, and the repeat fraction. It needs
no engine package, so the same prompts can go to vLLM and to llama.cpp. The token count of a prompt comes
from the `/tokenize` endpoint of vLLM.

Start a server first (`engines/vllm/doc/architecture.md`, Online serving). Run from the repository root:

    uv run python -m topics.context_length.src.retrieval --url http://127.0.0.1:8000 --out retrieval.jsonl
"""

import argparse
import json
import time
import urllib.request
from pathlib import Path
from typing import Any

from topics.context_length.src.needle import Messages, build_prompt, found, repeated_fraction

LENGTHS = [1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 196608, 260096]
DEPTHS = [0.1, 0.5, 0.9]
THINKING_OFF = {"enable_thinking": False}


def post(url: str, path: str, body: dict[str, Any], timeout: float = 900.0) -> dict[str, Any]:
    """Send one JSON request and return the JSON reply."""
    request = urllib.request.Request(
        url + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=timeout) as reply:
        return json.loads(reply.read())


def model_id(url: str) -> str:
    """Return the id of the one model that the server serves."""
    with urllib.request.urlopen(url + "/v1/models", timeout=10) as reply:
        return json.loads(reply.read())["data"][0]["id"]


def ask(url: str, model: str, messages: Messages, max_tokens: int) -> dict[str, Any]:
    """Send one chat request at temperature 0 with thinking off, and return the reply and its timing."""
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0,
        "chat_template_kwargs": THINKING_OFF,
    }
    start = time.perf_counter()
    reply = post(url, "/v1/chat/completions", body)
    choice = reply["choices"][0]
    return {
        "reply": choice["message"]["content"] or "",
        "finish_reason": choice["finish_reason"],
        "prompt_tokens": reply["usage"]["prompt_tokens"],
        "completion_tokens": reply["usage"]["completion_tokens"],
        "seconds": time.perf_counter() - start,
    }


def main() -> None:
    """Build and send each prompt of the grid of lengths, depths and seeds."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="base URL of the server")
    parser.add_argument("--out", type=Path, required=True, help="JSON lines file of the results")
    parser.add_argument("--lengths", type=int, nargs="*", default=LENGTHS, help="largest prompt lengths in tokens")
    parser.add_argument("--depths", type=float, nargs="*", default=DEPTHS, help="places of the needle, 0 to 1")
    parser.add_argument("--seeds", type=int, default=3, help="prompts per length and depth, each with its own log")
    parser.add_argument("--max-tokens", type=int, default=64, help="largest reply in tokens")
    args = parser.parse_args()
    model = model_id(args.url)

    def count_tokens(messages: Messages) -> int:
        body = {"model": model, "messages": messages, "add_generation_prompt": True}
        return post(args.url, "/tokenize", {**body, "chat_template_kwargs": THINKING_OFF})["count"]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as sink:
        for length in args.lengths:
            for seed in range(args.seeds):
                for depth in args.depths:
                    prompt = build_prompt(length, depth, seed=1000 * seed + length, count_tokens=count_tokens)
                    result = ask(args.url, model, prompt.messages, args.max_tokens)
                    row = {
                        "length": length,
                        "depth": depth,
                        "seed": seed,
                        "code": prompt.needle.code,
                        "found": found(result["reply"], prompt.needle),
                        "repeated": round(repeated_fraction(result["reply"]), 3),
                        **result,
                    }
                    sink.write(json.dumps(row) + "\n")
                    sink.flush()
                    print(json.dumps({k: v for k, v in row.items() if k != "reply"}), flush=True)


if __name__ == "__main__":
    main()
