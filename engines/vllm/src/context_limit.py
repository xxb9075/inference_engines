"""Send prompts at the edge of `--max-model-len` and record what the server does with each one.

Each prompt is a list of random token ids, sent to `/v1/completions`, so its length is exact. The script
records the HTTP status, the error message, the finish reason, and the count of reply tokens. It shows
where vLLM rejects a prompt and where it cuts the reply short (`vllm/entrypoints/serve/utils/api_utils.py`,
`get_max_tokens`).

Start a server with `--max-model-len 262144` first. Run from the repository root:

    engines/vllm/env/.venv/bin/python engines/vllm/src/context_limit.py --out limit.json
"""

import argparse
import json
import random
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from catalog import model_ref

# (prompt tokens, max_tokens): a prompt that leaves room, one that leaves less room than max_tokens,
# one at the limit, and one above it.
CASES = [(260_096, 256), (262_000, 256), (262_144, 256), (262_145, 256)]


def complete(url: str, model: str, length: int, max_tokens: int, seed: int) -> dict[str, Any]:
    """Send one completion request with `length` random token ids, and return what came back."""
    rng = random.Random(seed)
    body = {
        "model": model,
        "prompt": [rng.randrange(1000, 100_000) for _ in range(length)],
        "max_tokens": max_tokens,
        "temperature": 0,
        "ignore_eos": True,
    }
    request = urllib.request.Request(
        f"{url}/v1/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=900) as reply:
            data = json.loads(reply.read())
        return {
            "status": 200,
            "finish_reason": data["choices"][0]["finish_reason"],
            "prompt_tokens": data["usage"]["prompt_tokens"],
            "completion_tokens": data["usage"]["completion_tokens"],
        }
    except urllib.error.HTTPError as error:
        return {"status": error.code, "error": json.loads(error.read()).get("error", {}).get("message", "")}


def main() -> None:
    """Send each case of `CASES` and write the results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="base URL of the server")
    parser.add_argument("--out", type=Path, required=True, help="JSON file of the results")
    args = parser.parse_args()
    model, _ = model_ref()
    results = []
    for index, (length, max_tokens) in enumerate(CASES):
        row = {"length": length, "max_tokens": max_tokens, **complete(args.url, model, length, max_tokens, index)}
        results.append(row)
        print(json.dumps(row), flush=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
