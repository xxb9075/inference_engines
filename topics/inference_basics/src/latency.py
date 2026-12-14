"""Measure the three numbers of a text reply on a running server: TTFT, TPOT, and the token throughput.

The client sends completion requests as streams to the OpenAI-compatible API of one server and writes the
time of each chunk. It uses only the standard library, and it imports no engine. A prompt is a list of
common English words in a random order, so two prompts share no long prefix that a server can cache.
Start a server first (e.g. `engines/vllm/doc/architecture.md`, Online serving). Run from the repository root:

    uv run python -m topics.inference_basics.src.latency prompt --lengths 16 64 256 1024 --out prompt.json
    uv run python -m topics.inference_basics.src.latency batch --batches 1 2 4 8 --out batch.json

Modes:
    prompt  one request at a time, for each prompt length: TTFT and TPOT against the length
    batch   B requests that start together, for each B: the time of one step and the tokens per second
"""

import argparse
import http.client
import json
import random
import statistics
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.parse import urlsplit

# Common words. Each one is one token for the tokenizer of the Qwen models, also after a space, so a
# prompt of n words has n tokens there. The reply of the server gives the real count in each case.
WORDS = [
    "the",
    "of",
    "and",
    "to",
    "in",
    "is",
    "that",
    "it",
    "for",
    "was",
    "on",
    "are",
    "as",
    "with",
    "his",
    "they",
    "at",
    "be",
    "this",
    "from",
    "have",
    "or",
    "one",
    "had",
    "by",
    "but",
    "not",
    "what",
    "all",
    "were",
    "we",
    "when",
    "your",
    "can",
    "said",
    "there",
    "use",
    "an",
    "each",
    "which",
    "she",
    "do",
    "how",
    "their",
    "if",
    "will",
    "up",
    "other",
    "about",
    "out",
    "many",
    "then",
    "them",
    "these",
    "so",
    "some",
    "her",
    "would",
    "make",
    "like",
    "him",
    "into",
    "time",
    "has",
    "look",
    "two",
    "more",
    "write",
    "go",
    "see",
    "number",
    "no",
    "way",
    "could",
    "people",
    "my",
    "than",
    "first",
    "water",
    "been",
    "call",
    "who",
    "its",
    "now",
    "find",
    "long",
    "down",
    "day",
    "did",
    "get",
    "come",
    "made",
    "may",
    "part",
]


@dataclass(frozen=True)
class Timing:
    """The times of one request, in seconds."""

    prompt_tokens: int
    new_tokens: int
    ttft: float
    tpot: float
    total: float
    chunks: int


def make_prompt(words: int, seed: int) -> str:
    """Return `words` common words in an order that the seed and the length fix.

    The length is part of the seed. With the seed alone, a long prompt starts with the short prompt of
    the same seed, and a server with a prefix cache then computes only the rest of the long prompt.
    """
    return " ".join(random.Random(f"{seed}:{words}").choices(WORDS, k=words))


def parse_sse_line(line: bytes) -> dict | None:
    """Return the JSON object of one line of a server-sent event stream, or None for any other line."""
    text = line.decode().strip()
    if not text.startswith("data:"):
        return None
    payload = text[len("data:") :].strip()
    return None if payload == "[DONE]" else json.loads(payload)


def summarize(sent: float, text_times: list[float], prompt_tokens: int, new_tokens: int) -> Timing:
    """Turn the clock values of one stream into its three times.

    Args:
        sent: The clock value just before the client sent the request.
        text_times: The clock value of each chunk that held text.
        prompt_tokens: The prompt tokens that the server counted.
        new_tokens: The new tokens that the server counted.

    Returns:
        TTFT is the time to the first text. TPOT is the time from the first text to the last text, divided
        by the `new_tokens - 1` tokens that came after the first one.
    """
    first, last = text_times[0], text_times[-1]
    tpot = (last - first) / (new_tokens - 1) if new_tokens > 1 else 0.0
    return Timing(prompt_tokens, new_tokens, first - sent, tpot, last - sent, len(text_times))


def stream_completion(
    base_url: str, model: str, prompt: str, new_tokens: int, start: threading.Barrier | None = None
) -> Timing:
    """Send one completion request as a stream and time its chunks.

    Args:
        base_url: The server, e.g. `http://127.0.0.1:8000`.
        model: The model name that the server serves.
        prompt: The text of the prompt. The server adds no chat template to it.
        new_tokens: The exact count of new tokens. `ignore_eos` stops the server from an earlier end.
        start: When given, the request waits here until all requests of its batch are ready.

    Returns:
        The times of the request.
    """
    url = urlsplit(base_url)
    body = json.dumps(
        {
            "model": model,
            "prompt": prompt,
            "max_tokens": new_tokens,
            "temperature": 0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "ignore_eos": True,
        }
    )
    connection = http.client.HTTPConnection(url.hostname or "127.0.0.1", url.port or 80, timeout=600)
    connection.connect()
    if start is not None:
        start.wait()
    sent = time.perf_counter()
    connection.request("POST", "/v1/completions", body, {"Content-Type": "application/json"})
    response = connection.getresponse()
    if response.status != 200:
        raise RuntimeError(f"HTTP {response.status}: {response.read()[:300]!r}")
    text_times: list[float] = []
    usage: dict = {}
    while line := response.readline():
        now = time.perf_counter()
        event = parse_sse_line(line)
        if event is None:
            continue
        if event.get("usage"):
            usage = event["usage"]
        if any(choice.get("text") for choice in event.get("choices", [])):
            text_times.append(now)
    connection.close()
    return summarize(sent, text_times, usage["prompt_tokens"], usage["completion_tokens"])


def run_batch(base_url: str, model: str, prompts: list[str], new_tokens: int) -> tuple[list[Timing], float]:
    """Send one request per prompt at the same moment. Return the times and the tokens per second.

    The throughput counts the tokens after the first one of each request, over the time in which all
    requests of the batch were in their decode phase.
    """
    start = threading.Barrier(len(prompts))
    results: list[Timing | None] = [None] * len(prompts)

    def work(index: int) -> None:
        results[index] = stream_completion(base_url, model, prompts[index], new_tokens, start)

    threads = [threading.Thread(target=work, args=(index,)) for index in range(len(prompts))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    timings = [timing for timing in results if timing is not None]
    if len(timings) != len(prompts):
        raise RuntimeError("a request of the batch failed")
    step = statistics.median(timing.tpot for timing in timings)
    return timings, len(timings) / step


def median_ms(values: list[float]) -> str:
    """Format the median and the range of a list of seconds as milliseconds."""
    return f"{statistics.median(values) * 1e3:8.2f} ({min(values) * 1e3:.2f} to {max(values) * 1e3:.2f})"


def prompt_sweep(args: argparse.Namespace) -> list[dict]:
    """Time one request at a time for each prompt length, after the warm-up requests of that length."""
    rows = []
    print(f"{'words':>6s} {'P':>6s} {'N':>4s} {'TTFT ms, median (range)':>30s} {'TPOT ms, median (range)':>30s}")
    for words in args.lengths:
        seeds = range(args.seed, args.seed + args.warm_up + args.repeats)
        timings = [
            stream_completion(args.base_url, args.model, make_prompt(words, seed), args.new_tokens) for seed in seeds
        ]
        kept = timings[args.warm_up :]
        ttft, tpot = [t.ttft for t in kept], [t.tpot for t in kept]
        print(
            f"{words:>6d} {kept[0].prompt_tokens:>6d} {kept[0].new_tokens:>4d} {median_ms(ttft):>30s} {median_ms(tpot):>30s}"
        )
        rows.append({"words": words, "requests": [asdict(t) for t in kept]})
    return rows


def batch_sweep(args: argparse.Namespace) -> list[dict]:
    """Time B requests that start together, for each B, after one warm-up batch of that size."""
    rows = []
    print(f"{'B':>4s} {'P':>5s} {'N':>4s} {'step ms, median (range)':>30s} {'tokens/s':>10s} {'TTFT ms, median':>16s}")
    seed = args.seed
    for batch in args.batches:
        timings: list[Timing] = []
        steps: list[float] = []
        rates: list[float] = []
        firsts: list[float] = []
        runs = []
        for run in range(args.warm_up + args.repeats):
            prompts = [make_prompt(args.words, seed + index) for index in range(batch)]
            seed += batch
            timings, rate = run_batch(args.base_url, args.model, prompts, args.new_tokens)
            if run < args.warm_up:
                continue
            steps.append(statistics.median(t.tpot for t in timings))
            rates.append(rate)
            firsts.append(statistics.median(t.ttft for t in timings))
            runs.append({"tokens_per_s": rate, "requests": [asdict(t) for t in timings]})
        print(
            f"{batch:>4d} {timings[0].prompt_tokens:>5d} {timings[0].new_tokens:>4d} {median_ms(steps):>30s} "
            f"{statistics.median(rates):>10.0f} {statistics.median(firsts) * 1e3:>16.2f}"
        )
        rows.append({"batch": batch, "runs": runs})
    return rows


def main() -> None:
    """Run one sweep and write its raw times as JSON."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["prompt", "batch"])
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="Qwen/Qwen3.5-2B")
    parser.add_argument(
        "--lengths", type=int, nargs="+", default=[16, 64, 256, 1024], help="prompt mode: words per prompt"
    )
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 2, 4, 8], help="batch mode: requests per batch")
    parser.add_argument("--words", type=int, default=32, help="batch mode: words per prompt")
    parser.add_argument("--new-tokens", type=int, default=64)
    parser.add_argument("--warm-up", type=int, default=2, help="requests or batches that are sent and not counted")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, help="write the raw times to this JSON file")
    args = parser.parse_args()

    rows = prompt_sweep(args) if args.mode == "prompt" else batch_sweep(args)
    if args.out:
        settings = {key: value for key, value in vars(args).items() if key != "out"}
        args.out.write_text(json.dumps({"settings": settings, "rows": rows}, indent=1) + "\n")


if __name__ == "__main__":
    main()
