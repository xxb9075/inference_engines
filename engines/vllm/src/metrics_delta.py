"""Print what the latency histograms of a vLLM server counted between two reads of `/metrics`.

vLLM measures the time to the first token, the time between two tokens, and the time of a whole request
itself, and it publishes them as Prometheus histograms. The script reads two saved copies of `/metrics`
and prints the count, the sum, and the mean of each histogram for the requests between the two reads.
It also prints how many prompt tokens came from the prefix cache. From the repository root:

    curl -s http://127.0.0.1:8000/metrics > before.txt
    # send the requests
    curl -s http://127.0.0.1:8000/metrics > after.txt
    python3 engines/vllm/src/metrics_delta.py before.txt after.txt
"""

import argparse
import re
from pathlib import Path

HISTOGRAMS = (
    "time_to_first_token_seconds",
    "inter_token_latency_seconds",
    "request_queue_time_seconds",
    "request_prefill_time_seconds",
    "request_decode_time_seconds",
    "e2e_request_latency_seconds",
)
COUNTERS = ("prompt_tokens_total", "prompt_tokens_cached_total", "generation_tokens_total")
LINE = re.compile(r"^vllm:(\w+?)(?:\{[^}]*\})? ([0-9.e+-]+)$")


def read_metrics(path: Path) -> dict[str, float]:
    """Read the samples of one `/metrics` copy that have no bucket label. Samples of one name are added."""
    values: dict[str, float] = {}
    for line in path.read_text().splitlines():
        match = LINE.match(line)
        if match and "_bucket" not in match.group(1):
            values[match.group(1)] = values.get(match.group(1), 0.0) + float(match.group(2))
    return values


def main() -> None:
    """Print the difference of the latency histograms and of the token counters."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    args = parser.parse_args()
    before, after = read_metrics(args.before), read_metrics(args.after)

    print(f"{'histogram':32s} {'count':>6s} {'sum s':>10s} {'mean ms':>9s}")
    for name in HISTOGRAMS:
        count = after[f"{name}_count"] - before[f"{name}_count"]
        total = after[f"{name}_sum"] - before[f"{name}_sum"]
        mean = f"{total / count * 1e3:9.3f}" if count else f"{'':>9s}"
        print(f"{name:32s} {count:>6.0f} {total:>10.5f} {mean}")
    for name in COUNTERS:
        print(f"{name:32s} {after[name] - before[name]:>6.0f}")


if __name__ == "__main__":
    main()
