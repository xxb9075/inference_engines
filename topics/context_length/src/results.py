"""Turn the raw output of the context-length runs into one table: one row per prompt length.

The inputs are in the `raw/` directory of the sweep record:

- `ctx_<length>.json`: the result of `vllm bench serve` at one length, with the time of each request
- `sweep.json`: the start and the end of each length, and the memory plan of the server
- `metrics.csv`, `smi.csv`: the samples of `/metrics` and of `nvidia-smi` during the runs
- `load_<length>.json`: the optional load step with several long prompts at the same time
- `retrieval.jsonl`: the replies of the retrieval check (`retrieval.py`)
- `limit.json`: the prompts at the edge of `--max-model-len`

The output is `results.json` next to `raw/`. The figures, the records and the report read only that file.
Run from the repository root:

    uv run python -m topics.context_length.src.results --raw <raw dir>
"""

import argparse
import csv
import json
import statistics
from pathlib import Path
from typing import Any

from topics.attention.src.cost import RTX_4090_MEASURED
from topics.context_length.src.predict import predict
from topics.inference_basics.src.cost import TextConfig

L_MAX = 262_144


def relative(part: str) -> str:
    """A path below the current directory as a relative path, so that the file holds no home directory."""
    path = Path(part)
    return str(path.relative_to(Path.cwd())) if path.is_absolute() and path.is_relative_to(Path.cwd()) else part


def window(rows: list[dict[str, str]], start: float, end: float) -> list[dict[str, str]]:
    """The samples whose time is between `start` and `end`."""
    return [r for r in rows if start <= float(r["t"]) <= end]


def column(rows: list[dict[str, str]], name: str) -> list[float]:
    """The numbers of one column, without the empty cells."""
    return [float(r[name]) for r in rows if r.get(name, "") not in ("", "[N/A]")]


def spread(values: list[float]) -> dict[str, float]:
    """The median, the 10th and the 90th percentile, and the count of a list of numbers."""
    deciles = statistics.quantiles(values, n=10, method="inclusive")
    return {"median": statistics.median(values), "p10": deciles[0], "p90": deciles[-1], "n": len(values)}


def bench_row(path: Path) -> dict[str, Any]:
    """The times of one `vllm bench serve` result, in ms, with their spread over the requests."""
    data = json.loads(path.read_text())
    ttft = [1e3 * t for t in data["ttfts"]]
    tpot = [
        1e3 * (lat - t) / (n - 1)
        for lat, t, n in zip(data["latencies"], data["ttfts"], data["output_lens"], strict=False)
    ]
    e2el = [1e3 * t for t in data["latencies"]]
    prompt = statistics.median(data["input_lens"])
    return {
        "prompt": int(prompt),
        "requests": data["completed"],
        "failed": data["failed"],
        "output_tokens": statistics.median(data["output_lens"]),
        "ttft_ms": spread(ttft),
        "tpot_ms": spread(tpot),
        "e2el_ms": spread(e2el),
        "prefill_tok_s": prompt / (statistics.median(ttft) / 1e3),
        "decode_tok_s": 1e3 / statistics.median(tpot),
        "output_throughput": data["output_throughput"],
    }


def state_row(metrics: list[dict[str, str]], smi: list[dict[str, str]]) -> dict[str, Any]:
    """What the server and the GPU showed during one length."""
    kv = column(metrics, "vllm:kv_cache_usage_perc")
    first, last = metrics[0], metrics[-1]
    delta = {
        name: float(last[f"vllm:{name}"]) - float(first[f"vllm:{name}"])
        for name in ("num_preemptions_total", "prompt_tokens_cached_total", "prompt_tokens_total")
    }
    power = column(smi, "power.draw")
    return {
        "kv_use_max": max(kv),
        "running_max": max(column(metrics, "vllm:num_requests_running")),
        "waiting_max": max(column(metrics, "vllm:num_requests_waiting")),
        "preemptions": delta["num_preemptions_total"],
        "cached_prompt_tokens": delta["prompt_tokens_cached_total"],
        "prompt_tokens": delta["prompt_tokens_total"],
        "gpu_memory_mib_max": max(column(smi, "memory.used")),
        "power_w_median": statistics.median(power),
        "temperature_c_max": max(column(smi, "temperature.gpu")),
        "sm_clock_mhz_median": statistics.median(column(smi, "clocks.sm")),
    }


def load_detail(path: Path, metrics: list[dict[str, str]]) -> dict[str, Any]:
    """The time line of the load step: each request in the order of its first token, and the server state.

    `vllm bench serve` sends one test request before the timed run. The series starts after it: the timed run
    is the last `duration` seconds of the samples.

    Returns:
        `per_request`: TTFT and end-to-end latency in s. `series`: seconds from the start of the timed run, KV
        cache use in %, running requests, and waiting requests, one sample per second.
    """
    data = json.loads(path.read_text())
    per_request = sorted(({"ttft_s": t, "e2el_s": e} for t, e in zip(data["ttfts"], data["latencies"], strict=False)),
                         key=lambda r: r["ttft_s"])  # fmt: skip
    start = float(metrics[-1]["t"]) - data["duration"]
    metrics = [r for r in metrics if float(r["t"]) >= start]
    series, last = [], -1
    for r in metrics:
        second = int(float(r["t"]) - start)
        if second > last:
            last = second
            series.append([second, 100 * float(r["vllm:kv_cache_usage_perc"]),
                           float(r["vllm:num_requests_running"]), float(r["vllm:num_requests_waiting"])])  # fmt: skip
    return {"per_request": per_request, "series": series}


def retrieval_rows(path: Path) -> dict[int, dict[str, Any]]:
    """The retrieval score of each length: the found fraction per depth, and the checks of the replies."""
    by_length: dict[int, list[dict[str, Any]]] = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        by_length.setdefault(row["length"], []).append(row)
    table: dict[int, dict[str, Any]] = {}
    for length, rows in by_length.items():
        depths = sorted({r["depth"] for r in rows})
        table[length] = {
            "found": sum(r["found"] for r in rows) / len(rows),
            "found_by_depth": {
                str(d): sum(r["found"] for r in rows if r["depth"] == d) / sum(1 for r in rows if r["depth"] == d)
                for d in depths
            },
            "trials": len(rows),
            "prompt_tokens_median": statistics.median(r["prompt_tokens"] for r in rows),
            "empty": sum(1 for r in rows if not r["reply"].strip()),
            "cut": sum(1 for r in rows if r["finish_reason"] == "length"),
            "repeated": sum(1 for r in rows if r["repeated"] > 0.5),
            "replies": [r["reply"] for r in rows if not r["found"]][:3],
        }
    return table


def main() -> None:
    """Read the raw directory and write `results.json` next to it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True, help="raw directory of the sweep record")
    args = parser.parse_args()
    sweep = json.loads((args.raw / "sweep.json").read_text())
    metrics = list(csv.DictReader((args.raw / "metrics.csv").open()))
    smi = list(csv.DictReader((args.raw / "smi.csv").open()))
    retrieval_file = args.raw / "retrieval.jsonl"
    retrieval = retrieval_rows(retrieval_file) if retrieval_file.exists() else {}
    points: list[dict[str, Any]] = []
    load: dict[str, Any] | None = None
    for span in sweep["spans"]:
        row = {**bench_row(args.raw / f"{span['name']}.json"), "length": span["length"]}
        row["state"] = state_row(window(metrics, span["start"], span["end"]), window(smi, span["start"], span["end"]))
        if span["name"].startswith("load_"):
            load = {
                **row,
                **load_detail(args.raw / f"{span['name']}.json", window(metrics, span["start"], span["end"])),
            }
            continue
        row["fraction_of_max"] = span["length"] / L_MAX
        row["retrieval"] = retrieval.get(span["length"])
        points.append(row)
    base = points[0]
    for row in points:
        guess = predict(
            row["length"], base["length"], base["ttft_ms"]["median"], base["tpot_ms"]["median"],
            TextConfig(), RTX_4090_MEASURED,
        )  # fmt: skip
        row["predicted"] = {"ttft_ms": guess.ttft_ms, "tpot_ms": guess.tpot_ms, "kv_use": guess.kv_use,
                            "fit": guess.fit, "blocks": guess.blocks, "attention_share": guess.attention_share}  # fmt: skip
        row["ratio_to_base"] = {
            "ttft": row["ttft_ms"]["median"] / base["ttft_ms"]["median"],
            "tpot": row["tpot_ms"]["median"] / base["tpot_ms"]["median"],
        }
    extras = {}
    for name in ("limit.json", "kernels.json"):
        if (args.raw / name).exists():
            extras[name.removesuffix(".json")] = json.loads((args.raw / name).read_text())
    server = {**sweep["server"], "command": [relative(part) for part in sweep["server"]["command"]]}
    result = {"server": server, "points": points, "load": load, **extras}
    (args.raw.parent / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps([{k: r[k] for k in ("length", "ratio_to_base")} for r in points], indent=1))


if __name__ == "__main__":
    main()
