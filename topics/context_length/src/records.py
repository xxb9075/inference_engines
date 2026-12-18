"""Write one profile record per prompt length from `results.json`, in the format of the `profile-ai` records.

A record holds the question, the platform, the workload, the protocol and the measured numbers of one
prompt length. The numbers come from `results.json` (`results.py`). The platform and the protocol come
from the arguments and from the fixed values below, because they are the same for each length. The record
of each length is `<profiles>/<date>_vllm_context_<length>/record.json`. The raw output stays in the raw
directory of the sweep, and each record names its files.

Run from the repository root:

    uv run python -m topics.context_length.src.records --results <results.json> --profiles <dir>
"""

import argparse
import json
from pathlib import Path
from typing import Any

PLATFORM = {
    "device": "NVIDIA GeForce RTX 4090 (GPU 1 of 2), 24,564 MiB, compute capability 8.9, power limit 450 W",
    "processors": ["RTX 4090", "Ryzen 9 9950X (host)"],
    "sdk_versions": {
        "driver": "580.196.07 (CUDA 13.0)",
        "torch": "2.14.0+cu130",
        "flashinfer": "0.7.6.post1",
        "vllm": "0.35.0+precompiled",
    },
    "tool_versions": {"vllm bench serve": "0.35.0 at the pin", "nvidia-smi": "580.196.07"},
}
MODEL = "Qwen/Qwen3.5-2B at revision 15852e8c16360a2fea060d615a32b45270f8a8fc"


def record(point: dict[str, Any], results: dict[str, Any], date: str, commit: str, raw: str) -> dict[str, Any]:
    """The record of one prompt length, or of the load step when `point` is the `load` entry."""
    length = point["length"]
    state = point["state"]
    is_load = "per_request" in point
    name = f"load_{length}" if is_load else f"ctx_{length}"
    concurrency, prompts, warmups = (point["requests"], point["requests"], 0) if is_load else (1, 20, 5)
    summary = [
        ("ttft", point["ttft_ms"], "ms"),
        ("tpot", point["tpot_ms"], "ms"),
        ("request latency", point["e2el_ms"], "ms"),
    ]
    rows: list[dict[str, Any]] = [
        {"name": name_, "value": round(v["median"], 3), "unit": unit, "statistic": "median",
         "spread": f"P10 {v['p10']:.3f}, P90 {v['p90']:.3f}, n {v['n']}", "kind": "device",
         "source_file": f"{raw}/{name}.json"}
        for name_, v, unit in summary
    ]  # fmt: skip
    rows += [
        {"name": "prefill tokens per second", "value": round(point["prefill_tok_s"], 1), "unit": "token/s",
         "statistic": "prompt length / median TTFT", "kind": "device", "source_file": f"{raw}/{name}.json"},
        {"name": "output token throughput", "value": round(point["output_throughput"], 2), "unit": "token/s",
         "statistic": "mean over the run", "kind": "device", "source_file": f"{raw}/{name}.json"},
        {"name": "KV cache use, peak", "value": round(100 * state["kv_use_max"], 3), "unit": "%",
         "statistic": "max of 4 samples per second", "kind": "device", "source_file": f"{raw}/metrics.csv"},
        {"name": "GPU memory in use, peak", "value": state["gpu_memory_mib_max"], "unit": "MiB",
         "statistic": "max of 1 sample per second", "kind": "device", "source_file": f"{raw}/smi.csv"},
        {"name": "board power", "value": state["power_w_median"], "unit": "W",
         "statistic": "median of 1 sample per second", "kind": "device", "source_file": f"{raw}/smi.csv"},
        {"name": "preemptions", "value": state["preemptions"], "unit": "count", "statistic": "delta of the counter",
         "kind": "device", "source_file": f"{raw}/metrics.csv"},
        {"name": "cached prompt tokens", "value": state["cached_prompt_tokens"], "unit": "token",
         "statistic": "delta of the counter", "kind": "device", "source_file": f"{raw}/metrics.csv"},
    ]  # fmt: skip
    if is_load:
        rows += [
            {"name": "requests running, peak", "value": state["running_max"], "unit": "count", "statistic": "max",
             "kind": "device", "source_file": f"{raw}/metrics.csv"},
            {"name": "requests waiting, peak", "value": state["waiting_max"], "unit": "count", "statistic": "max",
             "kind": "device", "source_file": f"{raw}/metrics.csv"},
        ]  # fmt: skip
        question = (f"What does the server do with {point['requests']} prompts of {length:,} tokens that arrive at "
                    "the same time: how many run together, how long does each wait, and how full is the KV pool?")  # fmt: skip
    else:
        question = (f"How do TTFT, TPOT and the KV cache use of one request change when the prompt grows to "
                    f"{length:,} tokens ({100 * point['fraction_of_max']:.1f} % of the maximum context)?")  # fmt: skip
    server = " ".join(results["server"]["command"][1:]) if results["server"]["command"] else ""
    return {
        "run": {
            "run_id": f"{date.replace('-', '')}_vllm_context_{'load_' if is_load else ''}{length}",
            "date": date,
            "commit": commit,
            "question": question,
            "level": "system",
            "stages": [1, 5],
        },
        "platform": PLATFORM,
        "workload": {
            "model": MODEL,
            "binary_checksum": "",
            "precision": "bfloat16 weights and KV cache",
            "input_set": f"random token prompts of {length} tokens, seed {length}, vllm bench serve dataset 'random'",
            "configuration": {
                "server": f"vllm {server}",
                "benchmark": f"vllm bench serve --backend vllm --dataset-name random --random-input-len {length} "
                f"--random-output-len 256 --random-range-ratio 0 --num-prompts {prompts} --max-concurrency {concurrency} "
                f"--num-warmups {warmups} --temperature 0 --seed {length}",
            },
        },
        "protocol": {
            "instruments": [
                {"stage": 1, "tool": "vllm bench serve", "kind": "device", "mode": "client clock, streamed replies"},
                {"stage": 5, "tool": "/metrics of the server", "kind": "device", "mode": "polled every 0.25 s"},
                {"stage": 5, "tool": "nvidia-smi", "kind": "device", "mode": "polled every 1 s"},
            ],
            "confirmed_by_user": True,
            "run_type": "warm burst",
            "state": "warm: the server served each shorter length before this one, weights and kernels cached",
            "warmup": warmups,
            "repeats": point["requests"],
            "statistic": "median",
            "device_state": {
                "power_limit_w": 450,
                "temperature_c_max": state["temperature_c_max"],
                "sm_clock_mhz_median": state["sm_clock_mhz_median"],
                "other_load": "none on GPU 1",
            },
            "deviations": [
                (
                    "No parity record exists. The weights are bfloat16 as shipped, and the accuracy gate of the "
                    "study is the retrieval check in results.json, not an evaluate-ai-parity record."
                ),
                "The poll of /metrics sends 4 requests per second to the API server during the run.",
            ],
        },
        "summary": rows,
        "raw": [
            f"{raw}/{name}.json",
            f"{raw}/{name}.txt",
            f"{raw}/metrics.csv",
            f"{raw}/smi.csv",
            f"{raw}/serve.log",
            f"{raw}/sweep.json",
        ],
    }


def main() -> None:
    """Write the record of each prompt length."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True, help="results.json of the sweep")
    parser.add_argument("--profiles", type=Path, required=True, help="the profiles directory of the records")
    parser.add_argument("--date", default="2026-12-18", help="date of the run")
    parser.add_argument("--commit", default="4cc0dd4cb9", help="pin of the engine")
    args = parser.parse_args()
    results = json.loads(args.results.read_text())
    raw = f"../{args.results.parent.name}/raw"
    for point in [*results["points"], *([results["load"]] if results.get("load") else [])]:
        data = record(point, results, args.date, args.commit, raw)
        out = args.profiles / data["run"]["run_id"] / "record.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(data, indent=2) + "\n")
        print(out)


if __name__ == "__main__":
    main()
