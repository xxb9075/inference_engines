"""Run `vllm bench serve` at each prompt length on one server, and sample the server state during the runs.

One server of the pinned Qwen3.5-2B on GPU 1 serves every length, so the pool of KV blocks is the same for
each point. For each length the script runs one `vllm bench serve` with random token prompts, a fixed
reply of 256 tokens, one request at a time, 5 warm-up requests and 20 measured requests. Each length has
its own seed, so no prompt starts with the tokens of another prompt and the prefix cache cannot help.
A thread samples `/metrics` (KV cache use, running and waiting requests, preemptions, cached prompt
tokens) every 0.25 s and `nvidia-smi` (memory, power, temperature, clock) every 1 s.

After the sweep, an optional load step sends a few long prompts at the same time and shows how many
requests the KV pool holds at once.

Run from the repository root::

    engines/vllm/env/.venv/bin/python engines/vllm/src/context_sweep.py --out <dir>
"""

import argparse
import csv
import json
import os
import subprocess
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

from catalog import model_ref
from serve_lib import VLLM, VllmServer

# The prompt lengths of the sweep. The last one leaves 2,048 tokens of the 262,144 for the reply.
LENGTHS = [1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 196608, 260096]
SERVER_FLAGS = ["--max-model-len", "262144"]
GAUGES = (
    "vllm:kv_cache_usage_perc",
    "vllm:num_requests_running",
    "vllm:num_requests_waiting",
    "vllm:num_preemptions_total",
    "vllm:prompt_tokens_cached_total",
    "vllm:prompt_tokens_total",
)
SMI_FIELDS = "memory.used,power.draw,temperature.gpu,clocks.sm,clocks.mem,utilization.gpu"


def read_gauges(url: str) -> dict[str, float]:
    """Return the value of each gauge or counter of `GAUGES` that `/metrics` has, summed over its labels."""
    with urllib.request.urlopen(f"{url}/metrics", timeout=5) as reply:
        text = reply.read().decode()
    values: dict[str, float] = {}
    for line in text.splitlines():
        if line.startswith("#"):
            continue
        name = line.split("{", 1)[0].split(" ", 1)[0]
        if name in GAUGES:
            values[name] = values.get(name, 0.0) + float(line.rsplit(" ", 1)[1])
    return values


class Sampler(threading.Thread):
    """Sample the gauges and `nvidia-smi` into two CSV files until `stop` is set."""

    def __init__(self, url: str, out: Path) -> None:
        super().__init__(daemon=True)
        self.url = url
        self.out = out
        self.stop = threading.Event()

    def run(self) -> None:
        with (
            (self.out / "metrics.csv").open("w", newline="") as m_file,
            (self.out / "smi.csv").open("w", newline="") as s_file,
        ):
            metrics = csv.writer(m_file)
            smi = csv.writer(s_file)
            metrics.writerow(["t", *GAUGES])
            smi.writerow(["t", *SMI_FIELDS.split(",")])
            last_smi = 0.0
            while not self.stop.is_set():
                now = time.time()
                try:
                    gauges = read_gauges(self.url)
                    metrics.writerow([f"{now:.3f}", *(gauges.get(g, "") for g in GAUGES)])
                except OSError:
                    pass
                if now - last_smi >= 1.0:
                    line = subprocess.run(
                        ["nvidia-smi", "--id=1", f"--query-gpu={SMI_FIELDS}", "--format=csv,noheader,nounits"],
                        capture_output=True,
                        check=False,
                        text=True,
                    ).stdout.strip()
                    smi.writerow([f"{now:.3f}", *(v.strip() for v in line.split(","))])
                    last_smi = now
                m_file.flush()
                s_file.flush()
                time.sleep(0.25)


def bench(url: str, out: Path, name: str, length: int, prompts: int, concurrency: int, warmups: int) -> list[str]:
    """Return the command line of one `vllm bench serve` run at one prompt length."""
    repo, _ = model_ref()
    return [
        str(VLLM),
        "bench",
        "serve",
        "--backend",
        "vllm",
        "--model",
        repo,
        "--base-url",
        url,
        "--dataset-name",
        "random",
        "--random-input-len",
        str(length),
        "--random-output-len",
        "256",
        "--random-range-ratio",
        "0",
        "--num-prompts",
        str(prompts),
        "--max-concurrency",
        str(concurrency),
        "--num-warmups",
        str(warmups),
        "--temperature",
        "0",
        "--seed",
        str(length),
        "--percentile-metrics",
        "ttft,tpot,itl,e2el",
        "--metric-percentiles",
        "10,50,90",
        "--save-result",
        "--save-detailed",
        "--result-dir",
        str(out),
        "--result-filename",
        f"{name}.json",
        "--ready-check-timeout-sec",
        "900",
    ]


def main() -> None:
    """Start the server, run each length, then the optional load step, and write ``sweep.json``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="raw directory of the run")
    parser.add_argument("--lengths", type=int, nargs="*", default=LENGTHS, help="prompt lengths in tokens")
    parser.add_argument("--prompts", type=int, default=20, help="measured requests per length")
    parser.add_argument("--warmups", type=int, default=5, help="warm-up requests per length")
    parser.add_argument("--load", type=int, default=6, help="requests at the same time in the load step, 0 for none")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "HF_HUB_OFFLINE": "1"}
    spans: list[dict[str, Any]] = []
    with VllmServer(SERVER_FLAGS, log=args.out / "serve.log", timeout_s=900) as server:
        if not server.healthy:
            raise SystemExit(f"the server did not start, see {args.out / 'serve.log'}")
        plan = server.plan()
        sampler = Sampler(server.url, args.out)
        sampler.start()
        steps = [(f"ctx_{n}", n, args.prompts, 1, args.warmups) for n in args.lengths]
        if args.load:
            steps.append((f"load_{args.lengths[-1]}", args.lengths[-1], args.load, args.load, 0))
        for name, length, prompts, concurrency, warmups in steps:
            command = bench(server.url, args.out, name, length, prompts, concurrency, warmups)
            start = time.time()
            with (args.out / f"{name}.txt").open("w") as sink:
                code = subprocess.run(command, stdout=sink, stderr=subprocess.STDOUT, env=env, check=False).returncode
            spans.append({"name": name, "length": length, "start": start, "end": time.time(), "exit_code": code})
            print(json.dumps(spans[-1]), flush=True)
        sampler.stop.set()
        sampler.join()
    result = {"server": {"command": server.command, "plan": plan}, "spans": spans}
    (args.out / "sweep.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
