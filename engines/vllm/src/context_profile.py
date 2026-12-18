"""Record one Nsight Systems timeline per prompt length, each of one request with a reply of 256 tokens.

The script starts the server of the sweep under `nsys profile` with the CUDA profiler of vLLM, so a
capture starts at `/start_profile` and ends at `/stop_profile`. For each length, one `vllm bench serve`
with `--profile` sends 1 warm-up request outside the capture and 1 request inside it. Nsight Systems
writes one report per capture. The script renames each report to `ctx_<length>.nsys-rep`.
`kernel_split.py` then reads the reports. The profiler changes the timing, so the times of the sweep come
from `context_sweep.py`, and this script gives only the split.

Run from the repository root:

    engines/vllm/env/.venv/bin/python engines/vllm/src/context_profile.py --out <dir>
"""

import argparse
import os
import subprocess
from pathlib import Path

from context_sweep import SERVER_FLAGS, bench
from serve_lib import VllmServer

LENGTHS = [1024, 8192, 32768, 131072, 260096]


def main() -> None:
    """Start the server under Nsight Systems, profile one request per length, and rename the reports."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="directory of the reports")
    parser.add_argument("--lengths", type=int, nargs="*", default=LENGTHS, help="prompt lengths in tokens")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    nsys = [
        "nsys", "profile", "--trace=cuda,nvtx", "--trace-fork-before-exec=true", "--cuda-graph-trace=node",
        "--capture-range=cudaProfilerApi", "--capture-range-end=repeat", "--sample=none", "--cpuctxsw=none",
        "--output", str(args.out / "capture"), "--force-overwrite=true",
    ]  # fmt: skip
    flags = [*SERVER_FLAGS, "--profiler-config", '{"profiler": "cuda"}']
    env = {"VLLM_WORKER_MULTIPROC_METHOD": "spawn"}
    with VllmServer(flags, log=args.out / "serve.log", timeout_s=900, prefix=nsys, env=env) as server:
        if not server.healthy:
            raise SystemExit(f"the server did not start, see {args.out / 'serve.log'}")
        for length in args.lengths:
            command = [*bench(server.url, args.out, f"ctx_{length}", length, 1, 1, 1), "--profile"]
            with (args.out / f"ctx_{length}.txt").open("w") as sink:
                subprocess.run(
                    command,
                    stdout=sink,
                    stderr=subprocess.STDOUT,
                    env={**os.environ, "HF_HUB_OFFLINE": "1"},
                    check=False,
                )
    # Nsight Systems names the reports capture.nsys-rep, capture.1.nsys-rep, ... in the order of the captures.
    reports = sorted(args.out.glob("capture*.nsys-rep"), key=lambda p: p.stat().st_mtime)
    for length, report in zip(args.lengths, reports, strict=False):
        report.rename(args.out / f"ctx_{length}.nsys-rep")
        print(args.out / f"ctx_{length}.nsys-rep")


if __name__ == "__main__":
    main()
