"""Start `vllm serve` once per memory setting and record what the startup log plans.

Each setting is one start of the server on GPU 1 with the pinned Qwen3.5-2B. The script waits until the
server is healthy or exits, reads the memory plan from the log (``serve_lib.LOG_PATTERNS``) and the memory
in use from `nvidia-smi`, stops the server, and writes one JSON file with one entry per setting. A start
that fails keeps the last lines of its log, because the error message is the result.

Run from the repository root::

    engines/vllm/env/.venv/bin/python engines/vllm/src/serve_settings.py --out <dir>
"""

import argparse
import json
from pathlib import Path
from typing import Any

from serve_lib import VllmServer

# Name, then the flags of `vllm serve`. The first entry is the default start.
SETTINGS: list[tuple[str, list[str]]] = [
    ("default", []),
    ("len_32k", ["--max-model-len", "32768"]),
    ("len_4k", ["--max-model-len", "4096"]),
    ("util_0.5", ["--gpu-memory-utilization", "0.5"]),
    ("util_0.3", ["--gpu-memory-utilization", "0.3"]),
    ("util_0.3_len_64k", ["--gpu-memory-utilization", "0.3", "--max-model-len", "65536"]),
    (
        "util_0.3_len_64k_seqs_64",
        ["--gpu-memory-utilization", "0.3", "--max-model-len", "65536", "--max-num-seqs", "64"],
    ),
    (
        "util_0.3_len_32k_seqs_64",
        ["--gpu-memory-utilization", "0.3", "--max-model-len", "32768", "--max-num-seqs", "64"],
    ),
]


def run_setting(name: str, flags: list[str], out: Path) -> dict[str, Any]:
    """Start the server with one setting, read its plan, and stop it.

    Args:
        name: The name of the setting, also the name of its log file.
        flags: The extra flags of `vllm serve`.
        out: The directory of the logs.

    Returns:
        The plan of the start, with the flags and, for a failed start, the error lines.
    """
    log = out / f"{name}.log"
    with VllmServer(flags, log=log) as server:
        plan = server.plan()
    plan["flags"] = flags
    if not server.healthy:
        lines = log.read_text(errors="replace").splitlines()
        plan["error"] = [line for line in lines if "Error" in line or "error" in line][-3:]
    return plan


def main() -> None:
    """Run each setting in order and write ``settings.json``. With ``--only``, update the entries of that file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="directory of the logs and of settings.json")
    parser.add_argument("--only", nargs="*", help="names of the settings to run (default: all)")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    store = args.out / "settings.json"
    results: dict[str, Any] = json.loads(store.read_text()) if args.only and store.exists() else {}
    for name, flags in SETTINGS:
        if args.only and name not in args.only:
            continue
        results[name] = run_setting(name, flags, args.out)
        print(name, json.dumps(results[name]), flush=True)
    store.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
