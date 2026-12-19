"""Measure each stage of one gelu(A X + B) call on the Apple GPU, cold and warm, and write one profile record.

The Swift program `gelu_stages` times the stages inside one process. This script starts that program many times
and sorts the processes into four cells: two ways to get the kernel (`source`, `metallib`) times two cache states.

- cold: the script deletes the Metal shader cache of the user before the process. The process then compiles the
  kernel again (`source`: MSL to AIR to GPU code, `metallib`: AIR to GPU code).
- warm: one process fills the cache and is discarded. The next processes find the compiled kernel in the cache.

Run from the repository root (macOS with a Metal GPU only):

    uv run python -m topics.apple_gpu_bringup.src.measure --out topics/apple_gpu_bringup/doc/records/profiles
"""

import argparse
import datetime
import json
import platform
import shutil
import statistics
import subprocess
from pathlib import Path
from typing import Any

PACKAGE = Path(__file__).resolve().parent
LIBRARIES = ("source", "metallib")
STATES = ("cold", "warm")
SETUP_STAGES = ("deviceMs", "queueMs", "libraryMs", "functionMs", "pipelineMs", "buffersMs")
DISPATCH_STAGES = ("encodeMs", "submitMs", "gpuMs", "completeMs", "totalMs")


def build() -> Path:
    """Builds the release binary with SwiftPM and returns its path."""
    args = ["swift", "build", "-c", "release", "--package-path", str(PACKAGE)]
    subprocess.run(args, check=True, capture_output=True)
    bin_dir = subprocess.run([*args, "--show-bin-path"], check=True, capture_output=True, text=True).stdout.strip()
    return Path(bin_dir) / "gelu_stages"


def shader_cache_dirs() -> list[Path]:
    """Returns the directories of the Metal shader cache that a command-line program uses."""
    root = subprocess.run(["getconf", "DARWIN_USER_CACHE_DIR"], check=True, capture_output=True, text=True)
    base = Path(root.stdout.strip())
    return [base / "com.apple.metal", base / "com.apple.metalfe"]


def clear_shader_cache() -> None:
    """Deletes the Metal shader cache. Metal makes it again at the next compile."""
    for path in shader_cache_dirs():
        shutil.rmtree(path, ignore_errors=True)


def run_once(binary: Path, library: str, args: list[str]) -> dict[str, Any]:
    """Runs one process of `gelu_stages run` and returns its JSON report."""
    out = subprocess.run([str(binary), "run", "--library", library, *args], check=True, capture_output=True, text=True)
    return json.loads(out.stdout)


def stats(values: list[float]) -> dict[str, float]:
    """Median, minimum, and maximum of a list of times in ms."""
    return {"median": statistics.median(values), "min": min(values), "max": max(values), "count": len(values)}


def first_result_ms(report: dict[str, Any]) -> float:
    """Host time from the first setup stage to the end of the first dispatch, in one process."""
    return sum(report["setup"][s] for s in SETUP_STAGES) + report["dispatches"][0]["totalMs"]


def summarize(reports: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregates the processes of one cell: setup stages, the first dispatch, and the steady dispatches."""
    warmup = reports[0]["warmup"]
    steady = [d for r in reports for d in r["dispatches"][warmup:]]
    return {
        "processes": len(reports),
        "setup": {s: stats([r["setup"][s] for r in reports]) for s in SETUP_STAGES},
        "first_dispatch": {s: stats([r["dispatches"][0][s] for r in reports]) for s in DISPATCH_STAGES},
        "steady_dispatch": {s: stats([d[s] for d in steady]) for s in DISPATCH_STAGES},
        "first_result": stats([first_result_ms(r) for r in reports]),
        "max_abs_error": max(r["maxAbsError"] for r in reports),
    }


def device_state() -> dict[str, str]:
    """Power source and low-power mode from `pmset`."""
    battery = subprocess.run(["pmset", "-g", "batt"], check=False, capture_output=True, text=True).stdout.splitlines()
    settings = subprocess.run(["pmset", "-g"], check=False, capture_output=True, text=True).stdout
    low_power = next((line.split()[-1] for line in settings.splitlines() if "lowpowermode" in line), "unknown")
    return {"power": battery[0] if battery else "unknown", "lowpowermode": low_power, "temperature": "not read"}


def tool_output(*args: str) -> str:
    return subprocess.run(list(args), check=False, capture_output=True, text=True).stdout.strip().splitlines()[0]


def record(cells: dict[str, Any], args: argparse.Namespace, run_id: str, raw: list[str]) -> dict[str, Any]:
    """Writes the profile record in the format of the profile-ai skill."""
    device = next(iter(cells.values()))["device"]
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], check=False, capture_output=True, text=True
    ).stdout.strip()
    summary = []
    for key, cell in cells.items():
        for stage in SETUP_STAGES:
            s = cell["setup"][stage]
            summary.append(item(f"{key} setup {stage}", s, raw_name(key)))
        for stage in DISPATCH_STAGES:
            summary.append(item(f"{key} first dispatch {stage}", cell["first_dispatch"][stage], raw_name(key)))
            summary.append(item(f"{key} steady dispatch {stage}", cell["steady_dispatch"][stage], raw_name(key)))
        summary.append(item(f"{key} first result", cell["first_result"], raw_name(key)))
    return {
        "run": {
            "run_id": run_id,
            "date": datetime.date.today().isoformat(),
            "commit": commit,
            "question": (
                "How long does each stage of one gelu(A X + B) call take on the Apple M5 GPU, from the device to the "
                "result, when the Metal shader cache is cold and when it is warm?"
            ),
            "level": "kernel",
            "stages": [1, 2],
        },
        "platform": {
            "device": f"{device['name']}, unified memory {device['hasUnifiedMemory']}, Metal 4 {device['supportsMetal4']}",
            "processors": ["Apple M5 GPU (10 cores)", "Apple M5 CPU (host)"],
            "sdk_versions": {
                "macOS": platform.mac_ver()[0],
                "xcode": tool_output("xcodebuild", "-version"),
                "sdk": tool_output("xcrun", "--show-sdk-version"),
                "swift": tool_output("swift", "--version"),
            },
            "tool_versions": {"gelu_stages": f"topics/apple_gpu_bringup/src at {commit}"},
        },
        "workload": {
            "model": "one call of Y = gelu(A X + B), kernel linear_gelu (one thread per element of Y)",
            "precision": "float32 inputs, outputs, and sums. precise::tanh. Fast math is on (the default).",
            "input_set": "A, X, B from a linear congruential generator, seed 1 (Inputs in Report.swift)",
            "configuration": {
                "shape": {"m": args.m, "k": args.k, "n": args.n},
                "threadgroup": [32, 8],
                "threadExecutionWidth": device["threadExecutionWidth"],
                "maxTotalThreadsPerThreadgroup": device["maxTotalThreadsPerThreadgroup"],
                "build": "swift build -c release",
            },
        },
        "protocol": {
            "instruments": [
                {"stage": 1, "tool": "CACurrentMediaTime around each API call", "kind": "device", "mode": "host clock"},
                {
                    "stage": 2,
                    "tool": "MTLCommandBuffer GPUStartTime and GPUEndTime",
                    "kind": "device",
                    "mode": "host time of the GPU start and end of one command buffer",
                },
            ],
            "confirmed_by_user": False,
            "run_type": "cold and warm burst",
            "state": (
                "cold: the Metal shader cache is deleted before each process. warm: one discarded process fills the "
                f"cache first. Each process runs {args.warmup} warm-up dispatches and {args.repeats} repeats."
            ),
            "warmup": args.warmup,
            "repeats": args.repeats,
            "statistic": "median, with min and max",
            "device_state": device_state(),
            "deviations": [
                (
                    "The user asked for the measurement. The agent fixed the protocol, and the user did not confirm "
                    "the table of instruments before the run."
                ),
                (
                    "No parity record exists. Each process compares 512 elements of Y with a Double computation on "
                    "the CPU (max_abs_error), and the pytest test compares a small shape with numpy."
                ),
                "The temperature of the chip was not read.",
            ],
        },
        "summary": summary,
        "cells": cells,
        "raw": raw,
    }


def raw_name(key: str) -> str:
    return f"raw/{key.replace(' ', '_')}_*.json"


def item(name: str, s: dict[str, float], source: str) -> dict[str, Any]:
    return {
        "name": name,
        "value": round(s["median"], 4),
        "unit": "ms",
        "statistic": "median",
        "spread": [round(s["min"], 4), round(s["max"], 4)],
        "kind": "device",
        "source_file": source,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True, help="the profiles directory of the topic")
    parser.add_argument("--run-id", default=f"{datetime.date.today():%Y%m%d}_apple_gpu_gelu_stages")
    parser.add_argument("--processes", type=int, default=20, help="processes per cell")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--m", type=int, default=1024)
    parser.add_argument("--k", type=int, default=1024)
    parser.add_argument("--n", type=int, default=1024)
    args = parser.parse_args()

    binary = build()
    run_dir = args.out / args.run_id
    raw_dir = run_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    flags = ["--m", str(args.m), "--k", str(args.k), "--n", str(args.n)]
    flags += ["--warmup", str(args.warmup), "--repeats", str(args.repeats)]

    cells: dict[str, Any] = {}
    raw: list[str] = []
    for library in LIBRARIES:
        for state in STATES:
            key = f"{library} {state}"
            if state == "warm":
                run_once(binary, library, flags)
            reports = []
            for i in range(args.processes):
                if state == "cold":
                    clear_shader_cache()
                report = run_once(binary, library, flags)
                path = raw_dir / f"{library}_{state}_{i:02d}.json"
                path.write_text(json.dumps(report, indent=1))
                raw.append(str(path.relative_to(run_dir)))
                reports.append(report)
            cells[key] = summarize(reports) | {"device": reports[0]["device"]}
            print(f"{key}: first result {cells[key]['first_result']['median']:.2f} ms")

    rec = record(cells, args, args.run_id, raw)
    (run_dir / "record.json").write_text(json.dumps(rec, indent=2) + "\n")
    print(run_dir / "record.json")


if __name__ == "__main__":
    main()
