"""Split the GPU kernel time of one profiled request into the prefill, the decode steps, and kernel kinds.

The input is one Nsight Systems report per prompt length, made with `--cuda-graph-trace=node` while the
server ran one request of that length (`context_profile.py`). The server runs each prefill step without a
CUDA graph, because a step of more than 512 tokens has no graph, and each decode step as one full CUDA
graph. The unembed matrix and the sampler of each step run after the graph, without one. So the prefill
is each kernel before the first kernel of a graph, and the decode is each kernel from there to the end.
Each kernel name falls into one kind by `KINDS`. A matrix kernel of the decode outside the graph is the
unembed matrix, the kind `unembed`.

Run from the repository root (Nsight Systems writes the SQLite file next to each report):

    engines/vllm/env/.venv/bin/python engines/vllm/src/kernel_split.py --reports <dir> --out kernels.json
"""

import argparse
import json
import re
import sqlite3
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Any

# First match wins. The patterns are parts of the demangled kernel names of this model at the pin.
KINDS: list[tuple[str, str]] = [
    (
        "gated_deltanet",
        r"chunk_|recurrent|gated_delta|causal_conv1d|l2norm|solve_tril|kkt|recompute_w_u|fwd_h|fwd_o|gdn|cumsum",
    ),
    ("attention", r"flash::|flash_fwd|FlashAttn|splitkv"),
    ("norm", r"rmsnorm|RMSNorm|layernorm|_norm_"),
    ("matrix", r"gemm|gemv|nvjet|xmma|cublas|Kernel2|sm\d\d_"),
]
UNEMBED = "unembed"
OTHER = "other"


def kind_of(name: str) -> str:
    """The kind of one kernel name."""
    for kind, pattern in KINDS:
        if re.search(pattern, name):
            return kind
    return OTHER


def sqlite_of(report: Path) -> Path:
    """Export a report to SQLite once, and return the path of the database."""
    database = report.with_suffix(".sqlite")
    if not database.exists():
        subprocess.run(
            ["nsys", "export", "--type", "sqlite", "--output", str(database), str(report)],
            check=True,
            capture_output=True,
        )
    return database


def split(database: Path) -> dict[str, Any]:
    """Sum the kernel time by phase and kind, in ms, and give the wall time of the prefill and of the decode."""
    with sqlite3.connect(database) as db:
        rows = db.execute(
            "SELECT s.value, k.start, k.end, k.graphNodeId "
            "FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.demangledName = s.id ORDER BY k.start"
        ).fetchall()
    first_graph = min(start for _, start, _, node in rows if node is not None)
    phases: dict[str, dict[str, float]] = {"prefill": defaultdict(float), "decode": defaultdict(float)}
    names: dict[str, dict[str, float]] = {"prefill": defaultdict(float), "decode": defaultdict(float)}
    for name, start, end, node in rows:
        phase = "prefill" if start < first_graph else "decode"
        kind = kind_of(name)
        if phase == "decode" and node is None and kind == "matrix":
            kind = UNEMBED
        ms = (end - start) / 1e6
        phases[phase][kind] += ms
        names[phase][name[:90]] += ms
    top = {p: sorted(n.items(), key=lambda kv: -kv[1])[:8] for p, n in names.items()}
    return {
        "prefill": dict(phases["prefill"]),
        "decode": dict(phases["decode"]),
        "prefill_wall_ms": (first_graph - rows[0][1]) / 1e6,
        "decode_wall_ms": (rows[-1][2] - first_graph) / 1e6,
        "kernels": len(rows),
        "top": top,
    }


def main() -> None:
    """Split each report of a directory and write one JSON file with one entry per prompt length."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, required=True, help="directory with ctx_<length>.nsys-rep files")
    parser.add_argument("--out", type=Path, required=True, help="JSON file of the split")
    parser.add_argument("--decode-steps", type=int, default=255, help="decode steps of each profiled request")
    args = parser.parse_args()
    points: dict[str, Any] = {}
    for report in sorted(args.reports.glob("ctx_*.nsys-rep")):
        length = report.stem.removeprefix("ctx_")
        result = split(sqlite_of(report))
        result["decode_step"] = {k: v / args.decode_steps for k, v in result["decode"].items()}
        points[length] = result
        print(length, json.dumps({k: round(v, 3) for k, v in result["prefill"].items()}), flush=True)
    kinds = [kind for kind, _ in KINDS] + [UNEMBED, OTHER]
    args.out.write_text(json.dumps({"kinds": kinds, "points": points}, indent=2) + "\n")


if __name__ == "__main__":
    main()
