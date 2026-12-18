"""Draw the figures of the context-length study from `results.json`, as SVG and PNG.

Each figure has one job. `overview` shows each runner number as a multiple of the short prompt.
`latency` shows TTFT and TPOT against the prompt length, measured and predicted. `capacity` shows the KV
cache that one request holds and how many requests fit. `load` shows the step with several long
prompts at once. `retrieval` shows whether the model found the
fact at each length and depth. `breakdown` shows where the time of the GPU goes, when the kernel split
exists. Run from the repository root:

    uv run python -m topics.context_length.src.figures --results <results.json> --out <dir>
"""

import argparse
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

# Light-mode slots of the validated reference palette of the dataviz method, in fixed order.
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2",
)  # fmt: skip
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SEQUENTIAL = ["#eaf2fc", "#bcd6f6", "#8bb8ee", "#5598e5", "#257de0", "#1a5aa3"]
L_MAX = 262_144

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "legend.frameon": False,
        "svg.fonttype": "none",
        "savefig.bbox": "tight",
        "savefig.dpi": 200,
    }
)


def tokens(value: float, _: Any = None) -> str:
    """Format a token count as 1K, 32K, 256K."""
    return f"{value / 1024:.0f}K" if value >= 1024 else f"{value:.0f}"


def length_axis(ax: Axes, points: list[dict[str, Any]], label_y: float = 0.02) -> None:
    """A log axis of the prompt length, base 2, with the two reference fractions of the maximum.

    `label_y` is the height of the labels of the reference lines, as a fraction of the axes.
    """
    ax.set_xscale("log", base=2)
    ax.set_xticks([p["length"] for p in points][::1])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: tokens(v)))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(axis="x", labelrotation=45)
    ax.set_xlabel("Prompt length (tokens)")
    for fraction, label in (
        (0.5, "50 % of max"),
        (points[-1]["length"] / L_MAX, f"{100 * points[-1]['length'] / L_MAX:.0f} %"),
    ):
        ax.axvline(fraction * L_MAX, color=INK2, linewidth=0.8, linestyle=":", zorder=0)
        ax.text(fraction * L_MAX, label_y, f" {label}", transform=ax.get_xaxis_transform(), ha="right", va="bottom",
                fontsize=8, color=INK2, rotation=90)  # fmt: skip


def log_axis(ax: Axes) -> None:
    """A log y axis with plain labels at 1, 2 and 5 of each decade."""
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())


def measured_and_predicted(ax: Axes, points: list[dict[str, Any]], key: str, guess: str, scale: float = 1.0) -> None:
    """Measured medians with their 10th to 90th percentile, and the predicted line."""
    x = [p["length"] for p in points]
    med = [p[key]["median"] * scale for p in points]
    low = [m - p[key]["p10"] * scale for m, p in zip(med, points, strict=False)]
    high = [p[key]["p90"] * scale - m for m, p in zip(med, points, strict=False)]
    ax.plot(x, [p["predicted"][key] * scale for p in points], color=ORANGE, linewidth=2, linestyle="--",
            label=guess, zorder=2)  # fmt: skip
    ax.errorbar(x, med, yerr=[low, high], fmt="o", color=BLUE, markersize=6, markeredgecolor="white",
                markeredgewidth=1.2, elinewidth=1.2, capsize=0, label="Measured, median (P10 to P90)", zorder=3)  # fmt: skip


def overview(points: list[dict[str, Any]]) -> Figure:
    """Each runner number as a multiple of its value at the short prompt, on one log axis."""
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    base = points[0]
    x = [p["length"] for p in points]
    series = [
        ("TTFT", [p["ttft_ms"]["median"] / base["ttft_ms"]["median"] for p in points], BLUE),
        ("TPOT", [p["tpot_ms"]["median"] / base["tpot_ms"]["median"] for p in points], ORANGE),
        ("KV blocks, predicted", [p["predicted"]["blocks"] / base["predicted"]["blocks"] for p in points], AQUA),
    ]
    for name, values, colour in series:
        ax.plot(x, values, color=colour, linewidth=2, marker="o", markersize=5, markeredgecolor="white")
        ax.annotate(f"{name}  {values[-1]:,.1f}x", (x[-1], values[-1]), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=9, color=INK)  # fmt: skip
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(base=10))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}x"))
    ax.set_ylabel(f"Multiple of the {tokens(base['length'])} prompt")
    length_axis(ax, points, label_y=0.2)
    ax.set_title("A long prompt costs much more to start, a little more per token, and more memory")
    return fig


def latency(points: list[dict[str, Any]]) -> Figure:
    """TTFT and TPOT against the prompt length, measured and predicted, in two panels."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    measured_and_predicted(left, points, "ttft_ms", "Predicted: + extra work at 168 TFLOPS", 1e-3)
    log_axis(left)
    top = points[-1]
    left.text(0.97, 0.3, f"At {tokens(top['length'])}: {top['ttft_ms']['median'] / top['predicted']['ttft_ms']:.2f}x the prediction",
              transform=left.transAxes, ha="right", fontsize=9, color=INK)  # fmt: skip
    left.set_ylabel("Time to first token (s)")
    left.set_title("TTFT: the prefill")
    measured_and_predicted(right, points, "tpot_ms", "Predicted: + extra KV read at 955 GB/s")
    right.set_ylim(0, max(p["tpot_ms"]["p90"] for p in points) * 1.15)
    right.set_ylabel("Time per output token (ms)")
    right.set_title("TPOT: each decode step")
    for ax in (left, right):
        length_axis(ax, points)
    left.legend(loc="upper left", fontsize=9)
    right.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    return fig


def capacity(points: list[dict[str, Any]]) -> Figure:
    """The share of the KV pool that one request holds, and the requests that the pool holds at once."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    x = [p["length"] for p in points]
    left.plot(x, [100 * p["predicted"]["kv_use"] for p in points], color=ORANGE, linewidth=2, linestyle="--",
              label="Predicted: blocks / pool")  # fmt: skip
    left.plot(x, [100 * p["state"]["kv_use_max"] for p in points], "o", color=BLUE, markersize=6,
              markeredgecolor="white", label="Measured: peak of vllm:kv_cache_usage_perc")  # fmt: skip
    left.set_ylabel("KV pool held by one request (%)")
    left.set_title("One request holds a share of the KV pool")
    left.legend(loc="upper left", fontsize=9)
    right.plot(x, [p["predicted"]["fit"] for p in points], color=AQUA, linewidth=2, marker="o", markersize=5,
               markeredgecolor="white", label="Pool of 2,299 blocks / blocks per request")  # fmt: skip
    log_axis(right)
    right.set_ylabel("Requests that fit at one time")
    right.set_title("So fewer long requests fit at one time")
    right.legend(loc="upper right", fontsize=9)
    for ax in (left, right):
        length_axis(ax, points)
    fig.tight_layout()
    return fig


def load(load_step: dict[str, Any] | None) -> Figure | None:
    """The load step: when each long request got its first token, and what the server ran and held meanwhile."""
    if not load_step or "series" not in load_step:
        return None
    fig, (left, middle, right) = plt.subplots(1, 3, figsize=(12.6, 3.9))
    for i, r in enumerate(load_step["per_request"]):
        left.barh(i, r["ttft_s"], color=ORANGE, edgecolor="white", linewidth=1.5,
                  label="Until the first token" if i == 0 else None)  # fmt: skip
        left.barh(i, r["e2el_s"] - r["ttft_s"], left=r["ttft_s"], color=BLUE, edgecolor="white", linewidth=1.5,
                  label="Reply of 256 tokens" if i == 0 else None)  # fmt: skip
        left.text(r["ttft_s"] - 2, i, f"{r['ttft_s']:.0f} s", ha="right", va="center", fontsize=8.5, color="white")
    left.set_yticks(range(len(load_step["per_request"])), [f"#{i + 1}" for i in range(len(load_step["per_request"]))])
    left.invert_yaxis()
    left.set_ylabel("Request, by first token")
    left.set_xlabel("Seconds after all requests were sent")
    left.grid(axis="y", visible=False)
    left.set_title(f"{load_step['requests']} prompts of {tokens(load_step['length'])} sent at once")
    left.legend(loc="upper right", fontsize=8.5)
    t = [s[0] for s in load_step["series"]]
    middle.step(t, [s[2] for s in load_step["series"]], where="post", color=BLUE, linewidth=2, label="Running")
    middle.step(t, [s[3] for s in load_step["series"]], where="post", color=ORANGE, linewidth=2, label="Waiting")
    middle.set_ylim(0, load_step["requests"] + 0.5)
    middle.set_xlabel("Seconds")
    middle.set_ylabel("Requests")
    middle.set_title("One prefill at a time, the rest wait")
    middle.legend(loc="upper right", fontsize=8.5)
    right.plot(t, [s[1] for s in load_step["series"]], color=AQUA, linewidth=2)
    right.axhline(100, color=INK2, linewidth=1, linestyle=":")
    right.text(t[-1], 97, "the whole pool", ha="right", va="top", fontsize=8.5, color=INK2)
    right.set_ylim(0, 105)
    right.set_xlabel("Seconds")
    right.set_ylabel("KV pool in use (%)")
    right.set_title("The pool is never full")
    fig.tight_layout()
    return fig


def retrieval(points: list[dict[str, Any]]) -> Figure | None:
    """The fraction of found facts for each length and each depth of the fact, as a grid."""
    rows = [p for p in points if p.get("retrieval")]
    if not rows:
        return None
    depths = sorted(rows[0]["retrieval"]["found_by_depth"], key=float)
    grid = [[r["retrieval"]["found_by_depth"][d] for r in rows] for d in depths]
    fig, ax = plt.subplots(figsize=(8.4, 2.6))
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("blue", SEQUENTIAL)
    ax.imshow(grid, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    trials = rows[0]["retrieval"]["trials"] // len(depths)
    for i, line in enumerate(grid):
        for j, value in enumerate(line):
            ax.text(j, i, f"{round(value * trials)}/{trials}", ha="center", va="center", fontsize=9,
                    color="white" if value > 0.6 else INK)  # fmt: skip
    ax.set_xticks(range(len(rows)), [tokens(r["length"]) for r in rows])
    ax.set_yticks(range(len(depths)), [f"{100 * float(d):.0f} %" for d in depths])
    ax.set_xlabel("Prompt length (tokens)")
    ax.set_ylabel("Depth of the fact")
    ax.grid(False)
    ax.set_xticks([j + 0.5 for j in range(len(rows) - 1)], minor=True)
    ax.set_yticks([i + 0.5 for i in range(len(depths) - 1)], minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
    ax.set_title("The model returns the hidden code: correct replies per length and depth")
    return fig


KIND_STYLE = [  # the stack order and the fixed colour of each kernel kind of `kernel_split.py`
    ("matrix", "Weight matrices", BLUE),
    ("attention", "Attention", ORANGE),
    ("gated_deltanet", "Gated DeltaNet", AQUA),
    ("unembed", "Unembed matrix", YELLOW),
    ("norm", "Norms", MAGENTA),
    ("other", "Other", GREEN),
]


def breakdown(kernels: dict[str, Any]) -> Figure | None:
    """GPU time by kernel kind: one bar per prompt length for the prefill, and for one decode step."""
    if not kernels:
        return None
    lengths = sorted(kernels["points"], key=int)
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.5, 3.6))
    for ax, phase, unit, scale in ((left, "prefill", "s", 1e-3), (right, "decode_step", "ms", 1.0)):
        for i, length in enumerate(lengths):
            start = 0.0
            for kind, label, colour in KIND_STYLE:
                value = kernels["points"][length][phase].get(kind, 0.0) * scale
                ax.barh(i, value, left=start, color=colour, edgecolor="white", linewidth=1.5,
                        label=label if i == 0 else None)  # fmt: skip
                start += value
            ax.text(start, i, f" {start:.3g} {unit}", va="center", fontsize=8.5, color=INK)
        ax.set_yticks(range(len(lengths)), [tokens(int(n)) for n in lengths])
        ax.set_xlabel(f"GPU kernel time ({unit})")
        ax.grid(axis="y", visible=False)
    left.set_ylabel("Prompt length (tokens)")
    left.set_title("Prefill of the whole prompt")
    right.set_title("One decode step at that context")
    handles, labels = left.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(KIND_STYLE), fontsize=9, bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout()
    return fig


def main() -> None:
    """Draw each figure that the results support and save it as SVG and PNG."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True, help="results.json of the sweep")
    parser.add_argument("--out", type=Path, required=True, help="directory of the figures")
    args = parser.parse_args()
    data = json.loads(args.results.read_text())
    points = data["points"]
    args.out.mkdir(parents=True, exist_ok=True)
    makers: dict[str, Callable[[], Figure | None]] = {
        "overview": lambda: overview(points),
        "latency": lambda: latency(points),
        "capacity": lambda: capacity(points),
        "load": lambda: load(data.get("load")),
        "retrieval": lambda: retrieval(points),
        "breakdown": lambda: breakdown(data.get("kernels", {})),
    }
    for name, make in makers.items():
        fig = make()
        if fig is None:
            continue
        for suffix in ("svg", "png"):
            fig.savefig(args.out / f"context_length_{name}.{suffix}")
        plt.close(fig)
        print(args.out / f"context_length_{name}.svg")


if __name__ == "__main__":
    main()
