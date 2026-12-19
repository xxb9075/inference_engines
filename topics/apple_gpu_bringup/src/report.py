"""Write the team report of the Apple GPU bring-up: one self-contained HTML file, from the profile record.

The report has a figure of the path from the math to the GPU, a Method section (the machine, the bring-up, and how
the stages are timed), and a Result section with two charts. Each number comes from `record.json`.

Run from the repository root:

    uv run python -m topics.apple_gpu_bringup.src.report \
        --record topics/apple_gpu_bringup/doc/records/profiles/20261218_apple_gpu_gelu_stages/record.json \
        --out doc/progress/apple_gpu_bringup/index.html
"""

import argparse
import html
import json
from pathlib import Path
from typing import Any

STYLE = """
:root { --ink:#191919; --ink2:#666666; --line:#e7e7e7; --tint:#f6f7f9; }
* { box-sizing: border-box; }
body { margin: 0; font: 14px/1.5 Inter, "Segoe UI", system-ui, sans-serif; color: var(--ink); background: #fff; }
main { max-width: 1040px; margin: 0 auto; padding: 28px 24px 40px; }
h1 { font-size: 24px; line-height: 1.25; margin: 0 0 6px; }
h2 { font-size: 18px; margin: 22px 0 8px; padding-top: 8px; border-top: 1px solid var(--line); }
h3 { font-size: 14.5px; margin: 14px 0 4px; }
p, ol, ul { margin: 6px 0; }
li { margin: 3px 0; }
.sub { color: var(--ink2); margin: 0 0 10px; }
code { font: 12px "JetBrains Mono", ui-monospace, Menlo, monospace; background: var(--tint); padding: 0 3px;
  border-radius: 3px; }
svg { display: block; width: 100%; height: auto; }
svg text { font-family: Inter, "Segoe UI", system-ui, sans-serif; }
svg .m { font-family: "JetBrains Mono", ui-monospace, Menlo, monospace; }
.cap { color: var(--ink2); font-size: 12.5px; margin: 4px 0 10px; }
.legend { display: flex; flex-wrap: wrap; gap: 6px 16px; font-size: 12.5px; color: var(--ink2); margin: 6px 0; }
.legend span::before { content: ""; display: inline-block; width: 10px; height: 10px; border-radius: 2px;
  margin-right: 6px; vertical-align: -1px; background: var(--c); }
details { font-size: 12.5px; color: var(--ink2); }
details table { border-collapse: collapse; margin: 6px 0; }
details td, details th { border-bottom: 1px solid var(--line); padding: 2px 8px; text-align: right; }
details td:first-child, details th:first-child { text-align: left; }
@page { margin: 13mm 12mm; }
@media print { main { padding: 0; } h2, h3 { break-after: avoid; } .keep { break-inside: avoid; }
  details { display: none; } }
"""

CELLS = ("source cold", "source warm", "metallib cold", "metallib warm")
CELL_LABEL = {
    "source cold": "MSL source, cold cache",
    "source warm": "MSL source, warm cache",
    "metallib cold": ".metallib, cold cache",
    "metallib warm": ".metallib, warm cache",
}
# One colour per stage, in the fixed order of the validated categorical palette of the dataviz skill (light mode).
# The ink of a label inside a fill is white, except near-black on yellow.
STAGES = (
    ("device", "device", "#257de0", "#ffffff"),
    ("library", "library: MSL to AIR", "#f47230", "#ffffff"),
    ("pipeline", "pipeline state: AIR to GPU code", "#00b894", "#ffffff"),
    ("other", "queue, function, buffers", "#f2a600", "#0b0b0b"),
    ("host", "encode, commit, wait (CPU)", "#ee7fac", "#ffffff"),
    ("gpu", "GPU execution", "#008a17", "#ffffff"),
)
COLOR = {key: (fill, ink) for key, _, fill, ink in STAGES}
NAME = {key: name for key, name, _, _ in STAGES}


def esc(text: Any) -> str:
    return html.escape(str(text))


def first_call(cell: dict[str, Any]) -> dict[str, float]:
    """The medians of the stages of the first call of a process, grouped as the charts show them."""
    s = {k: v["median"] for k, v in cell["setup"].items()}
    d = {k: v["median"] for k, v in cell["first_dispatch"].items()}
    return {
        "device": s["deviceMs"],
        "library": s["libraryMs"],
        "pipeline": s["pipelineMs"],
        "other": s["queueMs"] + s["functionMs"] + s["buffersMs"],
        "host": d["encodeMs"] + d["submitMs"] + d["completeMs"],
        "gpu": d["gpuMs"],
    }


def steady_call(cell: dict[str, Any]) -> dict[str, float]:
    """The medians of the stages of each call after the warm-up."""
    d = {k: v["median"] for k, v in cell["steady_dispatch"].items()}
    return {"host": d["encodeMs"] + d["submitMs"] + d["completeMs"], "gpu": d["gpuMs"]}


THREAD = "#6a4ce2"
"""The colour of one thread and of the data that it reads, in the figure only (slot 7, unused by the charts)."""

BOXES: tuple[tuple[str, tuple[tuple[str, str, str | None], ...]], ...] = (
    (
        "The math",
        (
            ("m", "Y = gelu(A·X + B)", None),
            ("draw", "", None),
            ("draw", "", None),
            ("draw", "", None),
            ("", "M = K = N = 1024, float32", None),
            ("", "2.15 GFLOP on 12.6 MB", None),
        ),
    ),
    (
        "The kernel (MSL)",
        (
            ("m", "kernel linear_gelu", None),
            ("", "one thread per Y[row, col]", "thread"),
            ("m", "v = B[row]", None),
            ("m", "for i in 0..<K:", None),
            ("m", "  v += A[row,i]·X[i,col]", None),
            ("m", "Y[row,col] = gelu(v)", None),
        ),
    ),
    (
        "Compile",
        (
            ("", "front end: MSL → AIR", "library"),
            ("", "at run time, or at build", None),
            ("", "time as default.metallib", None),
            ("", "back end: AIR → GPU code", "pipeline"),
            ("", "when the program makes", None),
            ("", "the pipeline state", None),
        ),
    ),
    (
        "Encode and submit (CPU)",
        (
            ("", "device, command queue", "device"),
            ("", "command buffer, encoder", "host"),
            ("m", "dispatchThreads(", None),
            ("m", "  grid 1024 × 1024,", None),
            ("m", "  threadgroup 32 × 8)", None),
            ("", "commit, then wait", "host"),
        ),
    ),
    (
        "Run on the M5 GPU",
        (
            ("", "1,048,576 threads", "gpu"),
            ("draw", "", None),
            ("draw", "", None),
            ("draw", "", None),
            ("", "SIMD group: 32 threads", None),
            ("", "unified memory: no copy", None),
        ),
    ),
)


def matrices(x: float, y: float) -> str:
    """A · X + B → Y at 4 x 4, with the row, the column, and the element of one thread in its colour."""
    c = 9
    out = []

    def grid(gx: float, rows: int, cols: int, lit: set[tuple[int, int]], solid: bool, name: str) -> None:
        for r in range(rows):
            for k in range(cols):
                on = (r, k) in lit
                fill = THREAD if on else "#ffffff"
                op = "1" if (on and solid) else ("0.35" if on else "1")
                out.append(
                    f"<rect x='{gx + k * c}' y='{y + r * c}' width='{c - 1}' height='{c - 1}' fill='{fill}' "
                    f"fill-opacity='{op}' stroke='#9a9a9a' stroke-width='0.6'/>"
                )
        out.append(
            f"<text class='m' x='{gx + cols * c / 2}' y='{y + rows * c + 13}' font-size='10.5' fill='#666' "
            f"text-anchor='middle'>{name}</text>"
        )

    grid(x + 10, 4, 4, {(1, k) for k in range(4)}, False, "A")
    grid(x + 58, 4, 4, {(r, 2) for r in range(4)}, False, "X")
    grid(x + 106, 4, 1, {(1, 0)}, False, "B")
    grid(x + 140, 4, 4, {(1, 2)}, True, "Y")
    for sx, sign in ((x + 50, "·"), (x + 98, "+"), (x + 124, "→")):
        out.append(f"<text x='{sx}' y='{y + 22}' font-size='13' fill='#191919'>{sign}</text>")
    return "".join(out)


def thread_grid(x: float, y: float) -> str:
    """Threads as dots, threadgroups as tiles, one SIMD group and one thread lit (drawn small)."""
    out = []
    cols, rows, step, tw, th = 16, 6, 10, 4, 2
    for ty in range(rows // th):
        for tx in range(cols // tw):
            lit = (tx, ty) == (1, 0)
            out.append(
                f"<rect x='{x + tx * tw * step - 1}' y='{y + ty * th * step - 1}' width='{tw * step - 2}' "
                f"height='{th * step - 2}' rx='3' fill='{'#ffffff' if lit else 'none'}' "
                f"stroke='{'#191919' if lit else '#b9c9b9'}' stroke-width='{1.2 if lit else 0.8}'/>"
            )
    for r in range(rows):
        for k in range(cols):
            one = (r, k) == (0, 6)
            out.append(
                f"<circle cx='{x + k * step + 4}' cy='{y + r * step + 4}' r='{2.8 if one else 2}' "
                f"fill='{THREAD if one else '#7a8a7a'}'/>"
            )
    out.append(
        f"<rect x='{x + 4 * step}' y='{y}' width='{4 * step - 4}' height='8' rx='4' fill='none' "
        f"stroke='{THREAD}' stroke-width='1' stroke-dasharray='2 2'/>"
    )
    out.append(
        f"<text x='{x}' y='{y + rows * step + 12}' font-size='10.5' fill='#666'>tile = threadgroup of 32 × 8</text>"
    )
    return "".join(out)


def pipeline_figure() -> str:
    """The path from the math to the M5: five boxes, the shader cache, and which stages run once or each call."""
    w, gap, top, h = 194, 13, 44, 192
    xs = [8 + i * (w + gap) for i in range(len(BOXES))]
    slot = 28
    parts = []
    for i, (x, (title, lines)) in enumerate(zip(xs, BOXES, strict=True)):
        fill = "#eef7ef" if i == len(BOXES) - 1 else "#f6f7f9"
        parts.append(f"<rect x='{x}' y='{top}' width='{w}' height='{h}' rx='8' fill='{fill}' stroke='#c2c2c2'/>")
        parts.append(
            f"<text x='{x + 12}' y='{top - 12}' font-size='13' font-weight='600' fill='#191919'>{esc(title)}</text>"
        )
        for j, (cls, text, stage) in enumerate(lines):
            y = top + 28 + j * slot
            if cls == "draw":
                continue
            tx = x + 12
            if stage:
                color = THREAD if stage == "thread" else COLOR[stage][0]
                parts.append(f"<rect x='{x + 10}' y='{y - 10}' width='10' height='10' rx='2' fill='{color}'/>")
                tx = x + 26
            size = 11 if cls == "m" else 12
            parts.append(
                f"<text class='{cls}' x='{tx}' y='{y}' font-size='{size}' fill='#191919' style='white-space:pre'>"
                f"{esc(text)}</text>"
            )
        if i < len(BOXES) - 1:
            parts.append(
                f"<path d='M{x + w + 1} {top + h / 2} h{gap - 5}' stroke='#666' stroke-width='1.5' "
                "marker-end='url(#arr)'/>"
            )
    parts.append(matrices(xs[0], top + 44))
    parts.append(thread_grid(xs[4] + 16, top + 44))
    cx = xs[2]
    parts.append(
        f"<rect x='{cx}' y='{top + h + 10}' width='{w}' height='28' rx='6' fill='#fff' stroke='#c2c2c2' "
        "stroke-dasharray='4 3'/>"
        f"<text x='{cx + 12}' y='{top + h + 28}' font-size='11.5' fill='#666'>shader cache: keeps both results</text>"
    )
    by = top + h + 58

    def bracket(x0: float, x1: float, text: str) -> str:
        return (
            f"<path d='M{x0} {by - 6} v6 H{x1} v-6' fill='none' stroke='#666' stroke-width='1.2'/>"
            f"<text x='{(x0 + x1) / 2}' y='{by + 16}' font-size='12' fill='#666' text-anchor='middle'>"
            f"{esc(text)}</text>"
        )

    parts.append(bracket(xs[2], xs[3] + 96, "one time per process: the device, the compiles, the buffers"))
    parts.append(bracket(xs[3] + 106, xs[4] + w, "each call: encode, commit, GPU, wait"))
    defs = (
        "<defs><marker id='arr' viewBox='0 0 8 8' refX='7' refY='4' markerWidth='7' markerHeight='7' "
        "orient='auto'><path d='M0 0 L8 4 L0 8 z' fill='#666'/></marker></defs>"
    )
    return (
        f"<svg viewBox='0 0 1040 {by + 24}' role='img' aria-label='The path from the math to the M5 GPU'>"
        f"{defs}{''.join(parts)}</svg>"
    )


def stacked_bars(rows: list[tuple[str, dict[str, float], float]], scale_max: float, tick: float) -> str:
    """Horizontal stacked bars: segments in stage order with 2 px surface gaps, the whole value at the bar end."""
    left, plot, row_h, bar_h = 178, 760, 40, 22
    height = 14 + row_h * len(rows) + 22
    px = plot / scale_max
    out = []
    t = 0.0
    while t <= scale_max + 1e-9:
        x = left + t * px
        out.append(f"<line x1='{x}' x2='{x}' y1='6' y2='{height - 22}' stroke='#e7e7e7'/>")
        out.append(f"<text x='{x}' y='{height - 6}' font-size='11' fill='#666' text-anchor='middle'>{t:g}</text>")
        t += tick
    out.append(f"<text x='{left + plot + 30}' y='{height - 6}' font-size='11' fill='#666'>ms</text>")
    for r, (label, parts, total) in enumerate(rows):
        y = 10 + r * row_h
        mid = y + bar_h / 2 + 4
        out.append(
            f"<text x='{left - 10}' y='{mid}' font-size='12.5' fill='#191919' text-anchor='end'>{esc(label)}</text>"
        )
        x = float(left)
        keys = [k for k in NAME if parts.get(k, 0) > 0]
        for i, key in enumerate(keys):
            width = parts[key] * px
            fill, ink = COLOR[key]
            shown = max(width - (2 if i < len(keys) - 1 else 0), 0.8)
            out.append(
                f"<rect x='{x:.1f}' y='{y}' width='{shown:.1f}' height='{bar_h}' rx='3' fill='{fill}'>"
                f"<title>{esc(label)}: {esc(NAME[key])}, {parts[key]:.2f} ms</title></rect>"
            )
            text = f"{parts[key]:.1f}"
            if width >= 7 * len(text) + 12:
                out.append(
                    f"<text x='{x + 6:.1f}' y='{mid}' font-size='11' font-weight='600' fill='{ink}'>{text}</text>"
                )
            x += width
        out.append(
            f"<text x='{x + 8:.1f}' y='{mid}' font-size='12.5' font-weight='600' fill='#191919'>{total:.1f} ms</text>"
        )
    return f"<svg viewBox='0 0 1040 {height}' role='img'>{''.join(out)}</svg>"


def legend(keys: list[str]) -> str:
    items = "".join(f"<span style='--c:{COLOR[k][0]}'>{esc(NAME[k])}</span>" for k in NAME if k in keys)
    return f"<div class='legend'>{items}</div>"


def data_table(cells: dict[str, Any]) -> str:
    """The values of the charts, for a reader of the HTML page (hidden in print)."""
    head = "<tr><th>stage (median, ms)</th>" + "".join(f"<th>{esc(CELL_LABEL[c])}</th>" for c in CELLS) + "</tr>"
    rows = [
        f"<tr><td>{esc(NAME[k])}</td>" + "".join(f"<td>{first_call(cells[c])[k]:.3f}</td>" for c in CELLS) + "</tr>"
        for k in NAME
    ]
    rows.append(
        "<tr><td>first call, whole</td>"
        + "".join(f"<td>{cells[c]['first_result']['median']:.2f}</td>" for c in CELLS)
        + "</tr>"
    )
    rows.append(
        "<tr><td>each later call, whole</td>"
        + "".join(f"<td>{cells[c]['steady_dispatch']['totalMs']['median']:.3f}</td>" for c in CELLS)
        + "</tr>"
    )
    return f"<details><summary>Data of the charts</summary><table>{head}{''.join(rows)}</table></details>"


def page(rec: dict[str, Any]) -> str:
    cells = rec["cells"]
    sdk = rec["platform"]["sdk_versions"]
    cfg = rec["workload"]["configuration"]
    proto = rec["protocol"]
    first = {c: first_call(cells[c]) for c in CELLS}
    sc, sw, mc = first["source cold"], first["source warm"], first["metallib cold"]
    total = {c: cells[c]["first_result"]["median"] for c in CELLS}
    steady = steady_call(cells["metallib warm"])
    steady_total = cells["metallib warm"]["steady_dispatch"]["totalMs"]["median"]
    calls = cells["metallib warm"]["steady_dispatch"]["gpuMs"]["count"]
    gflops = 2 * cfg["shape"]["m"] * cfg["shape"]["k"] * cfg["shape"]["n"] / steady["gpu"] / 1e6
    err = max(c["max_abs_error"] for c in cells.values())
    swift = sdk["swift"].split(" (")[0].replace("Apple Swift version", "Swift")

    chart1 = stacked_bars([(CELL_LABEL[c], first[c], total[c]) for c in CELLS], 70, 10)
    chart2 = stacked_bars(
        [
            ("first call, .metallib warm", first["metallib warm"], total["metallib warm"]),
            ("each later call", steady, steady_total),
        ],
        25,
        5,
    )

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Apple GPU and Metal bring-up</title>
<style>{STYLE}</style></head><body><main>
<h1>Apple GPU and Metal bring-up</h1>
<p>I set up the Apple toolchain on a new MacBook Pro M5 and ran one fused kernel, Y = gelu(A·X + B), on its GPU
from Swift. Then I timed each stage of its first call and of later calls. The first call takes
{total["source cold"]:.0f} ms, but the kernel itself takes only {steady["gpu"]:.1f} ms. The compile and the device
take most of the rest, and the shader cache of macOS removes the compile.</p>

<div class="keep">{pipeline_figure()}
<p class="cap">The path of one kernel. The math becomes a Metal Shading Language (MSL) kernel with one thread per
element of Y. Metal compiles it in two halves and keeps both results in a shader cache. The CPU then records one
dispatch in a command buffer, and the GPU runs the grid. Violet marks one thread: the row of A and the column of X
that it reads, and the element of Y that it writes. The GPU grid is drawn small: a dot is a thread, a tile is a
threadgroup, and the dashed row is one SIMD group. A coloured square marks a stage of the charts below.</p></div>

<h2>Method</h2>
<p>The machine is a MacBook Pro with the Apple M5: 10 CPU cores (4 performance, 6 efficiency), 10 GPU cores with
Metal 4, and 16 GiB of unified memory, on macOS {esc(sdk["macOS"])}. On this GPU, {cfg["threadExecutionWidth"]}
threads run together as one SIMD group, and one threadgroup can hold up to {cfg["maxTotalThreadsPerThreadgroup"]}
threads. The bring-up needs two installs from Apple and the Python environment of the repository. It needs no
Homebrew, no CMake, and no Python Metal library.</p>
<ol>
<li><b>Xcode {esc(sdk["sdk"])}</b> from the App Store, started one time to install the system parts. It brings
{esc(swift)} and the Metal framework.</li>
<li><b>The Metal Toolchain</b>, the offline compiler for MSL (838.9 MB):
<code>xcodebuild -downloadComponent MetalToolchain</code>. Xcode does not include it. The OS can compile MSL text at
run time without it, but <code>xcrun metal</code> and the build of a <code>.metallib</code> fail.</li>
<li><b>Python</b>: <code>uv sync</code>. The test compares the GPU with numpy, so no new package is necessary.</li>
<li><b>A Swift package</b> (<code>topics/apple_gpu_bringup/src</code>) with the kernel <code>linear_gelu.metal</code>
as a resource. <code>swift build</code> compiles the kernel into <code>default.metallib</code>. The program can then
load the kernel in two ways: it compiles the MSL source at run time, or it loads the <code>.metallib</code>.</li>
<li><b>Check and measure</b>: <code>uv run pytest topics/apple_gpu_bringup</code> compares Y with numpy for both ways.
Then <code>uv run python -m topics.apple_gpu_bringup.src.measure</code> times the stages.</li>
</ol>
<p>The program reads the CPU clock (<code>CACurrentMediaTime</code>) before and after each setup call: the device,
the command queue, the library, the function, the pipeline state, and the buffers. For each call of the kernel, the
command buffer gives the times when the GPU starts and ends, on the same clock. The CPU clock around them gives the
encode, the wait for the GPU to start, and the wait to return. A cold run deletes the shader cache of the user before
the process, so Metal must compile again. A warm run finds the compiled kernel in the cache. Each of the four cases ran
in 20 processes. Each process made {proto["warmup"]} warm-up calls and {proto["repeats"]} timed calls, with a
threadgroup of {cfg["threadgroup"][0]} × {cfg["threadgroup"][1]}, on AC power. The charts show the medians.</p>

<h2>Result</h2>
<p>The kernel is correct. The largest difference from a float64 computation is {err:.1e}, a few units in the last
place of float32. The GPU sums along K in its own order with fused multiply-adds, so the result is close but not
bit-exact.</p>

<div class="keep"><h3>The first call: the compile and the device take most of the time</h3>
{legend(list(NAME))}
{chart1}
<p class="cap">The first call of one process, from the device to the result. Four cases: two ways to load the
kernel, each with an empty (cold) or a full (warm) shader cache. Each segment is the median of its stage. The number at the end is
the median of the whole first call.</p></div>
<ul>
<li>With a cold cache, the compile from MSL costs {sc["library"]:.1f} ms (the library) and {sc["pipeline"]:.1f} ms
(the pipeline state). The first run on the GPU also took {sc["gpu"]:.1f} ms, against {sw["gpu"]:.1f} ms later. I
have not measured why.</li>
<li>The <code>.metallib</code> skips the compile of the MSL text, but its cold pipeline state takes
{mc["pipeline"]:.1f} ms, more than the source path. So it saves {total["source cold"] - total["metallib cold"]:.0f} ms
in total, not the full {sc["library"]:.0f} ms. The cause is not measured yet.</li>
<li>With a warm cache, both compiles take less than 0.3 ms, and the two ways take the same time, about
{total["source warm"]:.0f} ms. The device ({sw["device"]:.0f} ms) is then the largest stage, and the kernel
({sw["gpu"]:.1f} ms) is the second.</li>
</ul>

<div class="keep"><h3>Later calls: the GPU takes almost all of the time</h3>
{chart2}
<p class="cap">The first call of a warm process, and each later call of the same process (median of {calls}
calls). The colours are those of the chart above.</p></div>
<p>A process that keeps its pipeline state pays the setup one time. After that, one call takes {steady_total:.2f} ms,
and the GPU takes {steady["gpu"]:.2f} ms of it ({gflops:.0f} GFLOP/s). The CPU adds only {steady["host"]:.2f} ms to
encode, commit, and return. This kernel is the simplest form: one thread per element, and no reuse of A and X in fast
memory. The next steps are a sweep of the threadgroup size, a comparison of separate and fused kernels, and a port of
the program to Metal 4.</p>
{data_table(cells)}
</main></body></html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--record", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(page(json.loads(args.record.read_text())))
    print(args.out)


if __name__ == "__main__":
    main()
