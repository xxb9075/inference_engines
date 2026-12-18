"""Write the team report of the context-length study: one self-contained HTML file.

The report has an abstract without a heading, then Methods, Results, and Discussion. The tables of measured values
come from the records: `results.json` of the sweep (`results.py`), and the records of the short baseline
and of the memory settings. The text file holds the words: the title, the method tables, the
captions, and the discussion. The kernel floors come from the cost model. The script puts the figures in
as inline SVG, so the page needs no network and no other file.

Run from the repository root:

    uv run python -m topics.context_length.src.report --results <results.json> --text <report.json> \
        --baseline <record.json> --settings <record.json> --figures <dir> --out <index.html>
"""

import argparse
import html
import json
import re
from pathlib import Path
from typing import Any

from topics.attention.src.cost import RTX_4090_MEASURED
from topics.inference_basics.src.cost import (
    Machine,
    TextConfig,
    attention_score_flops,
    causal_pairs,
    flops_per_token,
    kv_bytes_per_token,
    layer_matrix_params,
    linear_state_bytes,
    table_params,
)

L_MAX = 262_144
REPLY_MIDDLE = 128
"""The decode floor uses the context at the middle of the reply of 256 tokens."""

STYLE = """
:root { --ink:#191919; --ink2:#5f5f5f; --line:#e3e3e3; --blue:#257de0; --bg:#ffffff; --tint:#f5f7fa; }
* { box-sizing: border-box; }
body { margin: 0; font: 15px/1.55 Inter, "Segoe UI", system-ui, sans-serif; color: var(--ink); background: var(--bg); }
main { max-width: 1080px; margin: 0 auto; padding: 32px 28px 64px; }
h1 { font-size: 26px; line-height: 1.25; margin: 0 0 6px; }
h2 { font-size: 20px; margin: 36px 0 8px; padding-top: 10px; border-top: 1px solid var(--line); }
h3 { font-size: 16px; margin: 24px 0 6px; }
p, ul { margin: 6px 0; max-width: 880px; }
li { margin: 3px 0; }
.sub { color: var(--ink2); margin: 0 0 14px; }
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; margin: 14px 0; }
.tile { border: 1px solid var(--line); border-radius: 8px; padding: 10px 12px; }
.tile .k { font-weight: 600; font-size: 13px; }
.tile .v { white-space: nowrap; font: 600 16px/1.3 "JetBrains Mono", ui-monospace, monospace; }
.tile .l { color: var(--ink2); font-size: 13px; }
table { border-collapse: collapse; width: 100%; font-size: 13px; margin: 4px 0; }
th, td { padding: 5px 8px; border-bottom: 1px solid var(--line); text-align: right; vertical-align: top; }
th { color: var(--ink2); font-weight: 600; background: var(--tint); }
td.t, th.t { text-align: left; }
td .s { display: block; white-space: nowrap; color: var(--ink2); font-size: 11.5px; }
.scroll { overflow-x: auto; }
.cap { color: var(--ink2); font-size: 13.5px; max-width: 900px; margin: 14px 0 4px; }
.cap b, figcaption b { color: var(--ink); }
figure { margin: 18px 0 26px; }
figure svg { width: 100%; height: auto; }
figcaption { color: var(--ink2); font-size: 13.5px; max-width: 900px; }
nav a { margin-right: 14px; color: var(--blue); text-decoration: none; font-size: 14px; }
code { font-family: "JetBrains Mono", ui-monospace, monospace; font-size: 12.5px; background: var(--tint); padding: 1px 4px; border-radius: 3px; }
@media print {
  @page { size: A4; margin: 12mm; }
  body { font-size: 12px; }
  main { max-width: none; padding: 0; }
  table { font-size: 10px; }
  th, td { padding: 3px 5px; }
  td .s { white-space: normal; font-size: 9px; }
  code { font-size: 10px; }
  .scroll { overflow: visible; }
  figure, .tiles, tr { break-inside: avoid; }
  h2, h3, .cap { break-after: avoid; }
}
"""


def esc(text: Any) -> str:
    """Escape a value for HTML. Text in backticks becomes code. A number keeps its % on the same line."""
    return re.sub(r"`([^`]+)`", r"<code>\1</code>", html.escape(str(text))).replace(" %", "&nbsp;%")


def tokens(value: float) -> str:
    """Format a token count as 1K, 32K, 254K."""
    return f"{value / 1024:.0f}K" if value >= 1024 else f"{value:.0f}"


def ms(value: float) -> str:
    """Format a time in ms with a unit that a reader can compare."""
    return f"{value / 1e3:.2f} s" if value >= 1000 else f"{value:.1f} ms" if value >= 10 else f"{value:.2f} ms"


def svg(path: Path) -> str:
    """The inline SVG of one figure, without the XML header, at most 1.33 times its size in points."""
    text = path.read_text()
    text = text[text.index("<svg") :]
    width = re.search(r'width="([\d.]+)pt"', text)
    if width:
        text = text.replace("<svg", f'<svg style="max-width:{1.33 * float(width.group(1)):.0f}px"', 1)
    return text


def table(
    head: list[str], rows: list[list[Any]], text_columns: int = 1, raw: bool = False, left: tuple[int, ...] = ()
) -> str:
    """A table. The first `text_columns` columns and the `left` columns are left-aligned. `raw` cells are HTML."""

    def cell(i: int, c: Any, tag: str) -> str:
        return f"<{tag} class='{'t' if i < text_columns or i in left else ''}'>{c if raw and tag == 'td' else esc(c)}</{tag}>"

    th = "".join(cell(i, h, "th") for i, h in enumerate(head))
    body = "".join("<tr>" + "".join(cell(i, c, "td") for i, c in enumerate(r)) + "</tr>" for r in rows)
    return f"<div class='scroll'><table><tr>{th}</tr>{body}</table></div>"


class Numbering:
    """Numbers the tables and the figures in the order of the page."""

    def __init__(self, captions: dict[str, str], figures: Path) -> None:
        self.captions, self.figures = captions, figures
        self.tables = self.figs = 0

    def table(self, key: str, body: str) -> str:
        """A numbered caption above a table."""
        self.tables += 1
        return f"<p class='cap' id='t-{key}'><b>Table {self.tables}.</b> {esc(self.captions[key])}</p>{body}"

    def figure(self, name: str) -> str:
        """A numbered figure with its caption below it, or nothing when the SVG does not exist."""
        path = self.figures / f"context_length_{name}.svg"
        if not path.exists():
            return ""
        self.figs += 1
        caption = f"<b>Figure {self.figs}.</b> {esc(self.captions[name])}"
        return f"<figure id='f-{name}'>{svg(path)}<figcaption>{caption}</figcaption></figure>"


def tiles(points: list[dict[str, Any]], load: dict[str, Any] | None) -> str:
    """The headline numbers, each from the shortest to the longest prompt of the sweep."""
    base, top = points[0], points[-1]
    span = f"{base['length']:,} to {top['length']:,} prompt tokens"
    found = sum(round(p["retrieval"]["found"] * p["retrieval"]["trials"]) for p in points if p.get("retrieval"))
    trials = sum(p["retrieval"]["trials"] for p in points if p.get("retrieval"))
    cells = [
        ("Wait for the first token (TTFT)", f"{ms(base['ttft_ms']['median'])} → {ms(top['ttft_ms']['median'])}", f"{top['ratio_to_base']['ttft']:,.0f}x, {span}"),
        ("Time per output token (TPOT)", f"{base['tpot_ms']['median']:.2f} → {top['tpot_ms']['median']:.2f} ms", f"{top['ratio_to_base']['tpot']:.2f}x, {span}"),
        ("KV cache pool, one request", f"{100 * top['state']['kv_use_max']:.1f} %", f"used at {top['length']:,} tokens, so {top['predicted']['fit']} such requests fit"),
        ("Hidden code returned", f"{found} of {trials}", f"a 7-digit code in the prompt, {span}, 3 depths"),
    ]  # fmt: skip
    if load:
        cells.append(
            (
                "Long prompts at once",
                f"{load['state']['running_max']:.0f} of {load['requests']}",
                f"ran together, of {load['requests']} prompts of {top['length']:,} tokens sent at once",
            )
        )
    body = "".join(
        f"<div class='tile'><div class='k'>{esc(k)}</div><div class='v'>{esc(v)}</div><div class='l'>{esc(t)}</div></div>"
        for k, v, t in cells
    )
    return f"<div class='tiles'>{body}</div>"


def baseline_table(record: dict[str, Any]) -> str:
    """The short baseline at 1 and at 32 requests at a time."""
    values = {s["name"]: s for s in record["summary"]}
    rows = []
    for n, label in (("1", "1"), ("32", "32")):

        def get(metric: str, n: str = n) -> dict[str, Any]:
            return values[f"{metric}, {n} at a time"]

        ttft, tpot = get("TTFT"), get("TPOT")
        rows.append([
            label,
            f"{ttft['value']:.1f}<span class='s'>{ttft['spread'].rsplit(',', 1)[0]}</span>",
            f"{tpot['value']:.2f}<span class='s'>{tpot['spread'].rsplit(',', 1)[0]}</span>",
            f"{get('request latency')['value']:,.0f}",
            f"{get('output token throughput')['value']:,.1f}",
            tpot["spread"].rsplit("n ", 1)[1],
        ])  # fmt: skip
    head = ["Requests at a time", "TTFT (ms)", "TPOT (ms)", "Request latency (ms)", "Output (tok/s)", "Requests"]
    return table(head, rows, raw=True)


def settings_table(record: dict[str, Any]) -> str:
    """The memory plan of each start of the server, from the record of the memory settings."""
    values = {x["name"]: x for x in record["summary"]}
    rows = []
    for key, command in record["workload"]["configuration"].items():
        flags = " ".join(command.split()[5:]) or "(defaults)"
        failed = values.get(f"{key}: start")
        if failed:
            rows.append([flags, "", "", "", "", f"failed: {failed['note'].split(': ', 1)[1][:150]}…"])
            continue

        def get(metric: str, key: str = key) -> float:
            return values[f"{key}: {metric}"]["value"]

        rows.append([
            flags, f"{get('memory available for the KV cache'):.2f}", f"{get('KV blocks'):,.0f}", f"{get('KV cache'):.2f}",
            f"{get('maximum concurrency at max_model_len'):.2f}", f"{get('GPU memory in use when ready'):,.0f} MiB",
        ])  # fmt: skip
    head = [
        "Flags",
        "Free for KV (GiB)",
        "KV blocks",
        "KV pool (GiB)",
        "Requests at max length",
        "GPU memory, or error",
    ]
    return table(head, rows, left=(5,))


def sweep_table(points: list[dict[str, Any]]) -> str:
    """One row per prompt length: latency, rates, pool, memory, power."""
    rows = []
    for p in points:
        rows.append([
            f"{p['length']:,}<span class='s'>{100 * p['fraction_of_max']:.1f} % of max</span>",
            f"{ms(p['ttft_ms']['median'])}<span class='s'>{p['ratio_to_base']['ttft']:,.1f}x, predicted {ms(p['predicted']['ttft_ms'])}</span>",
            f"{p['prefill_tok_s']:,.0f}",
            f"{p['tpot_ms']['median']:.2f}<span class='s'>{p['ratio_to_base']['tpot']:.2f}x, predicted {p['predicted']['tpot_ms']:.2f}</span>",
            f"{p['decode_tok_s']:.0f}",
            f"{100 * p['state']['kv_use_max']:.2f} %<span class='s'>predicted {100 * p['predicted']['kv_use']:.2f} %</span>",
            f"{p['predicted']['fit']}",
            f"{p['state']['gpu_memory_mib_max']:,.0f}",
            f"{p['state']['power_w_median']:.0f}",
            f"{p['failed']}",
        ])  # fmt: skip
    head = [
        "Prompt tokens", "TTFT", "Prefill (tok/s)", "TPOT (ms)", "Decode (tok/s)", "KV pool, peak",
        "Requests that fit", "GPU memory (MiB)", "Power (W)", "Failed",
    ]  # fmt: skip
    return table(head, rows, raw=True)


def load_table(load: dict[str, Any]) -> str:
    """The first token and the end of each request of the load step."""
    rows = [
        [i + 1, f"{r['ttft_s']:.1f}", f"{r['e2el_s']:.1f}", f"{r['e2el_s'] - r['ttft_s']:.1f}"]
        for i, r in enumerate(sorted(load["per_request"], key=lambda r: r["ttft_s"]))
    ]
    return table(["Request, by first token", "First token (s)", "Last token (s)", "Decode of 256 tokens (s)"], rows)


def limit_table(limit: list[dict[str, Any]]) -> str:
    """The prompts at the edge of the maximum context and what the server did with each."""
    rows = [
        [f"{r['length']:,}", f"{r['length'] - L_MAX:+,}", r["max_tokens"], r["status"],
         f"finish reason `{r['finish_reason']}`, {r['completion_tokens']} tokens" if r["status"] == 200
         else r.get("error", "")[:170] + ("…" if len(r.get("error", "")) > 170 else "")]
        for r in limit
    ]  # fmt: skip
    return table(
        ["Prompt tokens", "Against the maximum", "max_tokens", "HTTP status", "Reply or error"], rows, 1, left=(4,)
    )


KINDS = [
    ("matrix", "Layer weight matrices"),
    ("unembed", "Unembed matrix"),
    ("attention", "Full attention"),
    ("gated_deltanet", "Gated DeltaNet"),
    ("norm", "Norms"),
    ("other", "Other"),
]


def kernel_table(kernels: dict[str, Any]) -> str:
    """One decode step per kernel kind at each profiled length (ms), then the prefill share at both ends."""
    lengths = sorted(kernels["points"], key=int)
    ends = (lengths[0], lengths[-1])
    points = kernels["points"]

    def share(length: str, kind: str) -> str:
        prefill = points[length]["prefill"]
        return f"{100 * prefill.get(kind, 0.0) / sum(prefill.values()):.1f} %"

    rows = [
        [label] + [f"{points[n]['decode_step'].get(kind, 0.0):.3f}" for n in lengths] + [share(n, kind) for n in ends]
        for kind, label in KINDS
    ]
    rows.append(
        ["Sum"]
        + [f"{sum(points[n]['decode_step'].values()):.3f}" for n in lengths]
        + [f"{sum(points[n]['prefill'].values()) / 1e3:.2f} s" for n in ends]
    )
    head = (
        ["Kernel kind"]
        + [f"Decode step, {tokens(int(n))} (ms)" for n in lengths]
        + [f"Prefill share, {tokens(int(n))}" for n in ends]
    )
    return table(head, rows)


def efficiency_table(kernels: dict[str, Any], c: TextConfig, m: Machine) -> str:
    """Each kernel kind near the maximum against its floor from the cost model."""
    length = max(kernels["points"], key=int)
    point, n = kernels["points"][length], int(length)
    b = c.bytes_per_weight
    prefill, step = point["prefill"], point["decode_step"]
    context = n + REPLY_MIDDLE
    rows = [
        # (kind, phase, work or bytes, measured ms, unit of the work)
        ("Layer weight matrices", "prefill", n * flops_per_token(c), prefill["matrix"], "FLOP"),
        ("Full attention", "prefill", attention_score_flops(c, causal_pairs(n)), prefill["attention"], "FLOP"),
        ("Layer weight matrices", "decode", layer_matrix_params(c) * b, step["matrix"], "B"),
        ("Unembed matrix", "decode", table_params(c) * b, step["unembed"], "B"),
        ("Full attention", "decode", kv_bytes_per_token(c) * context, step["attention"], "B"),
        ("Gated DeltaNet", "decode", 2 * c.linear_attention_layers * linear_state_bytes(c), step["gated_deltanet"], "B"),
    ]  # fmt: skip
    out = []
    for kind, phase, amount, measured, unit in rows:
        rate = m.flops_per_second if unit == "FLOP" else m.bytes_per_second
        floor = 1e3 * amount / rate
        work = f"{amount / 1e12:,.1f} TFLOP" if unit == "FLOP" else f"{amount / 1e9:.3f} GB"
        roof = "compute" if unit == "FLOP" else "memory"
        out.append([kind, phase, work, ms(measured), ms(floor), roof, f"{floor / measured:.2f}"])
    head = ["Kernel kind", "Phase", "Work or bytes", "Measured", "Floor", "Roof", "Fraction of roof"]
    return table(head, out, 2)


def paragraph(items: list[str]) -> str:
    """Sentences that lead into the tables and figures of one result."""
    return f"<p>{esc(' '.join(items))}</p>"


def bullets(items: list[str]) -> str:
    """A list of short points."""
    return "<ul>" + "".join(f"<li>{esc(i)}</li>" for i in items) + "</ul>"


def page(
    results: dict[str, Any],
    text: dict[str, Any],
    baseline: dict[str, Any],
    settings: dict[str, Any],
    figures: Path,
) -> str:
    """The whole report."""
    points, load, kernels = results["points"], results.get("load"), results["kernels"]
    n = Numbering(text["captions"], figures)
    nav = [("methods", "1 Methods"), ("results", "2 Results"), ("discussion", "3 Discussion")]
    lead = text["results"]
    parts = [
        f"<h1>{esc(text['title'])}</h1>" + (f"<p class='sub'>{esc(text['subtitle'])}</p>" if text.get("subtitle") else ""),
        "<nav>" + "".join(f"<a href='#{a}'>{esc(t)}</a>" for a, t in nav) + "</nav>",
        "".join(f"<p>{esc(q)}</p>" for q in text["introduction"]),
        tiles(points, load),
        bullets(text["summary"]),
        "<h2 id='methods'>1 Methods</h2>",
        paragraph(text["methods"]),
        n.table("setup", table(["Item", "Value"], text["setup"], text_columns=2)),
        n.table("experiments", table(["Experiment", "Code", "Workload and context", "Repeats", "Output"], text["experiments"], 5)),
        n.table("metrics", table(["Metric", "Definition", "Instrument"], text["metrics"], 3)),
        "<h2 id='results'>2 Results</h2>",
        "<h3>2.1 Model: answer quality</h3>",
        paragraph(lead["model"]),
        n.figure("retrieval"),
        "<h3>2.2 Server: speed and memory</h3>",
        paragraph(lead["baseline"]),
        n.table("baseline", baseline_table(baseline)),
        n.table("settings", settings_table(settings)),
        paragraph(lead["sweep"]),
        n.table("sweep", sweep_table(points)),
        n.figure("overview"),
        n.figure("latency"),
        n.figure("capacity"),
    ]  # fmt: skip
    if load:
        parts += [paragraph(lead["load"]), n.figure("load"), n.table("load_table", load_table(load))]
    if results.get("limit"):
        parts += [paragraph(lead["limit"]), n.table("limit", limit_table(results["limit"]))]
    parts += [
        "<h3>2.3 GPU: where the time goes</h3>",
        paragraph(lead["kernel"]),
        n.figure("breakdown"),
        n.table("kernels", kernel_table(kernels)),
        "<h2 id='discussion'>3 Discussion</h2>",
        "<h3>3.1 Kernels against the peak of the GPU</h3>",
        n.table("efficiency", efficiency_table(kernels, TextConfig(), RTX_4090_MEASURED)),
        bullets(text["discussion"]["kernels"]),
        "<h3>3.2 Measured against predicted speed</h3>",
        bullets(text["discussion"]["latency"]),
        "<h3>3.3 Capacity, scheduling, and the limit</h3>",
        bullets(text["discussion"]["capacity"]),
        "<h3>3.4 Options for long contexts</h3>",
        n.table("levers", table(text["levers"]["head"], text["levers"]["rows"], 4)),
        f"<p>{esc(text['deep_dive'])} <a href='report.html'>report.html</a></p>",
    ]  # fmt: skip
    return (
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        f"<title>{esc(text['title'])}</title><style>{STYLE}</style></head><body><main>"
        + "\n".join(p for p in parts if p)
        + "</main></body></html>\n"
    )


def main() -> None:
    """Read the records, the text and the figures, and write the report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True, help="results.json of the sweep")
    parser.add_argument("--text", type=Path, required=True, help="JSON file with the words of the report")
    parser.add_argument("--baseline", type=Path, required=True, help="record.json of the short baseline")
    parser.add_argument("--settings", type=Path, required=True, help="record.json of the memory settings")
    parser.add_argument("--figures", type=Path, required=True, help="directory of the SVG figures")
    parser.add_argument("--out", type=Path, required=True, help="the HTML file to write")
    args = parser.parse_args()
    results = json.loads(args.results.read_text())
    text = json.loads(args.text.read_text())
    baseline = json.loads(args.baseline.read_text())
    settings = json.loads(args.settings.read_text())
    args.out.write_text(page(results, text, baseline, settings, args.figures))
    print(args.out)


if __name__ == "__main__":
    main()
