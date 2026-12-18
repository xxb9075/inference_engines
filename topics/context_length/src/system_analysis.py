"""Write the analysis file of Qwen3.5-2B on vLLM at three operating points, for the report of `teach-ai-system`.

The points are one decode step at a context of 1,152 tokens, one decode step at 260,224 tokens, and the prefill
of 260,096 tokens. The analysis divides the work into blocks: the Gated DeltaNet mixers, the full-attention
mixers, the MLPs, the norms, the unembed operator, and the other kernels. Each block gets its work and its bytes
from the cost model at each point. Each block gets its time from the kernel split of the profiled requests
(`kernel_split.py`). The attention kernels, the Gated DeltaNet kernels and the norms are measured as they are.
The time of the matrix kernels is one measured sum, and the script divides it between the blocks by their
weight bytes, so that part is fitted. A sweep adds the measured trend over all prompt lengths.

Run from the repository root:

    uv run python -m topics.context_length.src.system_analysis --results <results.json> --text <text.json> --out analysis.json
"""

import argparse
import json
import math
from pathlib import Path
from typing import Any

from topics.attention.src.cost import RTX_4090_MEASURED
from topics.inference_basics.src.cost import (
    TextConfig,
    attention_matrix_params,
    attention_score_flops,
    causal_pairs,
    gated_delta_net_matrix_params,
    kv_bytes_per_token,
    linear_state_bytes,
    mlp_params,
    table_params,
)

SHORT, LONG = "1024", "260096"
REPLY_MIDDLE = 128
STEP_TOKENS = 1728  # the prefill tokens of one scheduler step: 3 blocks of 576 (the note, "Setup")
LAYER_BLOCKS = ("Gated DeltaNet mixers", "Full-attention mixers", "MLPs")


def census(c: TextConfig, context: int) -> dict[str, dict[str, float]]:
    """The work (FLOP) and the bytes of each block in one decode step at a context of `context` tokens."""
    b = c.bytes_per_weight
    kv_layer = 2 * c.num_key_value_heads * c.head_dim * b
    gdn_w, att_w, mlp_w = gated_delta_net_matrix_params(c), attention_matrix_params(c), mlp_params(c)
    state = linear_state_bytes(c)
    pair = 4 * c.head_dim * c.num_attention_heads
    gdn_state_ops = 4 * c.linear_num_heads * c.linear_key_head_dim * c.linear_value_head_dim
    return {
        "Gated DeltaNet mixers": {
            "flops": c.linear_attention_layers * (2 * gdn_w + gdn_state_ops),
            "bytes": c.linear_attention_layers * (gdn_w * b + 2 * state),
            "weights": c.linear_attention_layers * gdn_w * b,
        },
        "Full-attention mixers": {
            "flops": c.full_attention_layers * (2 * att_w + pair * context),
            "bytes": c.full_attention_layers * (att_w * b + kv_layer * context),
            "weights": c.full_attention_layers * att_w * b,
        },
        "MLPs": {
            "flops": c.num_hidden_layers * 2 * mlp_w,
            "bytes": c.num_hidden_layers * mlp_w * b,
            "weights": c.num_hidden_layers * mlp_w * b,
        },
        "Norms": {
            "flops": (2 * c.num_hidden_layers + 1) * 4 * c.hidden_size,
            "bytes": (2 * c.num_hidden_layers + 1) * 3 * c.hidden_size * b,
            "weights": (2 * c.num_hidden_layers + 1) * c.hidden_size * b,
        },
        "Unembed": {
            "flops": 2 * table_params(c),
            "bytes": table_params(c) * b,
            "weights": table_params(c) * b,
        },
    }


def census_prefill(c: TextConfig, prompt: int) -> dict[str, dict[str, float]]:
    """The work (FLOP) and the bytes of each block in the prefill of `prompt` tokens, in steps of `STEP_TOKENS`.

    Each step reads the weights once, and the keys and the values of all earlier steps. The bytes leave out the
    activations. The Gated DeltaNet work is the recurrent count, a lower bound of the chunked kernel.
    """
    b = c.bytes_per_weight
    steps = math.ceil(prompt / STEP_TOKENS)
    kv_read = kv_bytes_per_token(c) * sum(min(i * STEP_TOKENS, prompt) for i in range(steps))
    gdn_w, att_w, mlp_w = gated_delta_net_matrix_params(c), attention_matrix_params(c), mlp_params(c)
    state = linear_state_bytes(c)
    gdn_state_ops = 4 * c.linear_num_heads * c.linear_key_head_dim * c.linear_value_head_dim
    norms = 2 * c.num_hidden_layers + 1
    return {
        "Gated DeltaNet mixers": {
            "flops": c.linear_attention_layers * (2 * gdn_w + gdn_state_ops) * prompt,
            "bytes": c.linear_attention_layers * (gdn_w * b + 2 * state) * steps,
        },
        "Full-attention mixers": {
            "flops": c.full_attention_layers * 2 * att_w * prompt + attention_score_flops(c, causal_pairs(prompt)),
            "bytes": c.full_attention_layers * att_w * b * steps + kv_read + kv_bytes_per_token(c) * prompt,
        },
        "MLPs": {
            "flops": c.num_hidden_layers * 2 * mlp_w * prompt,
            "bytes": c.num_hidden_layers * mlp_w * b * steps,
        },
        "Norms": {
            "flops": norms * 4 * c.hidden_size * prompt,
            "bytes": norms * 3 * c.hidden_size * b * prompt,
        },
        "Unembed": {
            "flops": 2 * table_params(c),
            "bytes": table_params(c) * b,
        },
    }


def times(phase: dict[str, float], c: TextConfig, unembed: bool = True) -> dict[str, float]:
    """The time of each block in one phase, in ms, from the kernel kinds of `kernel_split.py`.

    The unembed matrix of a decode step runs outside the CUDA graph, so it is a kind of its own. The other matrix
    kernels are one sum, divided between the layer blocks by their weight bytes (fitted).
    """
    weights = {name: v["weights"] for name, v in census(c, 0).items() if name in LAYER_BLOCKS}
    total_weights = sum(weights.values())
    share = {name: phase.get("matrix", 0.0) * w / total_weights for name, w in weights.items()}
    out = {
        "Gated DeltaNet mixers": share["Gated DeltaNet mixers"] + phase.get("gated_deltanet", 0.0),
        "Full-attention mixers": share["Full-attention mixers"] + phase.get("attention", 0.0),
        "MLPs": share["MLPs"],
        "Norms": phase.get("norm", 0.0),
        "Other kernels": phase.get("other", 0.0),
    }
    if unembed:
        out["Unembed"] = phase.get("unembed", 0.0)
    return out


def series(label: str, status: str, source: str, values: list[tuple[float, float]]) -> dict[str, Any]:
    """One line of a sweep chart."""
    return {"label": label, "status": status, "source": source, "values": [[x, round(y, 4)] for x, y in values]}


def sweep(results: dict[str, Any]) -> dict[str, Any]:
    """The measured trend over the prompt length: TTFT, TPOT, and the kernel time of each phase by kind."""
    pts, kp = results["points"], results["kernels"]["points"]
    lengths = sorted(int(k) for k in kp)
    bench = "vllm bench serve, median of 20 requests (results.json)"
    split = "kernel_split.py of one profiled request per length"
    predict = "predict.py: the 1K value plus the extra work or bytes at the roofs"

    def kind(phase: str, names: tuple[str, ...], scale: float) -> list[tuple[float, float]]:
        return [(n, sum(kp[str(n)][phase].get(k, 0.0) for k in names) * scale) for n in lengths]

    def step(n: int, names: tuple[str, ...]) -> float:
        return sum(kp[str(n)]["decode_step"].get(k, 0.0) for k in names)

    return {
        "title": "Sweep over the prompt length",
        "variable": "Prompt length",
        "unit": "tokens",
        "scale": "log",
        "note": "Prefill: the attention time passes the matrix time between 32K and 128K, and the binding term changes from the weights to the attention. Decode: only the attention read grows.",
        "charts": [
            {"title": "TTFT", "unit": "ms", "scale": "log", "series": [
                series("measured", "measured", bench, [(p["length"], p["ttft_ms"]["median"]) for p in pts]),
                series("predicted", "predicted", predict, [(p["length"], p["predicted"]["ttft_ms"]) for p in pts]),
            ]},
            {"title": "TPOT", "unit": "ms", "scale": "linear", "series": [
                series("measured", "measured", bench, [(p["length"], p["tpot_ms"]["median"]) for p in pts]),
                series("predicted", "predicted", predict, [(p["length"], p["predicted"]["tpot_ms"]) for p in pts]),
            ]},
            {"title": "Prefill kernel time by kind", "unit": "s", "scale": "log", "series": [
                series("attention", "measured", split, kind("prefill", ("attention",), 1e-3)),
                series("matrices", "measured", split, kind("prefill", ("matrix",), 1e-3)),
                series("Gated DeltaNet", "measured", split, kind("prefill", ("gated_deltanet",), 1e-3)),
            ]},
            {"title": "Decode step kernel time by kind", "unit": "ms", "scale": "linear", "series": [
                series("attention", "measured", split, [(n, step(n, ("attention",))) for n in lengths]),
                series("layer matrices", "measured", split, [(n, step(n, ("matrix",))) for n in lengths]),
                series("unembed", "measured", split, [(n, step(n, ("unembed",))) for n in lengths]),
                series("Gated DeltaNet, norms, other", "measured", split, [(n, step(n, ("gated_deltanet", "norm", "other"))) for n in lengths]),
            ]},
        ],
    }  # fmt: skip


def accuracy(point: dict[str, Any]) -> dict[str, str]:
    """The retrieval result of one prompt length, as the accuracy gate of a contract."""
    r = point["retrieval"]
    found = round(r["found"] * r["trials"])
    return {
        "label": f"hidden code returned at {point['length']:,} tokens",
        "value": f"{found} of {r['trials']}",
        "note": "topics/context_length/doc/records/profiles/20261218_vllm_context_sweep/results.json",
    }


def build(results: dict[str, Any], text: dict[str, Any]) -> dict[str, Any]:
    """The whole analysis file. `text` holds the words: the points with their verdicts, gaps, levers, open points, sources."""
    c = TextConfig()
    kp = results["kernels"]["points"]
    points = {str(p["length"]): p for p in results["points"]}
    short, long = points[SHORT], points[LONG]
    # (id, census, times, measured total in ms, its spread, its source)
    phases = {
        "decode_1k": (
            census(c, int(SHORT) + REPLY_MIDDLE),
            times(kp[SHORT]["decode_step"], c),
            short["tpot_ms"],
            "TPOT",
        ),
        "decode_254k": (
            census(c, int(LONG) + REPLY_MIDDLE),
            times(kp[LONG]["decode_step"], c),
            long["tpot_ms"],
            "TPOT",
        ),
        "prefill_254k": (
            census_prefill(c, int(LONG)),
            times(kp[LONG]["prefill"], c, unembed=False),
            long["ttft_ms"],
            "TTFT",
        ),
    }
    help_of = {
        "decode_1k": "one decode step at a context of 1,152 tokens",
        "decode_254k": "one decode step at a context of 260,224 tokens",
        "prefill_254k": "the prefill of 260,096 tokens, in 151 steps of 1,728 tokens",
    }
    quantities: list[dict[str, Any]] = []
    for group, metric, label, unit, status, source in (
        ("Time", "time", "Time", "ms", "fitted", "kernel_split.py: measured per kernel kind. The time of the layer matrices is divided between the blocks by weight bytes (fitted)."),
        ("Compute", "flops", "FLOP", "", "predicted", "2 per weight and token, 8,192 per (query, key) pair in each attention layer, 4 per state number"),
        ("Memory", "bytes", "Bytes", "B", "predicted", "weights once per step, keys and values, the read and write of each state; activations left out"),
    ):  # fmt: skip
        for pid in phases:
            quantities.append({"id": f"{metric}_{pid}", "metric": metric, "point": pid, "label": label, "group": group,
                               "unit": unit, "status": status, "source": source, "help": f"{label} of {help_of[pid]}.",
                               **({"decimals": 3, "default": True} if metric == "time" else {})})  # fmt: skip
    quantities.append({"id": "weights", "label": "Weights", "group": "Memory", "unit": "B", "status": "plan",
                       "source": "config.json of the model", "help": "The weight bytes of the block."})  # fmt: skip
    groups = {"Gated DeltaNet mixers": ("mixer", 18), "Full-attention mixers": ("mixer", 6), "MLPs": ("mlp", 24),
              "Norms": ("other", 49), "Unembed": ("head", 1), "Other kernels": ("other", 1)}  # fmt: skip
    weights = census(c, 0)
    nodes = []
    for name, (group, repeat) in groups.items():
        values: dict[str, float] = {}
        for pid, (cen, t, _, _) in phases.items():
            if name in t:
                values[f"time_{pid}"] = round(t[name], 4)
            if name in cen:
                values[f"flops_{pid}"], values[f"bytes_{pid}"] = cen[name]["flops"], cen[name]["bytes"]
        if name in weights:
            values["weights"] = weights[name]["weights"]
        node: dict[str, Any] = {"name": name, "group": group, "processor": "gpu", "repeat": repeat,
                                "shape_out": "(1, 2048) bfloat16" if name != "Unembed" else "(1, 248320) float32",
                                "values": values, "hw": {"gpu": "time", "vram": "bytes"}}  # fmt: skip
        if name in text.get("block_notes", {}):
            node["note"] = text["block_notes"][name]
        nodes.append(node)
    budget = round(2 * short["tpot_ms"]["median"], 2)
    contracts = {
        "decode_1k": {"metric": f"TPOT at {int(SHORT):,} prompt tokens", "unit": "ms", "value": round(short["tpot_ms"]["median"], 3),
                      "budget": budget, "budget_label": "2 x the TPOT at 1,024 tokens", "accuracy": accuracy(short),
                      "derived": [{"label": "tokens per second", "value": f"{1e3 / short['tpot_ms']['median']:.0f}"}]},
        "decode_254k": {"metric": f"TPOT at {int(LONG):,} prompt tokens", "unit": "ms", "value": round(long["tpot_ms"]["median"], 3),
                        "budget": budget, "budget_label": "2 x the TPOT at 1,024 tokens", "accuracy": accuracy(long),
                        "derived": [{"label": "tokens per second", "value": f"{1e3 / long['tpot_ms']['median']:.0f}"},
                                    {"label": "x the 1K TPOT", "value": f"{long['ratio_to_base']['tpot']:.2f}"}]},
        "prefill_254k": {"metric": f"TTFT at {int(LONG):,} prompt tokens", "unit": "s", "value": round(long["ttft_ms"]["median"] / 1e3, 2),
                         "accuracy": accuracy(long),
                         "derived": [{"label": "prompt tokens per second", "value": f"{int(LONG) / long['ttft_ms']['median'] * 1e3:,.0f}"},
                                     {"label": "x the 1K TTFT", "value": f"{long['ratio_to_base']['ttft']:,.0f}"}]},
    }  # fmt: skip
    point_list = [{**pt, "contract": contracts[pt["id"]]} for pt in text["points"]]
    kv_bytes = kv_bytes_per_token(c) * (int(LONG) + REPLY_MIDDLE)
    return {
        "schema": "ai_report/1",
        "kind": "system",
        "title": text["title"],
        "subtitle": text["subtitle"],
        "specs": text["specs"],
        "summary": {
            "title": "Measured at each end of the sweep (median of 20 requests)",
            "rows": [
                [
                    f"TTFT at {int(SHORT):,} / {int(LONG):,} tokens",
                    f"{short['ttft_ms']['median']:.1f} ms / {long['ttft_ms']['median'] / 1e3:.2f} s",
                ],
                [
                    f"TPOT at {int(SHORT):,} / {int(LONG):,} tokens",
                    f"{short['tpot_ms']['median']:.2f} / {long['tpot_ms']['median']:.2f} ms",
                ],
                [
                    "GPU kernel time of one decode step, 1K / 254K",
                    f"{sum(kp[SHORT]['decode_step'].values()):.2f} / {sum(kp[LONG]['decode_step'].values()):.2f} ms",
                ],
                [
                    "KV pool held by one request, 1K / 254K",
                    f"{100 * short['state']['kv_use_max']:.1f} % / {100 * long['state']['kv_use_max']:.1f} %",
                ],
            ],
        },
        "profile": text["profile"],
        "hardware": text["hardware"],
        "points": point_list,
        "contract": {"status": "measured"},
        "processors": [
            {
                "id": "gpu",
                "name": "RTX 4090",
                "peak": RTX_4090_MEASURED.flops_per_second,
                "peak_unit": "FLOP/s",
                "note": "bfloat16 product rate, measured in the GEMM note",
            },
        ],
        "memory": [
            {
                "name": "GDDR6X of the GPU",
                "size": 24564 * 2**20,
                "bandwidth": RTX_4090_MEASURED.bytes_per_second,
                "bandwidth_status": "measured",
                "demand": [
                    {"name": "weights", "bytes": 4.18 * 2**30, "status": "measured"},
                    {"name": "KV pool (2,300 blocks)", "bytes": 15.16 * 2**30, "status": "measured"},
                    {"name": "KV of one request at 260,224 tokens", "bytes": kv_bytes, "status": "predicted"},
                ],
            },
        ],
        "crossings": [],
        "quantities": quantities,
        "nodes": nodes,
        "edges_note": text["edges_note"],
        "footprint": [
            {
                "name": "Weights",
                "bytes": 4.18 * 2**30,
                "status": "measured",
                "note": "the startup log, with the vision encoder",
            },
            {
                "name": "KV pool",
                "bytes": 15.16 * 2**30,
                "status": "measured",
                "note": "2,300 blocks, reserved at startup",
            },
            {
                "name": "Keys and values of one request near the maximum",
                "bytes": kv_bytes,
                "status": "predicted",
                "note": "12,288 bytes per token",
            },
            {
                "name": "Gated DeltaNet state of one request",
                "bytes": 18 * linear_state_bytes(c),
                "status": "predicted",
                "note": "the same for any context",
            },
        ],
        "measured": {
            f"time_{pid}": {
                "value": round(m["median"], 3),
                "spread": f"P10 {m['p10']:.2f}, P90 {m['p90']:.2f} ms, 20 requests",
                "source": f"{metric} of results.json, with the profiler off",
            }
            for pid, (_, _, m, metric) in phases.items()
        },
        "roofline": [
            {
                "processor": "gpu",
                "point": pid,
                "peak": RTX_4090_MEASURED.flops_per_second,
                "bandwidth": RTX_4090_MEASURED.bytes_per_second,
                "ops_unit": "FLOP",
                "ops": f"flops_{pid}",
                "bytes": f"bytes_{pid}",
                "time": f"time_{pid}",
                "time_scale": 1e-3,
                "weight": f"time_{pid}",
                "peak_source": "GEMM note, bfloat16 products",
                "bandwidth_source": "GEMM note, a large sum",
                "note": help_of[pid][0].upper() + help_of[pid][1:] + ".",
            }
            for pid in phases
        ],
        "sweep": sweep(results),
        "gaps": text["gaps"],
        "levers": text["levers"],
        "open": text["open"],
        "sources": text["sources"],
    }


def main() -> None:
    """Read the results and the words, and write the analysis file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True, help="results.json with the kernel split")
    parser.add_argument("--text", type=Path, required=True, help="JSON file with the words of the analysis")
    parser.add_argument("--out", type=Path, required=True, help="the analysis file to write")
    args = parser.parse_args()
    analysis = build(json.loads(args.results.read_text()), json.loads(args.text.read_text()))
    args.out.write_text(json.dumps(analysis, indent=2) + "\n")
    print(args.out)


if __name__ == "__main__":
    main()
