"""Summarise a trace of probe_trace.py: the time line of the marked request, its steps, and the functions that ran.

The script reads one or more trace files and prints one Markdown section per file. It needs the files
``<trace>.files.api`` and ``<trace>.files.core`` next to each trace. Standard library only. Run from the
repository root after the server of ``probe_trace.py`` stopped:

    python3 engines/vllm/src/trace_summary.py <dir>/trace.jsonl > <dir>/trace_summary.md
"""

import argparse
import collections
import itertools
import json
import statistics
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[1] / "vllm") + "/"
MARK = "probe-trace"
FAMILIES = {
    "attention": [
        "vllm/v1/attention/",
        "vllm/model_executor/layers/attention/",
        "vllm/model_executor/layers/mamba/",
        "vllm/third_party/flash_linear_attention/",
        "vllm/vllm_flash_attn/",
        "vllm/v1/worker/gpu/attn_utils.py",
    ],
    "KV cache": [
        "vllm/v1/core/kv_cache",
        "vllm/v1/core/block_pool.py",
        "vllm/v1/core/single_type_kv_cache_manager.py",
        "vllm/v1/kv_cache_interface.py",
        "vllm/v1/worker/gpu/block_table.py",
        "vllm/v1/worker/extensible_kv_cache.py",
    ],
    "scheduling": ["vllm/v1/core/sched/"],
    "quantization": ["vllm/model_executor/layers/quantization/", "vllm/model_executor/kernels/linear/"],
    "speculative decoding": ["vllm/v1/worker/gpu/spec_decode/", "vllm/v1/spec_decode/"],
    "compilation": ["vllm/compilation/", "vllm/v1/worker/gpu/cudagraph_utils.py"],
    "parallelism": [
        "vllm/distributed/",
        "vllm/v1/executor/multiproc_executor.py",
        "vllm/v1/worker/gpu/dp_utils.py",
        "vllm/v1/worker/gpu/pp_utils.py",
    ],
    "MoE": ["vllm/model_executor/layers/fused_moe/", "vllm/v1/worker/gpu/eplb_utils.py"],
}


def med(xs: list[float]) -> str:
    """Median, minimum, and maximum of a list, in ms."""
    return f"median {statistics.median(xs):.3f}, min {min(xs):.3f}, max {max(xs):.3f} (n={len(xs)})" if xs else "none"


def functions(trace: Path, tag: str) -> set[tuple[str, str]]:
    """The functions of vLLM that started while the marked request was alive, as (file, qualname)."""
    rows = json.loads(Path(f"{trace}.files.{tag}").read_text())
    print(
        f"- `{tag}` process: {len(rows)} functions started. {sum(f.startswith(ROOT) for f, _ in rows)} are in the vLLM package."
    )
    return {(f[len(ROOT) :], q) for f, q in rows if f.startswith(ROOT)}


def run(trace: Path) -> None:
    """Print the summary of one trace file."""
    name = trace.stem.removeprefix("trace_")
    rows = [json.loads(line) for line in trace.read_text().splitlines()]
    t0 = next(r["t"] for r in rows if r["ev"] == "client.send" and r.get("tag") == MARK)
    rows = [r for r in rows if r["t"] >= t0]

    def ms(t: int) -> float:
        """Time in ms after the client sent the marked request."""
        return (t - t0) / 1e6

    by = collections.defaultdict(list)
    for r in rows:
        by[r["ev"]].append(r)
    print(f"\n## Run `{name}`\n")
    print("### Time line of the marked request (ms after the client sends)\n")
    print("| ms | Process, thread | Event | Duration ms | Detail |\n|---|---|---|---|---|")
    first = [
        "OpenAIServingChat.create_chat_completion.enter",
        "OpenAIServingChat.render_chat_request",
        "InputProcessor.process_inputs",
        "AsyncLLM.add_request",
        "AsyncMPClient.add_request_async",
        "EngineCore.preprocess_add_request",
        "EngineCore.add_request",
        "Scheduler.schedule",
        "GPUModelRunner.execute_model",
        "GPUModelRunner.sample_tokens",
        "Scheduler.update_from_output",
        "AsyncMPClient.get_output_async",
        "OutputProcessor.process_outputs",
        "RequestOutputCollector.put",
        "client.headers",
    ]
    lines = []
    for ev in first:
        r = by[ev][0]
        start = r.get("t0", r["t"])
        if ev == "AsyncMPClient.get_output_async":
            start = r["t"]
        detail = {
            k: v
            for k, v in r.items()
            if k
            in (
                "prompt_tokens",
                "request_id",
                "returns",
                "num_scheduled_tokens",
                "hidden_states",
                "num_tokens_after_padding",
                "sampled_token_ids",
                "text",
                "status",
                "max_tokens",
                "cls",
            )
        }
        if ev == "Scheduler.schedule":
            detail["blocks_per_group"] = r["new_reqs"][0]["blocks_per_group"]
        dur = f"{(r['t'] - r['t0']) / 1e6:.3f}" if "t0" in r and ev != "AsyncMPClient.get_output_async" else ""
        lines.append(
            (ms(start), f"| {ms(start):.3f} | {r['proc']}, {r['thread']} | `{ev}` | {dur} | `{json.dumps(detail)}` |")
        )
    for r in by["client.chunk"][:2]:
        lines.append((ms(r["t"]), f"| {ms(r['t']):.3f} | client | chunk {r['i']} | | delta `{r['delta']!r}` |"))
    for _, line in sorted(lines):
        print(line)

    chunks = by["client.chunk"]
    text = [c for c in chunks if c["delta"]]
    print("\n### Tokens and chunks\n")
    sched = by["Scheduler.schedule"]
    upd = by["Scheduler.update_from_output"]
    print(
        f"- `schedule` calls: {len(sched)}. Scheduled tokens per call: {[s['total'] for s in sched[:3]]} … {[s['total'] for s in sched[-2:]]}."
    )
    print(
        f"- `update_from_output` calls: {len(upd)}. Sampled tokens: {sum(len(x) for u in upd for x in u['sampled_token_ids'])}. Tokens sent to the frontend: {sum(len(o[1]) for u in upd for o in u['outputs'])}."
    )
    print(
        f"- Last three `update_from_output`: {[(u['sampled_token_ids'], [(o[1], o[2]) for o in u['outputs']]) for u in upd[-3:]]}"
    )
    print(
        f"- Chunks at the client: {len(chunks)}. With text: {len(text)}. First chunk delta {chunks[0]['delta']!r}. Finish chunk: {[c['i'] for c in chunks if c['finish']]}. Usage chunk: {[c['usage'] for c in chunks if c['usage']]}."
    )
    ttft = ms(text[0]["t"])
    last = ms(text[-1]["t"])
    print(
        f"- First text chunk at {ttft:.3f} ms. Last text chunk at {last:.3f} ms. Mean gap of the text chunks: {(last - ttft) / (len(text) - 1):.3f} ms. Stream ends at {ms(by['client.done'][0]['t']):.3f} ms."
    )
    order = [
        (r["ev"].split(".")[-1], r.get("num_scheduled_tokens") or r.get("sampled_token_ids"))
        for r in rows
        if r["ev"] in ("Scheduler.schedule", "Scheduler.update_from_output")
    ][:6]
    print(f"- Order of the first scheduler calls: {order}")
    steps = by["EngineCore.step"] + by["EngineCore.step_with_batch_queue"]
    if steps:
        print(
            f"- Step function: {collections.Counter(r['ev'] for r in steps)}, scheduler `{steps[0]['scheduler']}`, executor `{steps[0]['executor']}`, batch queue size {steps[0]['batch_queue_size']}."
        )

    print("\n### One decode step (ms)\n")
    dec = [s for s in sched if s["total"] == 1]
    print(f"- `schedule`: {med([(s['t'] - s['t0']) / 1e6 for s in dec])}")
    ex = [r for r in by["GPUModelRunner.execute_model"] if r.get("num_tokens") == 1]
    print(f"- `execute_model` call (returns before the GPU ends): {med([(r['t'] - r['t0']) / 1e6 for r in ex])}")
    print(f"- `sample_tokens` call: {med([(r['t'] - r['t0']) / 1e6 for r in by['GPUModelRunner.sample_tokens'][1:]])}")
    print(f"- `update_from_output`: {med([(u['t'] - u['t0']) / 1e6 for u in upd[1:-2]])}")
    print(
        f"- gap between two `schedule` calls: {med([(b['t0'] - a['t0']) / 1e6 for a, b in itertools.pairwise(dec[1:])])}"
    )
    pre = by["GPUModelRunner.execute_model"][0]
    print(
        f"- prefill: `execute_model` call {(pre['t'] - pre['t0']) / 1e6:.3f} ms, hidden states {pre['hidden_states']}, {pre['num_tokens']} tokens padded to {pre['num_tokens_after_padding']}."
    )
    puts = [r["t"] for r in by["RequestOutputCollector.put"]]
    sent = [u["t"] for u in upd for o in u["outputs"]]
    hop = [(b - a) / 1e6 for a, b in zip(sent, puts, strict=True)] if len(sent) == len(puts) else []
    print(
        f"- from the end of `update_from_output` (EngineCore) to `RequestOutputCollector.put` (API server): {med(hop)}"
    )
    out_proc = [(r["t"] - r["t0"]) / 1e6 for r in by["OutputProcessor.process_outputs"] if r["num"]]
    print(f"- `OutputProcessor.process_outputs`: {med(out_proc)}")

    print("\n### Functions that started while the marked request was alive\n")
    api = functions(trace, "api")
    core = functions(trace, "core")
    for tag, fs in (("api", api), ("core", core)):
        files = sorted({f for f, _ in fs})
        dirs = collections.Counter(
            "/".join(f.split("/")[:3])
            if f.split("/")[1] in ("v1", "model_executor", "entrypoints")
            else "/".join(f.split("/")[:2])
            for f, _ in fs
        )
        print(f"- `{tag}`: {len(fs)} vLLM functions in {len(files)} files. By directory: {dict(dirs.most_common(8))}")
    print("\n| Topic family | Functions (EngineCore process) | Files |\n|---|---|---|")
    for fam, prefixes in FAMILIES.items():
        hit = sorted((f, q) for f, q in core if any(f.startswith(p) for p in prefixes))
        print(f"| {fam} | {len(hit)} | {', '.join(sorted({f.split('/')[-1] for f, _ in hit})) or 'none'} |")
    model = sorted(
        (f, q)
        for f, q in core
        if f.startswith(("vllm/model_executor/models/", "vllm/models/", "vllm/model_executor/layers/"))
    )
    print(f"\nModel and layer functions in the EngineCore process ({len(model)}):\n")
    for f, q in model:
        print(f"- `{f}`: `{q}`")


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Summarise the traces of probe_trace.py.")
    parser.add_argument("traces", nargs="+", type=Path, help="trace files of probe_trace.py (trace.jsonl)")
    args = parser.parse_args()
    print(
        "# Summary of the traces\n\nMade by `trace_summary.py` from the trace files. Times are wall-clock times of `time.time_ns()` on one machine."
    )
    for trace in args.traces:
        run(trace)


if __name__ == "__main__":
    main()
