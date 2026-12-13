"""Print where vLLM holds the KV cache of one request: the allocation, the layer views, and the rows that it wrote.

The script starts the in-process engine with the default settings and reads the KV cache of the model
runner. It then sends one chat request and counts the token rows that the request wrote into its
block. It wraps `Scheduler.schedule` from outside to read the block ids, and it changes no vLLM code.
It also wraps the two cache calls of the FlashAttention backend and prints their shapes for the first
full-attention layer. With `--enforce-eager` the engine runs without CUDA graphs, so each call of a step
is a Python call. Run from the repository root:

    CUDA_VISIBLE_DEVICES=1 VLLM_ENABLE_V1_MULTIPROCESSING=0 engines/vllm/env/.venv/bin/python \
        engines/vllm/src/probe_kv_cache.py 2>&1 | grep PROBE
    CUDA_VISIBLE_DEVICES=1 VLLM_ENABLE_V1_MULTIPROCESSING=0 engines/vllm/env/.venv/bin/python \
        engines/vllm/src/probe_kv_cache.py --enforce-eager 2>&1 | grep PROBE
"""

import argparse
import traceback
from collections import defaultdict
from typing import Any

import torch
from catalog import model_ref
from vllm import LLM, SamplingParams
from vllm.v1.attention.backends.flash_attn import FlashAttentionImpl
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine.core_client import InprocClient

QUESTION = "In one sentence, what is a KV cache in LLM inference?"


def record_schedule(steps: list[dict[str, Any]]) -> None:
    """Wrap `Scheduler.schedule` so that each call adds its token counts and its new block ids to `steps`."""
    original = Scheduler.schedule

    def schedule(self: Scheduler, *args: Any, **kwargs: Any) -> Any:
        output = original(self, *args, **kwargs)
        steps.append(
            {
                "tokens": dict(output.num_scheduled_tokens),
                "block_ids": [list(map(list, new.block_ids)) for new in output.scheduled_new_reqs],
            }
        )
        return output

    Scheduler.schedule = schedule  # type: ignore[method-assign]


def call_site() -> str:
    """Name the code that made the current cache call: a graph branch of the model runner, or a line of `Attention.forward`."""
    for frame in reversed(traceback.extract_stack()):
        if frame.name in ("run_pw_graph", "run_fullgraph"):
            return frame.name
        if frame.name == "forward" and frame.filename.endswith("layers/attention/attention.py"):
            return f"attention.py:{frame.lineno}"
    return "unknown"


def record_cache_calls(calls: list[str], layer_suffix: str) -> None:
    """Wrap the cache write and the attention call of `FlashAttentionImpl` for the layers that match."""
    original_update = FlashAttentionImpl.do_kv_cache_update
    original_forward = FlashAttentionImpl.forward

    def do_kv_cache_update(self: Any, layer: Any, key: Any, value: Any, kv_cache: Any, slot_mapping: Any) -> None:
        if layer.layer_name.endswith(layer_suffix):
            slots = slot_mapping.tolist()
            calls.append(
                f"write key {list(key.shape)} value {list(value.shape)} into kv_cache {list(kv_cache.shape)}, "
                f"slots {slots[0]} to {slots[-1]} ({len(slots)}), from {call_site()}"
            )
        original_update(self, layer, key, value, kv_cache, slot_mapping)

    def forward(
        self: Any, layer: Any, query: Any, key: Any, value: Any, kv_cache: Any, attn_metadata: Any, *a: Any, **k: Any
    ) -> Any:
        if layer.layer_name.endswith(layer_suffix):
            table = attn_metadata.block_table
            calls.append(
                f"read  query {list(query.shape)}, seq_lens {attn_metadata.seq_lens.tolist()}, "
                f"block_table {list(table.shape)} with first entries {table[0, :2].tolist()}, from {call_site()}"
            )
        return original_forward(self, layer, query, key, value, kv_cache, attn_metadata, *a, **k)

    FlashAttentionImpl.do_kv_cache_update = do_kv_cache_update  # type: ignore[method-assign]
    FlashAttentionImpl.forward = forward  # type: ignore[method-assign]


def written_rows(page: torch.Tensor) -> list[int]:
    """Return the token rows of one page `[H_kv, N, C]` that hold a number other than zero."""
    return torch.nonzero(page.float().abs().sum(dim=(0, 2))).flatten().tolist()


def main() -> None:
    """Start the engine, print the layout of its KV cache, run one request, and read its block."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-tokens", type=int, default=8)
    parser.add_argument("--enforce-eager", action="store_true", help="run without CUDA graphs")
    args = parser.parse_args()

    steps: list[dict[str, Any]] = []
    calls: list[str] = []
    record_schedule(steps)
    repo, revision = model_ref()
    llm = LLM(model=repo, revision=revision, enforce_eager=args.enforce_eager)
    client = llm.llm_engine.engine_core
    assert isinstance(client, InprocClient), "set VLLM_ENABLE_V1_MULTIPROCESSING=0"
    core = client.engine_core
    scheduler = core.scheduler
    assert isinstance(scheduler, Scheduler)
    config = scheduler.kv_cache_config
    runner: Any = core.model_executor.driver_worker.worker.model_runner  # type: ignore[attr-defined]

    print("PROBE num_blocks:", config.num_blocks)
    for tensor in config.kv_cache_tensors:
        print(
            f"PROBE KVCacheTensor: size {tensor.size} bytes, {len(tensor.layers)} layers, "
            f"layer_stride {tensor.layer_stride}, block_stride {tensor.block_stride}, offset {tensor.offset}"
        )

    views: dict[str, torch.Tensor] = runner.kv_caches_by_layer
    storages = {view.untyped_storage().data_ptr() for view in views.values()}
    any_view = next(iter(views.values()))
    print(f"PROBE backing allocations: {len(storages)}, bytes {any_view.untyped_storage().nbytes()}")
    by_shape: dict[tuple[Any, ...], list[str]] = defaultdict(list)
    for name, view in views.items():
        by_shape[(tuple(view.shape), str(view.dtype), view.stride(0))].append(name)
    for (shape, dtype, stride), names in by_shape.items():
        print(f"PROBE view {list(shape)} {dtype}, stride of the block axis {stride}: {len(names)} layers")
        print(f"PROBE   first {names[0]}, last {names[-1]}")

    record_cache_calls(calls, layer_suffix="layers.3.self_attn.attn")
    outputs = llm.chat(
        [{"role": "user", "content": QUESTION}], SamplingParams(temperature=0.0, max_tokens=args.max_tokens)
    )
    output = outputs[0]
    for line in calls[:6]:
        print("PROBE layers.3", line)
    writes = sum(line.startswith("write") for line in calls)
    print(f"PROBE cache calls of layers.3 in Python: {writes} writes, {len(calls) - writes} reads")
    prompt_len = len(output.prompt_token_ids or [])
    new_len = len(output.outputs[0].token_ids)
    print(f"PROBE prompt tokens {prompt_len}, new tokens {new_len}, finish reason {output.outputs[0].finish_reason}")
    print("PROBE scheduled tokens per step:", [sum(step["tokens"].values()) for step in steps if step["tokens"]])
    block_ids = next(step["block_ids"][0] for step in steps if step["block_ids"])
    print("PROBE block ids of the request, one list per KV cache group:", block_ids)

    for group_id, group in enumerate(config.kv_cache_groups):
        kind = type(next(iter(group.kv_cache_specs.values()))).__name__
        block = block_ids[group_id][0]
        for name in group.layer_names:
            view = views[name]
            page = view[block]
            if kind == "AttentionSpec":
                rows = written_rows(page)
                half = page.shape[-1] // 2
                key_rows = written_rows(page[..., :half])
                value_rows = written_rows(page[..., half:])
                span = f"{rows[0]} to {rows[-1]}" if rows else "none"
                print(
                    f"PROBE group {group_id} {kind} {name}: block {block}, page {list(page.shape)}, "
                    f"rows with data {len(rows)} ({span}), key rows {len(key_rows)}, value rows {len(value_rows)}"
                )
            else:
                nonzero = int(torch.count_nonzero(page))
                print(
                    f"PROBE group {group_id} {kind} {name}: block {block}, page {list(page.shape)}, "
                    f"numbers other than zero {nonzero} of {page.numel()}"
                )


if __name__ == "__main__":
    main()
