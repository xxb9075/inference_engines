"""Count the KV cache blocks that one request holds in each KV cache group, for a list of context lengths.

The model has layers with sliding window attention and layers with full attention (e.g. gpt-oss-20b). The script
starts the engine in this process and sends one request per context length. It wraps `Scheduler.schedule` from
outside and reads the block list of the request after each call. It changes no vLLM code. Run from the repository
root:

    HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=1 VLLM_ENABLE_V1_MULTIPROCESSING=0 engines/vllm/env/.venv/bin/python \
        engines/vllm/src/probe_swa_blocks.py --out swa_blocks.json 2>&1 | grep PROBE

Add `--no-hybrid` to start the engine with `disable_hybrid_kv_cache_manager`, so that each layer keeps all tokens.
"""

import argparse
import functools
import json
from pathlib import Path
from typing import Any

from catalog import model_ref
from vllm import LLM, SamplingParams
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine.core_client import InprocClient

NEW_TOKENS = 8
FILLER = "The quick brown fox jumps over the lazy dog. "


def parse_args() -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description="Count the KV cache blocks of one request in each group.")
    parser.add_argument("--model", default="gpt_oss_20b", help="the name of the model in models/catalog.toml")
    parser.add_argument("--contexts", type=int, nargs="+", default=[256, 1024, 4096, 16384, 65536])
    parser.add_argument("--no-hybrid", action="store_true", help="disable the hybrid KV cache manager")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.92)
    parser.add_argument("--out", type=Path, help="write the rows as JSON to this file")
    return parser.parse_args()


def describe_groups(scheduler: Scheduler) -> list[dict[str, Any]]:
    """Return the facts of each KV cache group that the block count needs."""
    groups = []
    for group_id, group in enumerate(scheduler.kv_cache_config.kv_cache_groups):
        params = group.manager_config.params
        groups.append(
            {
                "group": group_id,
                "manager": group.manager_cls.__name__,
                "sliding_window": getattr(params, "sliding_window", None),
                "layers": len(group.kv_cache_specs),
                "block_size": group.block_size,
                "page_size_bytes": group.page_size_bytes,
                "specs": sorted({type(spec).__name__ for spec in group.kv_cache_specs.values()}),
            }
        )
    return groups


def held_blocks(scheduler: Scheduler) -> list[int] | None:
    """Return the count of real blocks of the one running request in each group, or None when no request runs."""
    managers = scheduler.kv_cache_manager.coordinator.single_type_managers
    counts = []
    for manager in managers:
        if len(manager.req_to_blocks) != 1:
            return None
        (blocks,) = manager.req_to_blocks.values()
        counts.append(sum(1 for block in blocks if not block.is_null))
    return counts


def main() -> None:
    """Start the engine, send one request per context length, and print the blocks that it holds in each group."""
    args = parse_args()
    repo, revision = model_ref(args.model)
    llm = LLM(
        model=repo,
        revision=revision,
        max_model_len=max(args.contexts),
        gpu_memory_utilization=args.gpu_memory_utilization,
        enable_prefix_caching=False,
        disable_hybrid_kv_cache_manager=args.no_hybrid,
    )
    client = llm.llm_engine.engine_core
    assert isinstance(client, InprocClient), "set VLLM_ENABLE_V1_MULTIPROCESSING=0"
    scheduler = client.engine_core.scheduler
    assert isinstance(scheduler, Scheduler)

    groups = describe_groups(scheduler)
    num_blocks = scheduler.kv_cache_config.num_blocks
    print(f"PROBE hybrid manager: {not args.no_hybrid}, num_blocks: {num_blocks}")
    for group in groups:
        print("PROBE group:", json.dumps(group))

    samples: list[list[int]] = []
    original = scheduler.schedule

    @functools.wraps(original)
    def schedule(*a: Any, **kw: Any) -> Any:
        output = original(*a, **kw)
        counts = held_blocks(scheduler)
        if counts is not None:
            samples.append(counts)
        return output

    scheduler.schedule = schedule  # type: ignore[method-assign]

    tokenizer = llm.get_tokenizer()
    filler_ids = tokenizer.encode(FILLER, add_special_tokens=False)
    rows = []
    for context in args.contexts:
        prompt_len = context - NEW_TOKENS
        ids = (filler_ids * (prompt_len // len(filler_ids) + 1))[:prompt_len]
        samples.clear()
        outputs = llm.generate(
            [{"prompt_token_ids": ids}], SamplingParams(max_tokens=NEW_TOKENS, min_tokens=NEW_TOKENS, temperature=0.0)
        )
        generated = len(outputs[0].outputs[0].token_ids)
        last, peak = samples[-1], [max(column) for column in zip(*samples, strict=True)]
        row = {
            "context": prompt_len + generated,
            "prompt": prompt_len,
            "generated": generated,
            "steps": len(samples),
            "blocks_last": last,
            "blocks_peak": peak,
            "bytes_last": [count * group["page_size_bytes"] for count, group in zip(last, groups, strict=True)],
        }
        rows.append(row)
        print("PROBE row:", json.dumps(row))

    if args.out:
        result = {"hybrid": not args.no_hybrid, "num_blocks": num_blocks, "groups": groups, "rows": rows}
        args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
