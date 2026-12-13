"""Print the KV cache groups of the in-process engine and the tokens of the prompt of the trace.

The script reads the KV cache config of the scheduler after the start of the engine, with the default
settings. It changes no vLLM code. Run from the repository root:

    CUDA_VISIBLE_DEVICES=1 VLLM_ENABLE_V1_MULTIPROCESSING=0 engines/vllm/env/.venv/bin/python \
        engines/vllm/src/probe_kv_groups.py 2>&1 | grep PROBE
"""

from collections.abc import Mapping
from typing import Any

from catalog import model_ref
from vllm import LLM
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine.core_client import InprocClient

QUESTION = "In one sentence, what is a KV cache in LLM inference?"


def main() -> None:
    """Start the engine in this process, then print its KV cache groups and the prompt tokens."""
    repo, revision = model_ref()
    llm = LLM(model=repo, revision=revision)
    client = llm.llm_engine.engine_core
    assert isinstance(client, InprocClient), "set VLLM_ENABLE_V1_MULTIPROCESSING=0"
    core = client.engine_core
    scheduler = core.scheduler
    assert isinstance(scheduler, Scheduler)
    config = scheduler.kv_cache_config
    print("PROBE num_blocks:", config.num_blocks)
    for group_id, group in enumerate(config.kv_cache_groups):
        specs = group.kv_cache_specs
        kinds = sorted({type(spec).__name__ for spec in specs.values()})
        print(f"PROBE group {group_id}: {kinds}, block_size {group.block_size}, {len(specs)} layers: {sorted(specs)}")

    tokenizer = llm.get_tokenizer()
    encoded: Any = tokenizer.apply_chat_template(
        [{"role": "user", "content": QUESTION}], add_generation_prompt=True, tokenize=True
    )
    ids = [int(i) for i in (encoded["input_ids"] if isinstance(encoded, Mapping) else encoded)]
    print("PROBE prompt tokens:", len(ids))
    print("PROBE pieces:", [tokenizer.decode([i]) for i in ids])


if __name__ == "__main__":
    main()
