"""Print which step function, scheduler, and executor the in-process engine of the LLM class uses.

The script reads attributes of the engine after its start. It changes no vLLM code. Run from the
repository root:

    CUDA_VISIBLE_DEVICES=1 VLLM_ENABLE_V1_MULTIPROCESSING=0 engines/vllm/env/.venv/bin/python \
        engines/vllm/src/probe_step_fn.py 2>&1 | grep PROBE
"""

from catalog import model_ref
from vllm import LLM
from vllm.v1.engine.core_client import InprocClient


def main() -> None:
    """Start the engine in this process and print five facts about it."""
    repo, revision = model_ref()
    llm = LLM(model=repo, revision=revision, max_model_len=4096, gpu_memory_utilization=0.5, language_model_only=True)
    client = llm.llm_engine.engine_core
    print("PROBE client:", type(client).__name__)
    assert isinstance(client, InprocClient), "set VLLM_ENABLE_V1_MULTIPROCESSING=0"
    core = client.engine_core
    print("PROBE step_fn:", core.step_fn.__name__)
    print("PROBE scheduler:", type(core.scheduler).__name__)
    print("PROBE executor:", type(core.model_executor).__name__)
    print("PROBE batch_queue_size:", core.batch_queue_size, "async_scheduling:", core.async_scheduling)


if __name__ == "__main__":
    main()
