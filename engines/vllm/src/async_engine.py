"""Run three requests at the same time on ``AsyncLLM``, the engine class under ``vllm serve``.

The API server is a FastAPI application around one ``AsyncLLM``. This script uses the same object without
HTTP. Each request streams its new tokens (``RequestOutputKind.DELTA``). The printed order of the chunks shows
that the engine steps all requests together: the chunks of the three requests interleave. The script imports
vLLM, so it runs with the Python of the vLLM environment. From the repository root:

    CUDA_VISIBLE_DEVICES=1 engines/vllm/env/.venv/bin/python engines/vllm/src/async_engine.py
"""

import argparse
import asyncio
import time

from catalog import model_ref
from vllm import SamplingParams
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.sampling_params import RequestOutputKind
from vllm.v1.engine.async_llm import AsyncLLM

PROMPTS = (
    "The KV cache of a transformer decoder stores",
    "Continuous batching lets an inference server",
    "Paged attention splits the KV cache into",
)


def parse_args() -> argparse.Namespace:
    """Parse the command line.

    Returns:
        The parsed arguments.
    """
    parser = argparse.ArgumentParser(description="Run three requests at the same time on AsyncLLM.")
    parser.add_argument("--max-tokens", type=int, default=24)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.5)
    return parser.parse_args()


async def run_one(engine: AsyncLLM, index: int, max_tokens: int, events: list[tuple[float, int, int]]) -> str:
    """Stream one request and record the arrival time and the token count of each chunk.

    Args:
        engine: The engine.
        index: The index of the prompt in ``PROMPTS``, also the request id.
        max_tokens: The limit of generated tokens.
        events: The list that collects ``(time, request index, new tokens)`` of every chunk.

    Returns:
        The generated text.
    """
    sampling = SamplingParams(temperature=0.0, max_tokens=max_tokens, output_kind=RequestOutputKind.DELTA)
    text = []
    async for output in engine.generate({"prompt": PROMPTS[index]}, sampling, request_id=str(index)):
        delta = output.outputs[0]
        events.append((time.perf_counter(), index, len(delta.token_ids)))
        text.append(delta.text)
    return "".join(text)


async def main() -> None:
    """Start the engine, submit the three requests together, and print the chunk order and the texts."""
    args = parse_args()
    repo, revision = model_ref()
    engine_args = AsyncEngineArgs(
        model=repo,
        revision=revision,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        language_model_only=True,
    )
    engine = AsyncLLM.from_engine_args(engine_args)
    try:
        events: list[tuple[float, int, int]] = []
        start = time.perf_counter()
        texts = await asyncio.gather(*(run_one(engine, i, args.max_tokens, events) for i in range(len(PROMPTS))))
        print("chunk order (request:tokens):", " ".join(f"{index}:{count}" for _, index, count in events[:24]), "...")
        for index, text in enumerate(texts):
            first = next(t for t, i, _ in events if i == index)
            print(f"[{index}] first chunk after {1000 * (first - start):.1f} ms: {PROMPTS[index]}{text}")
        print(f"{len(events)} chunks in {time.perf_counter() - start:.2f} s")
    finally:
        engine.shutdown()


if __name__ == "__main__":
    asyncio.run(main())
