"""Complete raw text prompts with ``LLM.generate``: no chat template, several samples per prompt.

``LLM.generate`` sends the text to the model as it is. ``offline_chat.py`` shows ``LLM.chat``, which applies the
chat template first. The script imports vLLM, so it runs with the Python of the vLLM environment. From the
repository root:

    CUDA_VISIBLE_DEVICES=1 engines/vllm/env/.venv/bin/python engines/vllm/src/offline_generate.py
"""

import argparse
import time

from catalog import model_ref
from vllm import LLM, SamplingParams

PROMPTS = (
    "The KV cache of a transformer decoder stores",
    "Continuous batching lets an inference server",
)


def parse_args() -> argparse.Namespace:
    """Parse the command line.

    Returns:
        The parsed arguments.
    """
    parser = argparse.ArgumentParser(description="Complete raw text prompts with LLM.generate.")
    parser.add_argument("--n", type=int, default=2, help="samples per prompt")
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.5)
    return parser.parse_args()


def main() -> None:
    """Load the model, sample ``n`` completions of each prompt in one batch, and print them."""
    args = parse_args()
    repo, revision = model_ref()
    llm = LLM(
        model=repo,
        revision=revision,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        language_model_only=True,
    )
    # A fixed seed makes the random samples repeat from run to run. logprobs=1 returns the log probability of
    # each sampled token.
    sampling = SamplingParams(n=args.n, temperature=0.8, top_p=0.95, seed=0, max_tokens=args.max_tokens, logprobs=1)

    start = time.perf_counter()
    outputs = llm.generate(list(PROMPTS), sampling, use_tqdm=False)
    elapsed = time.perf_counter() - start

    generated = 0
    for output in outputs:
        print(f"prompt ({len(output.prompt_token_ids or [])} tokens): {output.prompt!r}")
        for sample in output.outputs:
            generated += len(sample.token_ids)
            print(f"  [{sample.index}] {sample.finish_reason}, cumulative logprob {sample.cumulative_logprob:.2f}:")
            print(f"      {sample.text.strip()!r}")
    print(f"{len(outputs)} prompts x {args.n} samples, {generated} generated tokens, {elapsed:.2f} s for the batch")


if __name__ == "__main__":
    main()
