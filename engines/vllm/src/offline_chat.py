"""Answer chat messages in one batch with ``LLM.chat``, which applies the chat template of the model.

``--thinking`` sets ``enable_thinking`` in the chat template of Qwen3.5. The model then writes its reasoning
between ``<think>`` and ``</think>`` before the answer. The script imports vLLM, so it runs with the Python of
the vLLM environment. From the repository root:

    CUDA_VISIBLE_DEVICES=1 engines/vllm/env/.venv/bin/python engines/vllm/src/offline_chat.py
    CUDA_VISIBLE_DEVICES=1 engines/vllm/env/.venv/bin/python engines/vllm/src/offline_chat.py --thinking
"""

import argparse
import time

from catalog import model_ref
from vllm import LLM, SamplingParams
from vllm.renderers.chat_utils import ChatCompletionMessageParam

QUESTIONS = (
    "What does a KV cache store? Answer in one sentence.",
    "Why is attention quadratic in the sequence length? Answer in one sentence.",
    "What is continuous batching? Answer in one sentence.",
    "What does FlashAttention change? Answer in one sentence.",
)


def parse_args() -> argparse.Namespace:
    """Parse the command line.

    Returns:
        The parsed arguments.
    """
    parser = argparse.ArgumentParser(description="Answer chat messages in one batch with LLM.chat.")
    parser.add_argument("--thinking", action="store_true", help="set enable_thinking in the chat template")
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.5,
        help="Fraction of the GPU memory that vLLM takes for the weights and the KV cache.",
    )
    return parser.parse_args()


def main() -> None:
    """Load the model once, answer all questions in one batch, and print each reply."""
    args = parse_args()
    repo, revision = model_ref()
    llm = LLM(
        model=repo,
        revision=revision,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        language_model_only=True,
    )
    # Temperature 0 selects the most probable token, so two runs give the same text.
    sampling = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)
    conversations: list[list[ChatCompletionMessageParam]] = [
        [{"role": "user", "content": question}] for question in QUESTIONS
    ]

    start = time.perf_counter()
    outputs = llm.chat(conversations, sampling, use_tqdm=False, chat_template_kwargs={"enable_thinking": args.thinking})
    elapsed = time.perf_counter() - start

    generated = 0
    for question, output in zip(QUESTIONS, outputs, strict=True):
        completion = output.outputs[0]
        generated += len(completion.token_ids)
        print(f"Q: {question}\nA ({len(completion.token_ids)} tokens): {completion.text.strip()}\n")
    print(f"{len(outputs)} prompts, {generated} generated tokens, {elapsed:.2f} s for the batch")


if __name__ == "__main__":
    main()
