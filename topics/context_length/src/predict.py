"""Predict TTFT, TPOT and the KV cache use of one request at each prompt length, from the cost model.

The prediction starts from the measured point of a short prompt and adds what the theory says that a longer
prompt costs:

- TTFT adds the matrix work of the extra prompt tokens and the extra attention pairs, at the measured
  `bfloat16` rate `R` of the GPU.
- TPOT adds the read of the keys and the values of the extra context, at the measured bandwidth `BW`.
- The KV cache holds one block of 576 positions per 576 tokens of the request in the attention group, and
  3 blocks in each of the 3 Gated DeltaNet groups.

Run from the repository root (the two times are the medians of the short point, in ms):

    uv run python -m topics.context_length.src.predict --ttft-ms 60 --tpot-ms 4.6
"""

import argparse
import json
import math
from dataclasses import asdict, dataclass

from topics.attention.src.cost import RTX_4090_MEASURED
from topics.inference_basics.src.cost import (
    Machine,
    TextConfig,
    attention_score_flops,
    causal_pairs,
    flops_per_token,
    kv_bytes_per_token,
)

LENGTHS = [1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 196608, 260096]
REPLY = 256
BLOCK = 576
"""Positions per KV block: the attention page that holds one Gated DeltaNet state (`engines/vllm/doc/architecture.md`)."""
STATE_BLOCKS = 9
"""3 blocks in each of the 3 Gated DeltaNet groups of a request, with prefix caching on."""
POOL = 2300
"""Blocks of the KV pool of the default server, from its startup log. One of them is the null block."""


@dataclass(frozen=True)
class Point:
    """The prediction for one prompt length."""

    prompt: int
    ttft_ms: float
    attention_share: float
    tpot_ms: float
    kv_read_mb: float
    blocks: int
    kv_use: float
    fit: int


def prefill_flops(c: TextConfig, prompt: int) -> int:
    """The matrix work and the attention work of a prompt of `prompt` tokens."""
    return prompt * flops_per_token(c) + attention_score_flops(c, causal_pairs(prompt))


def blocks_per_request(prompt: int, reply: int = REPLY) -> int:
    """The KV blocks that one request holds at the end of its reply."""
    return math.ceil((prompt + reply) / BLOCK) + STATE_BLOCKS


def predict(
    prompt: int, base_prompt: int, base_ttft_ms: float, base_tpot_ms: float, c: TextConfig, m: Machine
) -> Point:
    """Predict one point from the measured short point.

    Args:
        prompt: The prompt length to predict.
        base_prompt: The prompt length of the measured point.
        base_ttft_ms: The measured median TTFT of that point.
        base_tpot_ms: The measured median TPOT of that point.
        c: The model.
        m: The machine rates.

    Returns:
        The predicted point.
    """
    extra_work = prefill_flops(c, prompt) - prefill_flops(c, base_prompt)
    attention = attention_score_flops(c, causal_pairs(prompt))
    # Both points have the same reply, so the extra context of each decode step is the extra prompt.
    extra_context = (prompt - base_prompt) * kv_bytes_per_token(c)
    blocks = blocks_per_request(prompt)
    return Point(
        prompt=prompt,
        ttft_ms=base_ttft_ms + 1e3 * extra_work / m.flops_per_second,
        attention_share=attention / prefill_flops(c, prompt),
        tpot_ms=base_tpot_ms + 1e3 * extra_context / m.bytes_per_second,
        kv_read_mb=(prompt + REPLY / 2) * kv_bytes_per_token(c) / 1e6,
        blocks=blocks,
        kv_use=blocks / (POOL - 1),
        fit=(POOL - 1) // blocks,
    )


def main() -> None:
    """Print one prediction per length as JSON lines."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ttft-ms", type=float, required=True, help="measured median TTFT of the short point")
    parser.add_argument("--tpot-ms", type=float, required=True, help="measured median TPOT of the short point")
    parser.add_argument("--base", type=int, default=LENGTHS[0], help="prompt length of the short point")
    args = parser.parse_args()
    for prompt in LENGTHS:
        point = predict(prompt, args.base, args.ttft_ms, args.tpot_ms, TextConfig(), RTX_4090_MEASURED)
        print(json.dumps(asdict(point)))


if __name__ == "__main__":
    main()
