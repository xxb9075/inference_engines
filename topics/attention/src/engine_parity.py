"""Compare the baseline with the attention kernel of an engine, on the tensors that a probe of the engine saved.

A capture file holds the inputs and the output of one attention call of one layer: the queries `q`
`[H, T_new, d_h]`, the keys `k` and the values `v` `[H_kv, T, d_h]` that the kernel read from the KV cache,
and its output `out` `[H, T_new, d_h]`. The baseline computes the same call in `float64`. No engine is
imported. `engines/vllm/src/probe_attention.py` writes the files of vLLM. Run from the repository root:

    uv run python -m topics.attention.src.engine_parity archive/attention/vllm_layer3_step1.pt
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

import torch

from topics.attention.src.attention import full_attention


@dataclass(frozen=True)
class Parity:
    """The difference between the output of an engine kernel and the baseline on the same inputs."""

    t_new: int
    t: int
    largest_difference: float
    """The largest difference of two outputs, as a part of the largest output."""
    equal_after_rounding: float
    """The part of the outputs that are equal when the baseline is rounded to the data type of the engine."""


def compare(path: Path) -> Parity:
    """Run the baseline on the inputs of one capture file and compare with the output of the engine."""
    capture = torch.load(path, weights_only=True)
    q, k, v, out = (capture[name] for name in ("q", "k", "v", "out"))
    ours = full_attention(q.double(), k.double(), v.double())
    difference = (ours - out.double()).abs().max() / out.double().abs().max()
    equal = (ours.to(out.dtype) == out).double().mean()
    return Parity(q.shape[1], k.shape[1], float(difference), float(equal))


def main() -> None:
    """Print the parity of each capture file."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("captures", type=Path, nargs="+")
    args = parser.parse_args()
    for path in args.captures:
        p = compare(path)
        print(
            f"{path.name}: T_new {p.t_new}, T {p.t}, largest difference {p.largest_difference:.2e} of the largest "
            f"output, {100 * p.equal_after_rounding:.2f} % of the outputs equal after rounding"
        )


if __name__ == "__main__":
    main()
