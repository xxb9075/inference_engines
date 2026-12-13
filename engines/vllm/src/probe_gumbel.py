"""Call the sampling kernel of vLLM on a 4-token vocabulary and compare its draws with softmax.

vLLM samples with the Gumbel-max method: it adds one noise value to each logit and takes the argmax.
The noise is a function of the seed of the request, the position of the token, and the token id.
This script draws 200000 tokens at 200000 positions from one fixed logits row and prints three checks.
The share of each token must match softmax(logits / temperature), the same seed must give the same
draws, and temperature 0 must give the argmax. Run from the repository root:

    CUDA_VISIBLE_DEVICES=1 engines/vllm/env/.venv/bin/python engines/vllm/src/probe_gumbel.py
"""

import torch
from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample

LOGITS = [2.0, 1.0, 0.0, -1.0]
TEMPERATURE = 0.8
NUM_DRAWS = 200_000


def draw(temperature: float, seed: int, num_draws: int = NUM_DRAWS) -> torch.Tensor:
    """Sample one token at each of `num_draws` positions of one request.

    Args:
        temperature: The temperature of the request. 0 selects the argmax.
        seed: The seed of the request.
        num_draws: The number of positions.

    Returns:
        The sampled token ids, shape [num_draws], int64.
    """
    device = torch.device("cuda")
    logits = torch.tensor(LOGITS, dtype=torch.float32, device=device).repeat(num_draws, 1)
    # All rows belong to the request in row 0 of the state table of the sampler.
    expanded_idx_mapping = torch.zeros(num_draws, dtype=torch.int32, device=device)
    return gumbel_sample(
        logits,
        expanded_idx_mapping,
        torch.tensor([temperature], dtype=torch.float32, device=device),
        torch.tensor([seed], dtype=torch.int64, device=device),
        torch.arange(num_draws, dtype=torch.int64, device=device),
        apply_temperature=True,
        is_drafting=False,
    )


def main() -> None:
    """Print the three checks."""
    expected = torch.softmax(torch.tensor(LOGITS) / TEMPERATURE, dim=0)
    sampled = draw(TEMPERATURE, seed=7)
    share = torch.bincount(sampled.cpu(), minlength=len(LOGITS)).double() / NUM_DRAWS
    print(f"logits {LOGITS}, temperature {TEMPERATURE}, {NUM_DRAWS} draws, seed 7")
    print("| Token | softmax(logits / T) | Share of the draws | Difference |")
    print("|---|---|---|---|")
    for token in range(len(LOGITS)):
        diff = share[token].item() - expected[token].item()
        print(f"| {token} | {expected[token].item():.4f} | {share[token].item():.4f} | {diff:+.4f} |")
    # One standard error of a share p over n draws is sqrt(p (1 - p) / n).
    worst = max((expected[t] * (1 - expected[t]) / NUM_DRAWS).sqrt().item() for t in range(len(LOGITS)))
    print(f"largest standard error of a share: {worst:.4f}")
    print(f"first 12 draws, seed 7: {sampled[:12].tolist()}")
    again = draw(TEMPERATURE, seed=7)
    print(f"same seed, second call: {again[:12].tolist()}, all equal: {bool((again == sampled).all())}")
    other = draw(TEMPERATURE, seed=8)
    print(f"seed 8: {other[:12].tolist()}, equal positions: {(other == sampled).double().mean().item():.4f}")
    greedy = draw(0.0, seed=7)
    print(f"temperature 0: tokens {sorted(set(greedy.tolist()))}, argmax of the logits: {LOGITS.index(max(LOGITS))}")


if __name__ == "__main__":
    main()
