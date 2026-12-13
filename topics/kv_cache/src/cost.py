"""Print the cost numbers of the KV cache note: the work and the time with and without the cache, and its size.

The script runs the baseline (`decoder.py`) and the variant with the cache (`cached_decoder.py`) on the
same weights and the same prompt. Run from the repository root:

    uv run python -m topics.kv_cache.src.cost
"""

import statistics
import time
from collections.abc import Callable

import torch
from torch import Tensor

from topics.kv_cache.src import cached_decoder, decoder
from topics.kv_cache.src.cached_decoder import kv_bytes_per_token
from topics.kv_cache.src.decoder import (
    DecoderConfig,
    Generation,
    Weights,
    Work,
    attend,
    embed,
    forward_full,
    init_weights,
    mlp,
    project_qkv,
    rms_norm,
    unembed,
)

SWEEP_CONFIG = DecoderConfig(
    vocab_size=1000, d_model=256, n_layers=4, n_heads=8, n_kv_heads=2, max_len=1024, dtype=torch.float32
)
SWEEP_PROMPT_LEN = 32
SWEEP_NEW_TOKENS = (32, 64, 128, 256, 512)
REPEATS = 3


def token_passes_without_cache(p: int, n: int) -> int:
    """Step `i` computes `p + i` tokens: `n * p + n * (n - 1) / 2`."""
    return n * p + n * (n - 1) // 2


def token_passes_with_cache(p: int, n: int) -> int:
    """Prefill computes `p` tokens. Each later step computes one token: `p + n - 1`."""
    return p + n - 1


def attention_scores_without_cache(p: int, n: int, layers: int, heads: int) -> int:
    """Step `i` computes a square score matrix of `p + i` rows, in each layer and each query head."""
    return layers * heads * sum((p + i) ** 2 for i in range(n))


def attention_scores_with_cache(p: int, n: int, layers: int, heads: int) -> int:
    """Prefill computes `p * p` scores. Each later step computes one row over all cached positions."""
    return layers * heads * (p * p + sum(p + i for i in range(1, n)))


def logits_without_history(weights: Weights, config: DecoderConfig, tokens: Tensor) -> Tensor:
    """Compute the logits of the last token when it reads no old position: the wrong shortcut.

    The token keeps its position, but its queries see only its own key and value.
    """
    last = tokens.shape[0] - 1
    x = embed(weights, tokens[last:], first_position=last)
    for layer in weights.layers:
        q, k, v = project_qkv(layer, rms_norm(x), config)
        x = x + attend(q, k, v, config, first_position=last, work=Work()) @ layer.w_o
        x = x + mlp(layer, rms_norm(x))
    return unembed(weights, x)[-1]


def median_seconds(run: Callable[[], Generation]) -> float:
    """Return the median wall time of `REPEATS` calls of `run`, after one warm-up call."""
    run()
    times = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        run()
        times.append(time.perf_counter() - start)
    return statistics.median(times)


def print_example() -> None:
    """The worked example: 5 prompt tokens, 3 new tokens, the default config in three head layouts."""
    prompt = torch.tensor([3, 1, 4, 1, 5])
    print("== Worked example: P = 5, N = 3, L = 2, H = 4, d_h = 2, float64 ==")
    print("layout  H_kv  tokens_equal  max_logit_diff  passes(no,yes)  scores(no,yes)  cache_bytes  formula_bytes")
    for name, n_kv_heads in (("MHA", 4), ("GQA", 2), ("MQA", 1)):
        config = DecoderConfig(n_kv_heads=n_kv_heads)
        weights = init_weights(config)
        plain = decoder.generate(weights, config, prompt, n_new=3)
        cached = cached_decoder.generate(weights, config, prompt, n_new=3)
        per_token = kv_bytes_per_token(config.n_layers, n_kv_heads, config.d_head, bytes_per_number=8)
        positions = prompt.shape[0] + 3 - 1
        print(
            f"{name:6}  {n_kv_heads:4}  {torch.equal(plain.tokens, cached.tokens)!s:12}  "
            f"{(plain.logits - cached.logits).abs().max().item():14.2e}  "
            f"{plain.work.token_passes:>6},{cached.work.token_passes:<7}  "
            f"{plain.work.attention_scores:>6},{cached.work.attention_scores:<7}  "
            f"{cached.cache_bytes:11}  {positions} x {per_token} = {positions * per_token}"
        )
    config = DecoderConfig()
    weights = init_weights(config)
    right = forward_full(weights, config, prompt, Work())[-1]
    alone = logits_without_history(weights, config, prompt)
    print(
        f"last prompt token with no old position (GQA): selects token {alone.argmax().item()}, "
        f"the baseline selects {right.argmax().item()}, max_logit_diff {(right - alone).abs().max().item():.2f}"
    )


def print_sweep() -> None:
    """The time of one generation against the number of new tokens, on the CPU."""
    config = SWEEP_CONFIG
    weights = init_weights(config)
    prompt = torch.arange(SWEEP_PROMPT_LEN) % config.vocab_size
    layers, heads, p = config.n_layers, config.n_heads, SWEEP_PROMPT_LEN
    print(f"\n== Sweep: P = {p}, L = {layers}, H = {heads}, H_kv = {config.n_kv_heads}, d = {config.d_model}, ")
    print(f"   float32, CPU, {torch.get_num_threads()} threads, median of {REPEATS} runs after 1 warm-up ==")
    print(
        "N    passes_no  passes_yes  scores_no     scores_yes  sec_no   sec_yes  ms/tok_no  ms/tok_yes  speedup  max_diff"
    )
    with torch.inference_mode():
        for n in SWEEP_NEW_TOKENS:
            plain = decoder.generate(weights, config, prompt, n)
            cached = cached_decoder.generate(weights, config, prompt, n)
            assert plain.work.token_passes == token_passes_without_cache(p, n)
            assert cached.work.token_passes == token_passes_with_cache(p, n)
            assert plain.work.attention_scores == attention_scores_without_cache(p, n, layers, heads)
            assert cached.work.attention_scores == attention_scores_with_cache(p, n, layers, heads)
            assert torch.equal(plain.tokens, cached.tokens)
            sec_no = median_seconds(lambda n=n: decoder.generate(weights, config, prompt, n))
            sec_yes = median_seconds(lambda n=n: cached_decoder.generate(weights, config, prompt, n))
            print(
                f"{n:<4} {plain.work.token_passes:<10} {cached.work.token_passes:<11} "
                f"{plain.work.attention_scores:<13} {cached.work.attention_scores:<11} "
                f"{sec_no:<8.4f} {sec_yes:<8.4f} {1e3 * sec_no / n:<10.3f} {1e3 * sec_yes / n:<11.3f} "
                f"{sec_no / sec_yes:<8.1f} "
                f"{(plain.logits - cached.logits).abs().max().item():.2e}"
            )


def print_sizes() -> None:
    """The cache size of one token for three head layouts of one model shape."""
    print("\n== Cache size of one token: 2 x L x H_kv x d_h x bytes ==")
    print("shape: L = 24 layers, H = 8 query heads, d_h = 256, 2 bytes per number (16-bit float)")
    for name, n_kv_heads in (("MHA", 8), ("GQA", 2), ("MQA", 1)):
        size = kv_bytes_per_token(n_layers=24, n_kv_heads=n_kv_heads, d_head=256, bytes_per_number=2)
        print(
            f"{name}  H_kv = {n_kv_heads}:  {size:>7} bytes per token, {size * 262144 / 2**30:6.2f} GiB at 262,144 tokens"
        )


def main() -> None:
    """Print the three parts."""
    torch.manual_seed(0)
    print_example()
    print_sweep()
    print_sizes()


if __name__ == "__main__":
    main()
