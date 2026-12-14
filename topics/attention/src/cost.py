"""The cost formulas of the attention note: the work, the bytes, and the score matrix of full attention.

The module counts one call of the full-attention layers of a decoder: `T_new` queries of one request over
`T` positions. It uses the model numbers and the two device rates of the inference basics topic. Run from
the repository root:

    uv run python -m topics.attention.src.cost
"""

from topics.inference_basics.src import cost
from topics.inference_basics.src.cost import Machine, TextConfig

RTX_4090_MEASURED = Machine(
    "RTX 4090", 168.4e12, 955e9, "measured in the GEMM note: the bfloat16 product rate and the bandwidth of a sum"
)


def pair_flops(c: TextConfig) -> int:
    """The work of one (query, key) pair in one layer, over all query heads.

    A pair costs one dot product of `d_h` numbers for the score and `d_h` multiply-adds for the weighted
    sum of the value: `2 * 2 * d_h` FLOP in each query head.
    """
    return 2 * cost.FLOPS_PER_WEIGHT * c.head_dim * c.num_attention_heads


def causal_pairs(t_new: int, t: int) -> int:
    """The pairs that the mask allows: the last `t_new` of `t` positions, each over the positions up to itself."""
    return cost.causal_pairs(t_new, t - t_new)


def dense_pairs(t_new: int, t: int) -> int:
    """The pairs of the complete score matrix. The baseline computes each of them and then masks the forbidden ones."""
    return t_new * t


def attention_flops(c: TextConfig, pairs: int, layers: int | None = None) -> int:
    """The work of the scores and of the weighted sums for `pairs` pairs, in `layers` layers (all of the model by default)."""
    return (c.full_attention_layers if layers is None else layers) * pairs * pair_flops(c)


def score_matrix_bytes(c: TextConfig, t_new: int, t: int, bytes_per_score: int | None = None) -> int:
    """The bytes of the score matrix `[H, T_new, T]` of one layer."""
    return c.num_attention_heads * t_new * t * (c.bytes_per_weight if bytes_per_score is None else bytes_per_score)


def kv_read_bytes(c: TextConfig, t: int, layers: int | None = None) -> int:
    """The bytes of the keys and the values of `t` positions. A call reads each of them one time in each layer."""
    per_layer = 2 * c.num_key_value_heads * c.head_dim * c.bytes_per_weight
    return (c.full_attention_layers if layers is None else layers) * t * per_layer


def intensity(c: TextConfig, t_new: int, t: int) -> float:
    """FLOP per byte of one call: the work of the allowed pairs over the keys and the values that it reads."""
    return attention_flops(c, causal_pairs(t_new, t)) / kv_read_bytes(c, t)


def floors_s(c: TextConfig, machine: Machine, t_new: int, t: int) -> tuple[float, float]:
    """The compute floor and the memory floor of one call, for all full-attention layers."""
    work = attention_flops(c, causal_pairs(t_new, t))
    return work / machine.flops_per_second, kv_read_bytes(c, t) / machine.bytes_per_second


def share_of_matrix_work(c: TextConfig, t_new: int, t: int) -> float:
    """The attention work of a call as a part of the work of its weight matrices."""
    return attention_flops(c, causal_pairs(t_new, t)) / cost.call_flops(c, t_new)


def balance_prefill_tokens(c: TextConfig, machine: Machine) -> float:
    """The prompt length at which a prefill has the FLOP per byte of the machine: `G * (P + 1) / b = balance`."""
    group = c.num_attention_heads // c.num_key_value_heads
    return machine.balance * c.bytes_per_weight / group - 1


def context_where_kv_equals_weights(c: TextConfig) -> float:
    """The context length at which one decode step reads as many bytes of keys and values as of weights."""
    return cost.call_weight_bytes(c) / kv_read_bytes(c, 1)


def main() -> None:
    """Print the counts of the note for Qwen3.5-2B."""
    c = TextConfig()
    print(
        f"shape: {c.full_attention_layers} layers, H {c.num_attention_heads}, H_kv {c.num_key_value_heads}, "
        f"d_h {c.head_dim}, {c.bytes_per_weight} bytes per number"
    )
    print(f"one pair in one layer: {pair_flops(c):,} FLOP, in all layers {attention_flops(c, 1):,} FLOP")
    print(f"keys and values of one token: {kv_read_bytes(c, 1, 1):,} bytes per layer, {kv_read_bytes(c, 1):,} in all")
    print("prefill of P tokens, one layer: the score matrix of the baseline")
    for p in (26, 1024, 2048, 8192, 16384, 32768, 262144):
        print(
            f"  P {p:7,}: {c.num_attention_heads * p * p:>18,} scores, "
            f"{score_matrix_bytes(c, p, p):>18,} bytes in bfloat16, {score_matrix_bytes(c, p, p, 4):>18,} in float32"
        )
    for machine in (cost.RTX_4090_DATASHEET, RTX_4090_MEASURED):
        print(f"machine: {machine.name}, {machine.source}: balance {machine.balance:.1f} FLOP per byte")
        print(f"  a prefill is at the balance at P = {balance_prefill_tokens(c, machine):.0f} tokens")
        print("  prefill of P tokens, all layers:")
        for p in (26, 512, 2048, 8192, 32768):
            work, read = floors_s(c, machine, p, p)
            print(
                f"    P {p:6,}: {attention_flops(c, causal_pairs(p, p)):>18,} FLOP, {kv_read_bytes(c, p):>12,} bytes, "
                f"{intensity(c, p, p):9.1f} FLOP per byte, work {work * 1e3:9.4f} ms, read {read * 1e3:7.4f} ms, "
                f"{100 * share_of_matrix_work(c, p, p):5.2f} % of the matrix work"
            )
        print("  decode of one token at context T, all layers:")
        for t in (27, 1024, 8192, 32768, 262144):
            work, read = floors_s(c, machine, 1, t)
            print(
                f"    T {t:7,}: {attention_flops(c, causal_pairs(1, t)):>15,} FLOP, {kv_read_bytes(c, t):>13,} bytes, "
                f"{intensity(c, 1, t):4.1f} FLOP per byte, work {work * 1e6:8.2f} us, read {read * 1e6:9.2f} us"
            )
    print(
        f"a decode step reads as many bytes of keys and values as of weights at T = "
        f"{context_where_kv_equals_weights(c):,.0f} tokens"
    )


if __name__ == "__main__":
    main()
