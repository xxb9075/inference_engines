"""Full attention in plain tensor operations: the baseline of the attention family.

`full_attention` computes the attention of `T_new` queries over `T` keys and values, with a causal mask
and with grouped key-value heads. It builds the complete score matrix `[H, T_new, T]`, as the formula
says. That matrix is the cost that the kernels and the variants of the family lower. Each of them shares
the interface of this function, so a test can compare their outputs.

`attention_by_definition` is the same formula as loops over single numbers. It is the second path of the
tests, for shapes that a reader can check by hand. Run the example of the note from the repository root:

    uv run python -m topics.attention.src.attention
"""

import math

import torch
from torch import Tensor

LN2 = math.log(2.0)


def causal_mask(t_new: int, t: int, device: torch.device | None = None) -> Tensor:
    """The pairs that a causal decoder forbids, as `[T_new, T]`.

    The keys are the positions `0` to `T - 1`. The queries are the last `T_new` of these positions, so query
    row `i` is the position `T - T_new + i`. An entry is true when the key is after the query.
    """
    query_positions = torch.arange(t - t_new, t, device=device).unsqueeze(1)
    key_positions = torch.arange(t, device=device).unsqueeze(0)
    return key_positions > query_positions


def scores(q: Tensor, k: Tensor) -> Tensor:
    """The scaled dot product of each query with each key, as `[H, T_new, T]`.

    The `G = H / H_kv` query heads of one group read the same key head. The function puts them along the
    query axis, `[H_kv, G * T_new, d_h]`, so one product serves the group and no key is copied.
    """
    n_heads, t_new, d_head = q.shape
    n_kv_heads, t, _ = k.shape
    grouped = q.reshape(n_kv_heads, (n_heads // n_kv_heads) * t_new, d_head)
    return (grouped @ k.transpose(-1, -2)).view(n_heads, t_new, t) / math.sqrt(d_head)


def full_attention(q: Tensor, k: Tensor, v: Tensor, causal: bool = True) -> Tensor:
    """The attention output of `T_new` queries over `T` keys and values.

    Args:
        q: Queries `[H, T_new, d_h]` of the last `T_new` positions.
        k: Keys `[H_kv, T, d_h]` of the positions `0` to `T - 1`. `H_kv` divides `H`.
        v: Values `[H_kv, T, d_h]` of the same positions.
        causal: With the mask, a query reads only the keys up to its own position.

    Returns:
        One weighted sum of values for each query, `[H, T_new, d_h]`.
    """
    n_heads, t_new, d_head = q.shape
    n_kv_heads, t, _ = k.shape
    s = scores(q, k)
    if causal:
        s = s.masked_fill(causal_mask(t_new, t, q.device), float("-inf"))
    weights = torch.softmax(s, dim=-1)
    grouped = weights.view(n_kv_heads, (n_heads // n_kv_heads) * t_new, t)
    return (grouped @ v).view(n_heads, t_new, d_head)


def attention_by_definition(q: Tensor, k: Tensor, v: Tensor, causal: bool = True) -> Tensor:
    """The same output as `full_attention`, with one loop for each index of the formula."""
    n_heads, t_new, d_head = q.shape
    n_kv_heads, t, _ = k.shape
    group = n_heads // n_kv_heads
    out = torch.zeros_like(q)
    for h in range(n_heads):
        keys, values = k[h // group], v[h // group]
        for i in range(t_new):
            last = t - t_new + i if causal else t - 1
            raw = [sum(float(q[h, i, c]) * float(keys[j, c]) for c in range(d_head)) for j in range(last + 1)]
            exps = [math.exp(s / math.sqrt(d_head)) for s in raw]
            for j, e in enumerate(exps):
                out[h, i] += (e / sum(exps)) * values[j]
    return out


def example() -> tuple[Tensor, Tensor, Tensor]:
    """The example of the note: 3 tokens, one head, `d_h = 4`, with weights that are simple fractions.

    A score is `q . k / 2`. The entries `2 ln 2` make each score a multiple of `ln 2`, so the softmax
    gives the weights `[1]`, `[1/3, 2/3]`, and `[1/7, 2/7, 4/7]`.
    """
    q = torch.tensor([[[1.0, 1, 0, 0], [1, 1, 0, 0], [1, 2, 0, 0]]], dtype=torch.float64)
    k = torch.tensor([[[0.0, 0, 0, 0], [2 * LN2, 0, 0, 0], [0, 2 * LN2, 0, 0]]], dtype=torch.float64)
    v = torch.tensor([[[21.0, 0, 0, 0], [0, 21, 0, 0], [0, 0, 21, 0]]], dtype=torch.float64)
    return q, k, v


def main() -> None:
    """Print the example of the note: the scores, the weights, and the output in prefill and in decode."""
    q, k, v = example()
    torch.set_printoptions(precision=4, sci_mode=False)
    s = scores(q, k)[0]
    print("scores / ln 2, each query (row) against each key (column):")
    print(s / LN2)
    masked = s.masked_fill(causal_mask(3, 3), float("-inf"))
    print("weights with the causal mask:")
    print(torch.softmax(masked, dim=-1))
    print("prefill, T_new = 3: output of each query")
    print(full_attention(q, k, v)[0])
    print("decode, T_new = 1: the last query alone over the 3 keys")
    print(full_attention(q[:, 2:], k, v)[0])
    print("without the mask, the first query reads the two later tokens:")
    print(full_attention(q, k, v, causal=False)[0, 0])
    print("the formula as loops gives the same prefill output:")
    print(attention_by_definition(q, k, v)[0])


if __name__ == "__main__":
    main()
