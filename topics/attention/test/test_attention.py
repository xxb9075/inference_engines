"""The baseline full attention against values worked by hand, the formula as loops, the library, and a kernel of vLLM."""

from pathlib import Path

import torch
import torch.nn.functional as F

from topics.attention.src.attention import attention_by_definition, causal_mask, example, full_attention, scores
from topics.attention.src.engine_parity import compare

DATA = Path(__file__).parent / "data"
ROUNDING = 1e-12
"""Two `float64` paths that add the same terms in another order differ by the rounding of a few additions."""


def random_qkv(n_heads: int, n_kv_heads: int, t_new: int, t: int, d_head: int) -> tuple[torch.Tensor, ...]:
    generator = torch.Generator().manual_seed(0)
    q = torch.randn(n_heads, t_new, d_head, dtype=torch.float64, generator=generator)
    k = torch.randn(n_kv_heads, t, d_head, dtype=torch.float64, generator=generator)
    v = torch.randn(n_kv_heads, t, d_head, dtype=torch.float64, generator=generator)
    return q, k, v


def test_example_gives_the_weights_and_the_outputs_of_the_note() -> None:
    q, k, v = example()
    weights = torch.softmax(scores(q, k).masked_fill(causal_mask(3, 3), float("-inf")), dim=-1)[0]
    expected = torch.tensor([[1, 0, 0], [1 / 3, 2 / 3, 0], [1 / 7, 2 / 7, 4 / 7]], dtype=torch.float64)
    assert torch.allclose(weights, expected, atol=ROUNDING)
    out = full_attention(q, k, v)[0]
    hand = torch.tensor([[21.0, 0, 0, 0], [7, 14, 0, 0], [3, 6, 12, 0]], dtype=torch.float64)
    assert torch.allclose(out, hand, atol=1e-10)


def test_without_the_mask_the_first_query_reads_the_later_tokens() -> None:
    q, k, v = example()
    # The scores of query 0 are [0, ln 2, ln 2]: the weights are [1/5, 2/5, 2/5] of 21.
    hand = torch.tensor([4.2, 8.4, 8.4, 0], dtype=torch.float64)
    assert torch.allclose(full_attention(q, k, v, causal=False)[0, 0], hand, atol=1e-10)


def test_tensor_form_equals_the_formula_as_loops() -> None:
    q, k, v = random_qkv(n_heads=4, n_kv_heads=2, t_new=3, t=5, d_head=4)
    assert torch.allclose(full_attention(q, k, v), attention_by_definition(q, k, v), atol=ROUNDING)


def test_grouped_product_equals_the_product_with_repeated_keys() -> None:
    q, k, _ = random_qkv(n_heads=8, n_kv_heads=2, t_new=3, t=5, d_head=4)
    repeated = q @ k.repeat_interleave(4, dim=0).transpose(-1, -2) / 4**0.5
    assert torch.allclose(scores(q, k), repeated, atol=ROUNDING)


def test_prefill_equals_the_library() -> None:
    q, k, v = random_qkv(n_heads=8, n_kv_heads=2, t_new=16, t=16, d_head=4)
    library = F.scaled_dot_product_attention(q[None], k[None], v[None], is_causal=True, enable_gqa=True)[0]
    assert torch.allclose(full_attention(q, k, v), library, atol=ROUNDING)


def test_decode_equals_the_library() -> None:
    q, k, v = random_qkv(n_heads=8, n_kv_heads=2, t_new=1, t=16, d_head=4)
    library = F.scaled_dot_product_attention(q[None], k[None], v[None], enable_gqa=True)[0]
    assert torch.allclose(full_attention(q, k, v), library, atol=ROUNDING)


def test_decode_row_equals_the_last_row_of_prefill() -> None:
    q, k, v = random_qkv(n_heads=4, n_kv_heads=2, t_new=6, t=6, d_head=4)
    assert torch.allclose(full_attention(q[:, -1:], k, v), full_attention(q, k, v)[:, -1:], atol=ROUNDING)


def test_queries_of_a_chunk_equal_the_same_rows_of_one_prefill() -> None:
    q, k, v = random_qkv(n_heads=4, n_kv_heads=2, t_new=6, t=6, d_head=4)
    # The queries 2 and 3 as a chunk over the first 4 positions: a rectangle [2, 4] of scores.
    assert torch.allclose(full_attention(q[:, 2:4], k[:, :4], v[:, :4]), full_attention(q, k, v)[:, 2:4], atol=ROUNDING)


def test_a_later_token_does_not_change_an_earlier_output() -> None:
    q, k, v = random_qkv(n_heads=4, n_kv_heads=2, t_new=6, t=6, d_head=4)
    assert torch.allclose(full_attention(q[:, :5], k[:, :5], v[:, :5]), full_attention(q, k, v)[:, :5], atol=ROUNDING)


def test_baseline_matches_the_attention_kernel_of_vllm() -> None:
    # One decode call of layer 3 of Qwen3.5-2B in vLLM: 1 query over 27 positions, saved by probe_attention.py.
    parity = compare(DATA / "vllm_layer3_decode.pt")
    assert (parity.t_new, parity.t) == (1, 27)
    # The kernel writes `bfloat16`, which keeps 8 bits: one step is 2^-8 = 0.4 % to 0.8 % of a value.
    assert parity.largest_difference < 2**-7
    assert parity.equal_after_rounding > 0.75
