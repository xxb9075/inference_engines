"""The cost formulas of full attention against counts worked by hand and against the shared cost model."""

import pytest

from topics.attention.src import cost as attention_cost
from topics.inference_basics.src import cost
from topics.inference_basics.src.cost import Machine, TextConfig

C = TextConfig()
SMALL = TextConfig(full_attention_layers=1, num_attention_heads=1, num_key_value_heads=1, head_dim=4)
"""The example of the note: one layer, one head, a head width of 4."""


def test_pairs_of_the_example() -> None:
    # 3 queries over 3 keys: the mask allows 1 + 2 + 3 pairs of the 9.
    assert attention_cost.causal_pairs(3, 3) == 6
    assert attention_cost.dense_pairs(3, 3) == 9
    # The last query alone over 3 keys.
    assert attention_cost.causal_pairs(1, 3) == 3


def test_flops_of_the_example() -> None:
    # One pair: 4 products and 4 additions for the score, the same for the weighted sum.
    assert attention_cost.pair_flops(SMALL) == 16
    assert attention_cost.attention_flops(SMALL, 6) == 96


def test_pair_flops_of_the_model() -> None:
    # 2 * 2 * 256 = 1,024 FLOP per pair and head, 8 heads, 6 layers.
    assert attention_cost.pair_flops(C) == 8_192
    assert attention_cost.attention_flops(C, 1) == 49_152


def test_flops_equal_the_shared_cost_model() -> None:
    for t_new, t in ((26, 26), (1, 27), (8064, 16128)):
        pairs = attention_cost.causal_pairs(t_new, t)
        assert attention_cost.attention_flops(C, pairs) == cost.attention_score_flops(C, pairs)


def test_score_matrix_of_a_prefill() -> None:
    # 8 heads * 8192 * 8192 scores of 2 bytes: 1 GiB for one layer.
    assert attention_cost.score_matrix_bytes(C, 8192, 8192) == 2**30
    assert attention_cost.score_matrix_bytes(C, 32768, 32768) == 16 * 2**30


def test_key_value_bytes_equal_the_shared_cost_model() -> None:
    # 2 * 2 heads * 256 numbers * 2 bytes = 2,048 bytes per token and layer.
    assert attention_cost.kv_read_bytes(C, 1, layers=1) == 2_048
    assert attention_cost.kv_read_bytes(C, 1000) == 1000 * cost.kv_bytes_per_token(C)


def test_decode_has_four_flop_per_byte_at_each_context() -> None:
    # 2 * G / b = 2 * 4 / 2.
    for t in (1, 27, 262_144):
        assert attention_cost.intensity(C, 1, t) == pytest.approx(4.0)


def test_prefill_intensity_grows_with_the_prompt() -> None:
    # G * (P + 1) / b = 2 * (P + 1).
    assert attention_cost.intensity(C, 26, 26) == pytest.approx(54.0)
    assert attention_cost.intensity(C, 8192, 8192) == pytest.approx(16_386.0)


def test_balance_of_a_prefill() -> None:
    machine = Machine("hand", flops_per_second=200.0, bytes_per_second=1.0, source="made for the test")
    # 2 * (P + 1) = 200 gives P = 99.
    assert attention_cost.balance_prefill_tokens(C, machine) == pytest.approx(99.0)


def test_floors_of_a_decode_step_at_the_full_context() -> None:
    work, read = attention_cost.floors_s(C, attention_cost.RTX_4090_MEASURED, 1, 262_144)
    # 262,144 * 12,288 bytes = 3,221,225,472 bytes at 955 GB/s, and 4 FLOP per byte at 168.4 TFLOPS.
    assert read == pytest.approx(3.373e-3, rel=1e-3)
    assert work == pytest.approx(76.5e-6, rel=1e-3)


def test_share_of_the_matrix_work() -> None:
    assert attention_cost.share_of_matrix_work(C, 8192, 8192) == pytest.approx(0.0733, abs=1e-4)
    assert attention_cost.share_of_matrix_work(C, 1024, 1024) == pytest.approx(0.0092, abs=1e-4)


def test_context_where_the_keys_and_values_equal_the_weights() -> None:
    # 3,763,650,176 bytes of weights / 12,288 bytes per token.
    assert attention_cost.context_where_kv_equals_weights(C) == pytest.approx(306_287, abs=1)
