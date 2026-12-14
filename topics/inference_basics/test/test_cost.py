"""Compare the cost formulas with the weight file of the model and with values worked by hand."""

from pathlib import Path

import pytest

from topics.inference_basics.src import cost
from topics.inference_basics.src.census import LANGUAGE_PARTS, census, load_header

HEADER = Path(__file__).parent / "data" / "qwen3_5_2b_header.json"

# A decoder that is small enough to count by hand: 1 full-attention layer and 1 Gated DeltaNet layer.
SMALL = cost.TextConfig(
    vocab_size=10,
    hidden_size=4,
    intermediate_size=8,
    num_hidden_layers=2,
    full_attention_layers=1,
    num_attention_heads=2,
    num_key_value_heads=1,
    head_dim=2,
    attn_output_gate=False,
    linear_num_heads=2,
    linear_key_head_dim=2,
    linear_value_head_dim=2,
    linear_conv_kernel_dim=4,
)
SLOW = cost.Machine(name="hand", flops_per_second=100.0, bytes_per_second=10.0, source="made for the test")


def test_config_formulas_give_the_counts_of_the_weight_file() -> None:
    """The formulas read only `config.json`. The census reads only the tensor shapes of the weight file."""
    parts = census(load_header(HEADER))
    formula = cost.part_params(cost.TextConfig())
    assert set(formula) == set(LANGUAGE_PARTS)
    for name in LANGUAGE_PARTS:
        assert formula[name] == parts[name].params, name


def test_small_config_matches_the_hand_count() -> None:
    """Table 10 x 4. MLP 3 x 4 x 8. Attention 4 x (4 + 2 + 2) + 4 x 4, and 2 x 2 norm weights.

    Gated DeltaNet: 4 x (12 + 4 + 4) for the input matrices, 12 x 4 for the convolution, 4 x 4 for the
    output, and 2 + 2 + 2 vector weights. Norms: (2 x 2 + 1) x 4.
    """
    assert cost.part_params(SMALL) == {
        "table": 40,
        "mlp": 2 * 96,
        "attention": 48 + 4,
        "gated_delta_net": 144 + 6,
        "norm": 20,
    }
    assert cost.layer_matrix_params(SMALL) == 192 + 48 + 144
    assert cost.flops_per_token(SMALL) == 768
    assert cost.flops_per_logits_row(SMALL) == 80
    assert cost.call_flops(SMALL, new_tokens=5) == 5 * 768 + 80
    assert cost.call_weight_bytes(SMALL) == (40 + 192 + 52 + 150 + 20) * 2


def test_a_decode_step_does_one_flop_for_each_byte_that_it_reads() -> None:
    """2 FLOP for each matrix weight, and 2 bytes for each weight. The vectors add bytes and almost no work."""
    c = cost.TextConfig()
    assert cost.call_flops(c, new_tokens=1) / cost.call_weight_bytes(c) == pytest.approx(1.0, abs=1e-3)


def test_the_work_of_a_call_grows_with_its_tokens_and_its_bytes_do_not() -> None:
    """The second call has 100 times the tokens. Only the layer work grows, and the logits row stays one row."""
    c = cost.TextConfig()
    one, hundred = cost.call_flops(c, 1), cost.call_flops(c, 100)
    assert hundred - one == 99 * cost.flops_per_token(c)


def test_causal_pairs_match_the_hand_count() -> None:
    """A prefill of 3 tokens has 1 + 2 + 3 pairs. A decode step after 5 positions has 5 + 1 pairs."""
    assert cost.causal_pairs(3) == 6
    assert cost.causal_pairs(1, cached_tokens=5) == 6
    assert cost.attention_score_flops(SMALL, pairs=6) == 1 * 2 * 6 * (2 * 2 * 2)


def test_floors_and_balance_match_the_hand_values() -> None:
    """50 bytes at 10 bytes/s need 5 s. 200 FLOP at 100 FLOP/s need 2 s. The larger one is the floor."""
    assert cost.memory_floor_s(50, SLOW) == 5.0
    assert cost.compute_floor_s(200, SLOW) == 2.0
    assert SLOW.balance == 10.0
    # One token of SMALL: 848 FLOP need 8.48 s, and 908 bytes need 90.8 s. The read is the floor.
    assert cost.call_floor_s(SMALL, SLOW, new_tokens=1) == pytest.approx(90.8)
    # 20 tokens: 20 x 768 + 80 = 15,440 FLOP need 154.4 s. Now the work is the floor.
    assert cost.call_floor_s(SMALL, SLOW, new_tokens=20) == pytest.approx(154.4)
    # The two floors meet at (90.8 - 0.8) / 7.68 tokens.
    assert cost.balance_tokens(SMALL, SLOW) == pytest.approx(90.0 / 7.68)


def test_latency_and_throughput_match_the_hand_values() -> None:
    """10 ms to the first token and 63 more tokens at 5 ms each. 8 requests in a step of 4 ms."""
    assert cost.request_latency_s(0.010, 0.005, new_tokens=64) == pytest.approx(0.325)
    assert cost.throughput_tokens_per_s(batch=8, step_s=0.004) == pytest.approx(2000.0)


def test_state_of_one_request_matches_the_hand_count_and_the_bytes_that_vllm_holds() -> None:
    """SMALL: a recurrent state 2 x 2 x 2 in float32, and 3 inputs of width 4 + 4 + 4 in the convolution.

    Qwen3.5-2B: 16 x 128 x 128 x 4 bytes, and 6144 x 3 x 2 bytes. vLLM holds 1,085,440 bytes for each
    request in each Gated DeltaNet layer (measured in the KV cache note).
    """
    assert cost.linear_state_bytes(SMALL) == 8 * 4 + 12 * 3 * 2
    assert cost.kv_bytes_per_token(SMALL) == 2 * 1 * 1 * 2 * 2
    assert cost.decode_state_bytes(SMALL, context_tokens=5) == 2 * 1 * 104 + 5 * 8
    c = cost.TextConfig()
    assert cost.linear_state_bytes(c) == 1_085_440
    assert cost.kv_bytes_per_token(c) == 12_288


def test_step_floor_adds_the_state_of_each_request() -> None:
    """2 requests of SMALL with 5 tokens of context: 908 + 2 x 248 bytes need 140.4 s, and 2 x 848 FLOP need 16.96 s."""
    assert cost.step_floor_s(SMALL, SLOW, batch=2, context_tokens=5) == pytest.approx(140.4)
    assert cost.step_floor_s(SMALL, SLOW, batch=1, context_tokens=0) == pytest.approx((908 + 208) / 10)
