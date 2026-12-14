"""Check the list of matrices that `roofs.py` times against the counts of `cost.py`. No GPU is needed."""

from collections import Counter

from topics.inference_basics.src import cost
from topics.inference_basics.src.roofs import call_matrices


def test_stacked_matrices_hold_the_same_weights_as_the_config_formulas() -> None:
    """vLLM stacks matrices, so the count of products changes. The weights stay the same, except the convolution."""
    c = cost.TextConfig()
    matrices = call_matrices(c)
    conv = c.linear_attention_layers * 6144 * c.linear_conv_kernel_dim
    assert sum(m.n * m.k for m in matrices) == cost.layer_matrix_params(c) - conv + cost.table_params(c)


def test_the_layer_order_and_the_vllm_shapes_match_the_probe() -> None:
    """Layers 3, 7, ..., 23 have full attention. The shapes are the shapes that `probe_decoder_step.py` printed."""
    c = cost.TextConfig()
    matrices = call_matrices(c)
    counts = Counter(m.name for m in matrices)
    assert counts == {
        "in_proj_qkvz": 18,
        "in_proj_ba": 18,
        "out_proj": 18,
        "qkv_proj": 6,
        "o_proj": 6,
        "gate_up_proj": 24,
        "down_proj": 24,
        "lm_head": 1,
    }
    shapes = {m.name: (m.n, m.k) for m in matrices}
    assert shapes["in_proj_qkvz"] == (8192, 2048)
    assert shapes["in_proj_ba"] == (32, 2048)
    assert shapes["qkv_proj"] == (5120, 2048)
    assert shapes["gate_up_proj"] == (12288, 2048)
    assert shapes["lm_head"] == (248320, 2048)
    assert [m.name for m in matrices[:4]] == ["in_proj_qkvz", "in_proj_ba", "out_proj", "gate_up_proj"]
    assert [m.name for m in matrices[15:19]] == ["qkv_proj", "o_proj", "gate_up_proj", "down_proj"]
