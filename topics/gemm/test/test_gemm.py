"""The orders of the matrix product against its definition, a value worked by hand, and the library."""

import torch

from topics.gemm.src.gemm import product_by_rows, product_mixed, product_naive, product_tiled

X = torch.tensor([[1.0, 2.0, 3.0, 4.0], [0.0, 1.0, 0.0, -1.0]])
W = torch.tensor([[1.0, 0.0, 1.0, 0.0], [0.5, 0.5, 0.5, 0.5], [-1.0, 2.0, 0.0, 1.0]])
Y_BY_HAND = torch.tensor([[4.0, 5.0, 7.0], [0.0, 0.0, 1.0]])
"""The example of the note: `y[0, 2] = 1 * -1 + 2 * 2 + 3 * 0 + 4 * 1 = 7`."""


def test_each_order_gives_the_value_worked_by_hand() -> None:
    # Exact: each product and each partial sum of the example is a small multiple of 0.5.
    for product in (product_naive, product_by_rows, product_tiled, product_mixed):
        assert torch.equal(product(X, W), Y_BY_HAND), product.__name__


def test_orders_agree_with_the_library_on_random_values() -> None:
    torch.manual_seed(0)
    x = torch.randn(5, 12, dtype=torch.float64)
    w = torch.randn(7, 12, dtype=torch.float64)
    reference = torch.nn.functional.linear(x, w)
    # The orders add the same 12 terms in different sequences, so the results differ by rounding only.
    # 1e-12 is far above 12 additions of float64 values near 1 (each within 2.2e-16 relative).
    assert torch.allclose(product_naive(x, w), reference, rtol=0, atol=1e-12)
    assert torch.allclose(product_by_rows(x, w), reference, rtol=0, atol=1e-12)
    for tile_n, tile_k in ((2, 2), (3, 5), (7, 12), (16, 16)):
        assert torch.allclose(product_tiled(x, w, tile_n, tile_k), reference, rtol=0, atol=1e-12)


def test_a_bfloat16_accumulator_stops_at_256() -> None:
    # bfloat16 has 8 significant bits, so 256 + 1 is not a bfloat16 value and rounds to 256.
    x = torch.ones(1, 2048, dtype=torch.bfloat16)
    w = torch.ones(1, 2048, dtype=torch.bfloat16)
    assert product_mixed(x, w, torch.bfloat16).item() == 256
    assert product_mixed(x, w, torch.float32).item() == 2048


def test_a_float32_accumulator_rounds_one_time() -> None:
    torch.manual_seed(0)
    # Integers up to 7: each product and each partial sum is an integer below 2^24, so float32 adds them exactly.
    x = torch.randint(-7, 8, (3, 64)).to(torch.bfloat16)
    w = torch.randint(-7, 8, (5, 64)).to(torch.bfloat16)
    exact = torch.nn.functional.linear(x.double(), w.double())
    assert torch.equal(product_mixed(x, w, torch.float32), exact.to(torch.bfloat16))
