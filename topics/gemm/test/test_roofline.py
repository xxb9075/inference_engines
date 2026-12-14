"""The cost model of one matrix product against counts worked by hand."""

import pytest

from topics.gemm.src.roofline import Product, balance_rows, bound_s, compute_floor_s, memory_floor_s, regime
from topics.inference_basics.src.cost import Machine

N, K = 12288, 2048
MEASURED = Machine("RTX 4090", 168.4e12, 955e9, "the roofs of the note, measured with gpu_sweep.py")


def test_one_row_has_one_flop_per_weight_byte() -> None:
    p = Product(1, N, K)
    # 2 FLOP per weight and 2 bytes per weight: 12288 * 2048 * 2 = 50,331,648 for both counts.
    assert p.flops == 50_331_648
    assert p.weight_bytes == 50_331_648
    assert (p.input_bytes, p.output_bytes) == (4_096, 24_576)
    assert p.bytes == 50_360_320
    assert p.intensity == pytest.approx(0.99943, abs=1e-5)


def test_float32_halves_the_intensity() -> None:
    p = Product(1, N, K, bytes_per_number=4)
    assert p.bytes == 100_720_640
    assert p.intensity == pytest.approx(Product(1, N, K).intensity / 2)


def test_intensity_grows_with_the_rows_until_the_output_bytes_count() -> None:
    assert Product(16, N, K).intensity == pytest.approx(15.86, abs=0.01)
    # With many rows the output [rows, n] is the largest operand, and the intensity tends to k = 2048.
    assert Product(4096, N, K).intensity == pytest.approx(1228.8, abs=0.1)
    assert Product(10**6, N, K).intensity < K


def test_bounds_with_the_measured_roofs() -> None:
    one = Product(1, N, K)
    # 50,360,320 bytes / 955 GB/s = 52.73 us. The work of one row needs 0.30 us at 168.4 TFLOPS.
    assert memory_floor_s(one, MEASURED) == pytest.approx(52.73e-6, rel=1e-3)
    assert compute_floor_s(one, MEASURED) == pytest.approx(0.299e-6, rel=1e-2)
    assert bound_s(one, MEASURED) == memory_floor_s(one, MEASURED)
    many = Product(1024, N, K)
    # 2 * 1024 * 12288 * 2048 = 51,539,607,552 FLOP / 168.4 TFLOPS = 306.05 us.
    assert bound_s(many, MEASURED) == pytest.approx(306.05e-6, rel=1e-3)
    assert (regime(one, MEASURED), regime(many, MEASURED)) == ("memory", "compute")


def test_balance_rows_is_where_the_two_floors_cross() -> None:
    rows = balance_rows(N, K, 2, MEASURED)
    assert rows == pytest.approx(196.0, abs=0.5)
    below, above = Product(int(rows), N, K), Product(int(rows) + 1, N, K)
    assert compute_floor_s(below, MEASURED) < memory_floor_s(below, MEASURED)
    assert compute_floor_s(above, MEASURED) > memory_floor_s(above, MEASURED)


def test_no_balance_when_the_activations_alone_stay_left_of_the_ridge() -> None:
    # A weight [1, 1] on a ridge of 1 FLOP per byte: each row adds 4 bytes of activations and only 2 FLOP.
    slow = Machine("slow", 1e9, 1e9, "a machine with a ridge of 1 FLOP per byte")
    assert balance_rows(1, 1, 2, slow) == float("inf")
