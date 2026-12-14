"""The arithmetic on the published numbers of Trainium3 against values worked by hand."""

import pytest

from topics.codesign.src.kv_budget import GIB, MIB, load_layout
from topics.codesign.src.trainium3 import PARTITIONS, hbm_fraction, kernel_checks, read_seconds, tiling

MILLION = 1_048_576


def test_tiling_of_the_kernel() -> None:
    tile = tiling()
    # A block has as many tokens as a head has numbers. 4 blocks of 32 partitions fill the 128 partitions.
    assert (tile.block_tokens, tile.fold_tokens, tile.chunk_tokens) == (128, 512, 2_048)
    assert PARTITIONS == 4 * 32
    # 128 tokens x 128 numbers x 1 byte of data, stored as [32, 160] numbers of 4 bytes with the scales.
    assert tile.block_data_bytes == 16_384
    assert tile.block_bytes == 32 * 160 * 4 == 20_480
    # One partition of one block holds 160 x 4 bytes. A chunk brings 4 folds to each partition.
    assert (tile.row_bytes, tile.chunk_partition_bytes) == (640, 2_560)


def test_ergo_meets_each_condition() -> None:
    checks = kernel_checks(load_layout("ergo"), draft_tokens=8, max_context=MILLION)
    assert [check.ok for check in checks] == [True, True, True, True]


def test_gpt_oss_fails_on_the_head_dimension() -> None:
    checks = {check.name: check for check in kernel_checks(load_layout("gpt_oss_20b"), 1, 131_072)}
    assert checks["head dimension"].actual == 64
    assert not checks["head dimension"].ok
    assert checks["query heads"].ok


def test_memory_of_one_request() -> None:
    # 128 GiB of 144 GiB, against 32 GiB + 48 MiB.
    assert hbm_fraction(128 * GIB) == pytest.approx(0.889, abs=0.001)
    assert hbm_fraction(32 * GIB + 48 * MIB) == pytest.approx(0.223, abs=0.001)


def test_time_of_one_read() -> None:
    # Bytes divided by 4.7e12 bytes per second.
    assert read_seconds(128 * GIB) == pytest.approx(29.24e-3, rel=1e-3)
    assert read_seconds(32 * GIB + 48 * MIB) == pytest.approx(7.32e-3, rel=1e-3)
