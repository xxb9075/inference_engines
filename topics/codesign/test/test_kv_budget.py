"""The KV cache bytes of a mixed attention stack against values worked by hand and against the blocks of vLLM."""

import json
from pathlib import Path

import pytest

from topics.codesign.src.kv_budget import GIB, MIB, kv_bytes, load_layout

DATA = Path(__file__).parent / "data"
ERGO = load_layout("ergo")
GPT_OSS = load_layout("gpt_oss_20b")
MILLION = 1_048_576


def test_layout_of_ergo() -> None:
    # A period of 4: layers 3, 7, ..., 63 are global, 16 of 64.
    assert (ERGO.sliding_layers, ERGO.global_layers) == (48, 16)
    assert [layer for layer, sliding in enumerate(ERGO.is_sliding) if not sliding][:3] == [3, 7, 11]
    assert not ERGO.is_sliding[63]


def test_row_bytes_of_ergo() -> None:
    # A key and a value, 8 key-value heads, 128 numbers per head.
    assert ERGO.row_bytes(1) == 2 * 8 * 128 == 2_048
    assert ERGO.row_bytes(2) == 4_096


def test_one_million_tokens_of_ergo() -> None:
    dense = kv_bytes(ERGO, MILLION, 1, windowed=False)
    mixed = kv_bytes(ERGO, MILLION, 1)
    # 64 layers x 2,048 bytes = 128 KiB per token, so 2^20 tokens need 128 GiB.
    assert dense.total == 128 * GIB
    # 16 global layers need a quarter. The 48 sliding layers keep 512 rows of 2,048 bytes each.
    assert mixed.global_bytes == 32 * GIB
    assert mixed.sliding_bytes == 48 * 512 * 2_048 == 48 * MIB
    assert dense.total / mixed.total == pytest.approx(3.994, abs=0.001)


def test_sliding_layers_in_bf16() -> None:
    # The setting of the vLLM recipe on a GPU: FP8 in the global layers, BF16 in the sliding layers.
    assert kv_bytes(ERGO, MILLION, 1, 2).sliding_bytes == 96 * MIB


def test_context_below_the_window() -> None:
    # Before the window is full, a sliding layer holds each token, as a global layer does.
    assert kv_bytes(ERGO, 256, 1).sliding_bytes == 48 * 256 * 2_048


def test_layout_of_gpt_oss() -> None:
    assert (GPT_OSS.sliding_layers, GPT_OSS.global_layers, GPT_OSS.window) == (12, 12, 128)
    assert GPT_OSS.is_sliding[0] and not GPT_OSS.is_sliding[1]
    assert GPT_OSS.row_bytes(2) == 2 * 8 * 64 * 2 == 2_048


def test_formula_against_the_blocks_of_vllm() -> None:
    """The second path: the blocks that vLLM held for one request of gpt-oss-20b (`probe_swa_blocks.py`)."""
    run = json.loads((DATA / "gpt_oss_20b_blocks_hybrid.json").read_text())
    sliding, full = run["groups"]
    assert (sliding["manager"], full["manager"]) == ("SlidingWindowManager", "FullAttentionManager")
    # One block of a group: 12 layers x 64 tokens x 2,048 bytes.
    page = 12 * 64 * GPT_OSS.row_bytes(2)
    assert sliding["page_size_bytes"] == full["page_size_bytes"] == page
    for row in run["rows"]:
        expected = kv_bytes(GPT_OSS, row["context"], 2)
        # Each context of the run is a multiple of the block, so the global part is exact.
        assert row["bytes_last"][1] == expected.global_bytes
        # vLLM frees whole blocks, and the window can start inside a block: at most 2 blocks more than the formula.
        assert expected.sliding_bytes <= row["bytes_last"][0] <= expected.sliding_bytes + 2 * page


def test_without_the_hybrid_manager_each_layer_keeps_each_token() -> None:
    run = json.loads((DATA / "gpt_oss_20b_blocks_full.json").read_text())
    assert [group["manager"] for group in run["groups"]] == ["FullAttentionManager"]
    for row in run["rows"]:
        assert row["bytes_last"][0] == kv_bytes(GPT_OSS, row["context"], 2, windowed=False).total
