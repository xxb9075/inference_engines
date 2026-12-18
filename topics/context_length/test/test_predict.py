"""Tests of the prediction of `predict.py`, against values worked by hand in the note."""

from topics.attention.src.cost import RTX_4090_MEASURED
from topics.context_length.src.predict import blocks_per_request, predict
from topics.inference_basics.src.cost import TextConfig


def test_blocks_by_hand() -> None:
    # 1,024 + 256 = 1,280 positions: 3 attention blocks of 576, and 9 state blocks.
    assert blocks_per_request(1024) == 12
    # 260,096 + 256 = 260,352 = 452 x 576 exactly.
    assert blocks_per_request(260_096) == 461


def test_capacity_at_the_two_ends() -> None:
    c = TextConfig()
    short = predict(1024, 1024, 60.0, 4.6, c, RTX_4090_MEASURED)
    long = predict(260_096, 1024, 60.0, 4.6, c, RTX_4090_MEASURED)
    # 2,299 usable blocks: 2,299 // 12 = 191, and 2,299 // 461 = 4.
    assert (short.fit, long.fit) == (191, 4)
    assert short.ttft_ms == 60.0 and short.tpot_ms == 4.6


def test_tpot_adds_the_read_of_the_extra_keys_and_values() -> None:
    c = TextConfig()
    long = predict(260_096, 1024, 60.0, 4.6, c, RTX_4090_MEASURED)
    # 259,072 extra tokens x 12,288 bytes / 955 GB/s = 3.3335 ms, a second path to the same number.
    assert abs((long.tpot_ms - 4.6) - 259_072 * 12_288 / 955e9 * 1e3) < 1e-9
