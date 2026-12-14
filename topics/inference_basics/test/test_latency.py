"""Check the parts of the latency client and of the comparison that need no server, with values worked by hand."""

import pytest

from topics.inference_basics.src.compare import effective_rate, slopes
from topics.inference_basics.src.latency import WORDS, make_prompt, parse_sse_line, summarize


def test_summarize_matches_the_hand_values() -> None:
    """Sent at 10.0 s. Text at 10.2, 10.3, 10.4, and 10.5 s. The server counts 4 new tokens."""
    timing = summarize(sent=10.0, text_times=[10.2, 10.3, 10.4, 10.5], prompt_tokens=7, new_tokens=4)
    assert timing.ttft == pytest.approx(0.2)
    assert timing.tpot == pytest.approx(0.1)
    assert timing.total == pytest.approx(0.5)
    assert (timing.prompt_tokens, timing.new_tokens, timing.chunks) == (7, 4, 4)


def test_tpot_counts_tokens_and_not_chunks() -> None:
    """A server can put two tokens into one chunk. 5 tokens in 3 chunks still have 4 gaps."""
    timing = summarize(sent=0.0, text_times=[1.0, 1.4, 1.8], prompt_tokens=1, new_tokens=5)
    assert timing.tpot == pytest.approx(0.2)
    assert timing.chunks == 3


def test_one_token_has_no_tpot() -> None:
    """A reply of one token has a first token and no gap."""
    assert summarize(sent=0.0, text_times=[0.5], prompt_tokens=1, new_tokens=1).tpot == 0.0


def test_parse_sse_line_reads_only_the_data_lines() -> None:
    """A stream has data lines with JSON, empty lines, and one end marker."""
    assert parse_sse_line(b'data: {"choices": [{"text": "A"}]}\n') == {"choices": [{"text": "A"}]}
    assert parse_sse_line(b"\n") is None
    assert parse_sse_line(b"data: [DONE]\n") is None


def test_a_prompt_repeats_for_one_seed_and_has_the_asked_length() -> None:
    """The client must be able to send the same prompt again, and each word is one token."""
    prompt = make_prompt(words=64, seed=3)
    assert prompt == make_prompt(words=64, seed=3)
    assert len(prompt.split()) == 64
    assert set(prompt.split()) <= set(WORDS)
    assert prompt != make_prompt(words=64, seed=4)


def test_a_long_prompt_does_not_start_with_the_short_prompt_of_the_same_seed() -> None:
    """A shared start is a prefix that a server can take from its cache. Then it does not compute the prompt."""
    short, long = make_prompt(words=576, seed=0), make_prompt(words=1152, seed=0)
    assert not long.startswith(short)
    assert long.split()[:16] != short.split()[:16]


def test_slopes_match_the_hand_values() -> None:
    """From 10 ms at 100 tokens to 30 ms at 1100 tokens: 20 microseconds per token."""
    assert slopes([100, 1100, 2100], [0.010, 0.030, 0.070]) == [None, pytest.approx(20e-6), pytest.approx(40e-6)]
    assert effective_rate(flops_per_unit=2e9, seconds_per_unit=20e-6) == pytest.approx(1e14)
