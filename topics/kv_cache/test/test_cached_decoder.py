"""Compare the decoder with a KV cache against the baseline that computes every token again."""

import pytest
import torch

from topics.kv_cache.src import cached_decoder, decoder
from topics.kv_cache.src.cached_decoder import KVCache, forward_cached, kv_bytes_per_token
from topics.kv_cache.src.cost import (
    attention_scores_with_cache,
    attention_scores_without_cache,
    logits_without_history,
    token_passes_with_cache,
    token_passes_without_cache,
)
from topics.kv_cache.src.decoder import DecoderConfig, Work, forward_full, init_weights

PROMPT = torch.tensor([3, 1, 4, 1, 5])
N_NEW = 3
LAYOUTS = pytest.mark.parametrize("n_kv_heads", [4, 2, 1], ids=["MHA", "GQA", "MQA"])

# The two paths compute the same products for each token, but in batches of different size, so the
# library can add the terms in a different order. In float64 the difference stays far below 1e-9.
ATOL = 1e-9


@LAYOUTS
def test_cache_gives_the_logits_of_the_baseline(n_kv_heads: int) -> None:
    """The variant with the cache selects the same tokens from the same logits as the baseline."""
    config = DecoderConfig(n_kv_heads=n_kv_heads)
    weights = init_weights(config)
    plain = decoder.generate(weights, config, PROMPT, N_NEW)
    cached = cached_decoder.generate(weights, config, PROMPT, N_NEW)

    assert torch.equal(plain.tokens, cached.tokens)
    assert torch.allclose(plain.logits, cached.logits, rtol=0, atol=ATOL)


def test_a_new_token_does_not_change_the_old_positions() -> None:
    """The causal mask makes the cache valid: the output of a position ignores every later token."""
    config = DecoderConfig()
    weights = init_weights(config)
    tokens = torch.tensor([3, 1, 4, 1, 5, 9])
    without_last = forward_full(weights, config, tokens[:-1], Work())
    with_last = forward_full(weights, config, tokens, Work())

    assert torch.allclose(without_last, with_last[:-1], rtol=0, atol=ATOL)


def test_a_token_that_reads_no_old_position_gives_other_logits() -> None:
    """The cache is necessary: the last prompt token alone selects token 4, and the baseline selects token 5."""
    config = DecoderConfig()
    weights = init_weights(config)
    right = forward_full(weights, config, PROMPT, Work())[-1]
    alone = logits_without_history(weights, config, PROMPT)

    assert (right.argmax().item(), alone.argmax().item()) == (5, 4)
    assert (right - alone).abs().max().item() > 1.0


def test_work_counts_match_the_hand_count() -> None:
    """For P = 5 and N = 3 the note counts 18 against 7 token passes and 880 against 304 scores."""
    config = DecoderConfig()
    weights = init_weights(config)
    plain = decoder.generate(weights, config, PROMPT, N_NEW).work
    cached = cached_decoder.generate(weights, config, PROMPT, N_NEW).work

    assert (plain.token_passes, cached.token_passes) == (5 + 6 + 7, 5 + 1 + 1)
    assert plain.attention_scores == 2 * 4 * (25 + 36 + 49)
    assert cached.attention_scores == 2 * 4 * (25 + 6 + 7)
    assert plain.token_passes == token_passes_without_cache(5, 3)
    assert cached.token_passes == token_passes_with_cache(5, 3)
    assert plain.attention_scores == attention_scores_without_cache(5, 3, layers=2, heads=4)
    assert cached.attention_scores == attention_scores_with_cache(5, 3, layers=2, heads=4)


@LAYOUTS
def test_cache_size_matches_the_formula(n_kv_heads: int) -> None:
    """The cache holds `P + N - 1` positions of `2 * L * H_kv * d_h` numbers. The last new token is not in it."""
    config = DecoderConfig(n_kv_heads=n_kv_heads)
    result = cached_decoder.generate(init_weights(config), config, PROMPT, N_NEW)
    per_token = kv_bytes_per_token(config.n_layers, n_kv_heads, config.d_head, bytes_per_number=8)

    assert result.cache_bytes == (PROMPT.shape[0] + N_NEW - 1) * per_token


def test_prefill_in_pieces_fills_the_same_cache() -> None:
    """Prefill of 5 tokens as 2 + 2 + 1 gives the cache and the logits of one pass of 5 tokens."""
    config = DecoderConfig()
    weights = init_weights(config)
    whole, pieces = KVCache.empty(config), KVCache.empty(config)
    logits_whole = forward_cached(weights, config, PROMPT, whole, Work())
    logits_pieces = torch.cat([forward_cached(weights, config, PROMPT[s : s + 2], pieces, Work()) for s in (0, 2, 4)])

    assert whole.length == pieces.length == 5
    assert torch.allclose(whole.k, pieces.k, rtol=0, atol=ATOL)
    assert torch.allclose(whole.v, pieces.v, rtol=0, atol=ATOL)
    assert torch.allclose(logits_whole, logits_pieces, rtol=0, atol=ATOL)
