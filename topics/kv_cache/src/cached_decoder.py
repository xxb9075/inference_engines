"""The decoder of `decoder.py` with a KV cache: each token goes through the layers one time.

The cache holds the keys and the values of every layer for the tokens that the model computed. A
forward call then needs only the new tokens. One function serves prefill (many new tokens) and decode
(one new token). Run the worked example of the note from the repository root:

    uv run python -m topics.kv_cache.src.cached_decoder
"""

from dataclasses import dataclass

import torch
from torch import Tensor

from topics.kv_cache.src.decoder import (
    DecoderConfig,
    Generation,
    Weights,
    Work,
    attend,
    embed,
    init_weights,
    mlp,
    project_qkv,
    rms_norm,
    unembed,
)


@dataclass
class KVCache:
    """The keys and the values of one sequence.

    Attributes:
        k: Keys `[L, H_kv, max_len, d_h]`. Only the first `length` positions along the third axis hold data.
        v: Values, with the same shape.
        length: Number of positions that the cache holds, `T`.
    """

    k: Tensor
    v: Tensor
    length: int = 0

    @classmethod
    def empty(cls, config: DecoderConfig) -> "KVCache":
        """Allocate the cache for the longest sequence of `config`."""
        shape = (config.n_layers, config.n_kv_heads, config.max_len, config.d_head)
        return cls(k=torch.zeros(shape, dtype=config.dtype), v=torch.zeros(shape, dtype=config.dtype))

    @property
    def used_bytes(self) -> int:
        """Bytes of the positions that hold data, counted from the tensors."""
        return self.k[:, :, : self.length].nbytes + self.v[:, :, : self.length].nbytes


def kv_bytes_per_token(n_layers: int, n_kv_heads: int, d_head: int, bytes_per_number: int) -> int:
    """Return the cache size of one token: a key and a value, per layer and per key-value head."""
    return 2 * n_layers * n_kv_heads * d_head * bytes_per_number


def forward_cached(weights: Weights, config: DecoderConfig, new_tokens: Tensor, cache: KVCache, work: Work) -> Tensor:
    """Compute the logits `[T_new, V]` of the new tokens only, and add their keys and values to the cache.

    The new tokens continue the sequence that the cache holds. Each layer writes the new keys and values
    first. The new queries then read all positions of the cache, the new ones included.
    """
    start, end = cache.length, cache.length + new_tokens.shape[0]
    work.token_passes += new_tokens.shape[0]
    x = embed(weights, new_tokens, first_position=start)
    for index, layer in enumerate(weights.layers):
        q, k, v = project_qkv(layer, rms_norm(x), config)
        cache.k[index, :, start:end] = k
        cache.v[index, :, start:end] = v
        mixed = attend(q, cache.k[index, :, :end], cache.v[index, :, :end], config, first_position=start, work=work)
        x = x + mixed @ layer.w_o
        x = x + mlp(layer, rms_norm(x))
    cache.length = end
    return unembed(weights, x)


def generate(
    weights: Weights, config: DecoderConfig, prompt: Tensor, n_new: int, prefill_chunk: int | None = None
) -> Generation:
    """Generate `n_new` tokens with greedy sampling and a KV cache.

    Args:
        weights: The weights of the decoder.
        config: The shape of the decoder.
        prompt: The prompt tokens `[P]`.
        n_new: Number of new tokens, `N`.
        prefill_chunk: When set, prefill gives the prompt to the model in pieces of this many tokens.

    Returns:
        The tokens, the logits row of each new token, the work counters, and the bytes of the cache.
    """
    work = Work()
    cache = KVCache.empty(config)
    chunk = prefill_chunk or prompt.shape[0]
    last = prompt.new_empty(0)
    for start in range(0, prompt.shape[0], chunk):
        last = forward_cached(weights, config, prompt[start : start + chunk], cache, work)[-1]
    tokens = prompt.clone()
    rows = []
    for step in range(n_new):
        if step > 0:
            last = forward_cached(weights, config, tokens[-1:], cache, work)[-1]
        rows.append(last)
        tokens = torch.cat([tokens, last.argmax().unsqueeze(0)])
    return Generation(tokens=tokens, logits=torch.stack(rows), work=work, cache_bytes=cache.used_bytes)


def main() -> None:
    """Print the worked example of the note: 5 prompt tokens, 3 new tokens, with the cache."""
    config = DecoderConfig()
    prompt = torch.tensor([3, 1, 4, 1, 5])
    result = generate(init_weights(config), config, prompt, n_new=3)
    print("tokens:", result.tokens.tolist())
    print("token passes:", result.work.token_passes)
    print("attention scores:", result.work.attention_scores)
    print("cache bytes:", result.cache_bytes)


if __name__ == "__main__":
    main()
