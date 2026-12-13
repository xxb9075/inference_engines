"""A small decoder-only transformer in plain tensor operations: the baseline without a KV cache.

The baseline computes every token of the sequence again for each new token. `cached_decoder.py` is the
variant with a KV cache. Both have the same `generate` interface, so a test can compare them. Run the
worked example of the note from the repository root:

    uv run python -m topics.kv_cache.src.decoder
"""

from dataclasses import dataclass, field

import torch
from torch import Tensor


@dataclass(frozen=True)
class DecoderConfig:
    """The shape of the decoder.

    Attributes:
        vocab_size: Number of token ids, `V`.
        d_model: Width of the hidden state, `d`.
        n_layers: Number of layers, `L`.
        n_heads: Number of query heads, `H`.
        n_kv_heads: Number of key and value heads, `H_kv`. `H` gives MHA, 1 gives MQA, a value
            between them that divides `H` gives GQA.
        max_len: Longest sequence, the size of the position table.
        dtype: Data type of the weights and of the cache.
    """

    vocab_size: int = 16
    d_model: int = 8
    n_layers: int = 2
    n_heads: int = 4
    n_kv_heads: int = 2
    max_len: int = 64
    dtype: torch.dtype = torch.float64

    def __post_init__(self) -> None:
        """Check that the head counts divide the widths that they split."""
        if self.d_model % self.n_heads:
            raise ValueError("n_heads must divide d_model")
        if self.n_heads % self.n_kv_heads:
            raise ValueError("n_kv_heads must divide n_heads")

    @property
    def d_head(self) -> int:
        """Width of one head, `d_h = d / H`."""
        return self.d_model // self.n_heads


@dataclass
class LayerWeights:
    """The matrices of one layer. A row vector multiplies each matrix from the left."""

    w_q: Tensor  # [d, H * d_h]
    w_k: Tensor  # [d, H_kv * d_h]
    w_v: Tensor  # [d, H_kv * d_h]
    w_o: Tensor  # [H * d_h, d]
    w_up: Tensor  # [d, 4 * d]
    w_down: Tensor  # [4 * d, d]


@dataclass
class Weights:
    """All weights of the decoder. The output matrix is the token table (tied weights)."""

    tok_emb: Tensor  # [V, d]
    pos_emb: Tensor  # [max_len, d]
    layers: list[LayerWeights]


@dataclass
class Work:
    """Counters of the work of one generation.

    Attributes:
        token_passes: Tokens that went through the layer stack, summed over the forward calls.
        attention_scores: Entries of the score matrices, summed over the layers and the query heads.
    """

    token_passes: int = 0
    attention_scores: int = 0


@dataclass
class Generation:
    """The result of `generate`.

    Attributes:
        tokens: The prompt and the new tokens, `[P + N]`.
        logits: The logits row that selected each new token, `[N, V]`.
        work: The counters of the run.
        cache_bytes: Bytes that the run kept from one forward call to the next. The baseline keeps none.
    """

    tokens: Tensor
    logits: Tensor
    work: Work = field(default_factory=Work)
    cache_bytes: int = 0


def init_weights(config: DecoderConfig, seed: int = 0) -> Weights:
    """Make random weights. The scale keeps the logits of a small model apart, so argmax is stable."""
    gen = torch.Generator().manual_seed(seed)
    d, d_h = config.d_model, config.d_head

    def rand(*shape: int) -> Tensor:
        return torch.randn(*shape, generator=gen, dtype=torch.float64).mul(shape[0] ** -0.5).to(config.dtype)

    layers = [
        LayerWeights(
            w_q=rand(d, config.n_heads * d_h),
            w_k=rand(d, config.n_kv_heads * d_h),
            w_v=rand(d, config.n_kv_heads * d_h),
            w_o=rand(config.n_heads * d_h, d),
            w_up=rand(d, 4 * d),
            w_down=rand(4 * d, d),
        )
        for _ in range(config.n_layers)
    ]
    tok_emb = torch.randn(config.vocab_size, d, generator=gen, dtype=torch.float64).to(config.dtype)
    pos_emb = torch.randn(config.max_len, d, generator=gen, dtype=torch.float64).to(config.dtype)
    return Weights(tok_emb=tok_emb, pos_emb=pos_emb, layers=layers)


def rms_norm(x: Tensor) -> Tensor:
    """Divide each row of `x` by its root mean square, along `d`."""
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6)


def embed(weights: Weights, tokens: Tensor, first_position: int) -> Tensor:
    """Return the input rows `[T, d]` of `tokens`, which start at the position `first_position`."""
    positions = torch.arange(first_position, first_position + tokens.shape[0])
    return weights.tok_emb[tokens] + weights.pos_emb[positions]


def project_qkv(layer: LayerWeights, x: Tensor, config: DecoderConfig) -> tuple[Tensor, Tensor, Tensor]:
    """Project the rows `x` `[T, d]` to queries `[H, T, d_h]` and to keys and values `[H_kv, T, d_h]`."""
    t, d_h = x.shape[0], config.d_head
    q = (x @ layer.w_q).view(t, config.n_heads, d_h).transpose(0, 1)
    k = (x @ layer.w_k).view(t, config.n_kv_heads, d_h).transpose(0, 1)
    v = (x @ layer.w_v).view(t, config.n_kv_heads, d_h).transpose(0, 1)
    return q, k, v


def attend(q: Tensor, k: Tensor, v: Tensor, config: DecoderConfig, first_position: int, work: Work) -> Tensor:
    """Causal attention of `T_q` queries over `T_k` keys and values.

    Args:
        q: Queries `[H, T_q, d_h]`. Row `i` is the token at the position `first_position + i`.
        k: Keys `[H_kv, T_k, d_h]` of the positions `0` to `T_k - 1`.
        v: Values `[H_kv, T_k, d_h]` of the same positions.
        config: The shape of the decoder.
        first_position: The position of the first query row.
        work: The counter that gets the entries of the score matrices.

    Returns:
        The mixed values `[T_q, H * d_h]`.
    """
    group = config.n_heads // config.n_kv_heads
    # Each key head serves `group` query heads: [H_kv, T_k, d_h] -> [H, T_k, d_h].
    k = k.repeat_interleave(group, dim=0)
    v = v.repeat_interleave(group, dim=0)
    scores = q @ k.transpose(-1, -2) / config.d_head**0.5  # [H, T_q, T_k]
    work.attention_scores += scores.numel()
    query_positions = torch.arange(first_position, first_position + q.shape[1]).unsqueeze(1)
    key_positions = torch.arange(k.shape[1]).unsqueeze(0)
    scores = scores.masked_fill(key_positions > query_positions, float("-inf"))
    mixed = torch.softmax(scores, dim=-1) @ v  # [H, T_q, d_h]
    return mixed.transpose(0, 1).reshape(q.shape[1], -1)


def mlp(layer: LayerWeights, x: Tensor) -> Tensor:
    """The feed-forward block of one layer, row by row."""
    return torch.relu(x @ layer.w_up) @ layer.w_down


def unembed(weights: Weights, x: Tensor) -> Tensor:
    """Turn hidden rows `[T, d]` into logits `[T, V]`."""
    return rms_norm(x) @ weights.tok_emb.T


def forward_full(weights: Weights, config: DecoderConfig, tokens: Tensor, work: Work) -> Tensor:
    """Compute the logits `[T, V]` of all `T` tokens from nothing. This is the baseline."""
    work.token_passes += tokens.shape[0]
    x = embed(weights, tokens, first_position=0)
    for layer in weights.layers:
        q, k, v = project_qkv(layer, rms_norm(x), config)
        x = x + attend(q, k, v, config, first_position=0, work=work) @ layer.w_o
        x = x + mlp(layer, rms_norm(x))
    return unembed(weights, x)


def generate(weights: Weights, config: DecoderConfig, prompt: Tensor, n_new: int) -> Generation:
    """Generate `n_new` tokens with greedy sampling. Each step computes the whole sequence again."""
    work = Work()
    tokens = prompt.clone()
    rows = []
    for _ in range(n_new):
        last = forward_full(weights, config, tokens, work)[-1]
        rows.append(last)
        tokens = torch.cat([tokens, last.argmax().unsqueeze(0)])
    return Generation(tokens=tokens, logits=torch.stack(rows), work=work)


def main() -> None:
    """Print the worked example of the note: 5 prompt tokens, 3 new tokens, no cache."""
    config = DecoderConfig()
    prompt = torch.tensor([3, 1, 4, 1, 5])
    result = generate(init_weights(config), config, prompt, n_new=3)
    print("tokens:", result.tokens.tolist())
    print("token passes:", result.work.token_passes)
    print("attention scores:", result.work.attention_scores)


if __name__ == "__main__":
    main()
