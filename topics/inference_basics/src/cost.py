"""The cost formulas of the inference basics note: the parameters, the work, and the two time floors of one model call.

The module has no model file and no engine in it. It counts the parameters of a decoder from the numbers of
its config, and it turns the counts into the work of one call and into two lower bounds of its time. Run from
the repository root:

    uv run python -m topics.inference_basics.src.cost
"""

from dataclasses import dataclass

FLOPS_PER_WEIGHT = 2
"""A matrix product does one multiplication and one addition for each weight and each input row."""


@dataclass(frozen=True)
class TextConfig:
    """The numbers of a hybrid decoder that set its parameter counts. The names follow `config.json`.

    The defaults are `text_config` of `Qwen/Qwen3.5-2B` at the revision of `models/catalog.toml`.
    """

    vocab_size: int = 248320
    hidden_size: int = 2048
    intermediate_size: int = 6144
    num_hidden_layers: int = 24
    full_attention_layers: int = 6
    num_attention_heads: int = 8
    num_key_value_heads: int = 2
    head_dim: int = 256
    attn_output_gate: bool = True
    linear_num_heads: int = 16
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_conv_kernel_dim: int = 4
    bytes_per_weight: int = 2
    bytes_per_state_number: int = 4
    """`mamba_ssm_dtype` of the config is `float32`: the recurrent state of a Gated DeltaNet layer has 4 bytes per number."""

    @property
    def linear_attention_layers(self) -> int:
        """The layers that are not full attention."""
        return self.num_hidden_layers - self.full_attention_layers


@dataclass(frozen=True)
class Machine:
    """The two rates of a device that bound the time of a model call."""

    name: str
    flops_per_second: float
    bytes_per_second: float
    source: str

    @property
    def balance(self) -> float:
        """The work per byte, in FLOP per byte, at which the two bounds are equal."""
        return self.flops_per_second / self.bytes_per_second


RTX_4090_DATASHEET = Machine(
    name="RTX 4090",
    flops_per_second=82.6e12,
    bytes_per_second=1008e9,
    source="datasheet values, FP32 without the tensor cores, not measured on this machine",
)


def table_params(c: TextConfig) -> int:
    """The token table: one row of `hidden_size` numbers for each token of the vocabulary."""
    return c.vocab_size * c.hidden_size


def mlp_params(c: TextConfig) -> int:
    """The MLP of one layer: the gate and the up matrix `[d_ff, d]`, and the down matrix `[d, d_ff]`."""
    return 3 * c.hidden_size * c.intermediate_size


def attention_matrix_params(c: TextConfig) -> int:
    """The four matrices of one full-attention layer: query (with the output gate), key, value, output."""
    query_width = c.num_attention_heads * c.head_dim * (2 if c.attn_output_gate else 1)
    kv_width = c.num_key_value_heads * c.head_dim
    out_width = c.num_attention_heads * c.head_dim
    return c.hidden_size * (query_width + 2 * kv_width) + out_width * c.hidden_size


def attention_vector_params(c: TextConfig) -> int:
    """The norm of the queries and the norm of the keys of one full-attention layer."""
    return 2 * c.head_dim


def gated_delta_net_matrix_params(c: TextConfig) -> int:
    """The matrices of one Gated DeltaNet layer: query, key, value, output gate, the two head gates, the convolution, output."""
    key_width = c.linear_num_heads * c.linear_key_head_dim
    value_width = c.linear_num_heads * c.linear_value_head_dim
    qkv_width = 2 * key_width + value_width
    in_proj = c.hidden_size * (qkv_width + value_width + 2 * c.linear_num_heads)
    conv = qkv_width * c.linear_conv_kernel_dim
    out_proj = value_width * c.hidden_size
    return in_proj + conv + out_proj


def gated_delta_net_vector_params(c: TextConfig) -> int:
    """The decay and its bias of each head, and the norm of one value head."""
    return 2 * c.linear_num_heads + c.linear_value_head_dim


def norm_params(c: TextConfig) -> int:
    """Two norms in each layer and one after the last layer, each with `hidden_size` weights."""
    return (2 * c.num_hidden_layers + 1) * c.hidden_size


def part_params(c: TextConfig) -> dict[str, int]:
    """The parameters of the language model by part. The keys are the part names of `census.py`."""
    return {
        "table": table_params(c),
        "mlp": c.num_hidden_layers * mlp_params(c),
        "attention": c.full_attention_layers * (attention_matrix_params(c) + attention_vector_params(c)),
        "gated_delta_net": c.linear_attention_layers
        * (gated_delta_net_matrix_params(c) + gated_delta_net_vector_params(c)),
        "norm": norm_params(c),
    }


def layer_matrix_params(c: TextConfig) -> int:
    """The matrix weights of all layers: the weights that each token of a call meets one time."""
    return (
        c.num_hidden_layers * mlp_params(c)
        + c.full_attention_layers * attention_matrix_params(c)
        + c.linear_attention_layers * gated_delta_net_matrix_params(c)
    )


def flops_per_token(c: TextConfig) -> int:
    """`F_tok`: the work to move one token through all layers, 2 FLOP for each matrix weight."""
    return FLOPS_PER_WEIGHT * layer_matrix_params(c)


def flops_per_logits_row(c: TextConfig) -> int:
    """`F_head`: the work to turn one hidden state into the logits of the whole vocabulary."""
    return FLOPS_PER_WEIGHT * table_params(c)


def causal_pairs(new_tokens: int, cached_tokens: int = 0) -> int:
    """The (query, key) pairs of one call: each new token reads the cached positions, the earlier new tokens, and itself."""
    return new_tokens * cached_tokens + new_tokens * (new_tokens + 1) // 2


def attention_score_flops(c: TextConfig, pairs: int) -> int:
    """The work of the scores and of the weighted sums in the full-attention layers.

    One pair costs a product of `head_dim` numbers for the score and one more for the weighted sum, in
    each query head.
    """
    per_pair = 2 * FLOPS_PER_WEIGHT * c.head_dim
    return c.full_attention_layers * c.num_attention_heads * pairs * per_pair


def linear_state_bytes(c: TextConfig) -> int:
    """The state of one Gated DeltaNet layer for one request: the recurrent state, and the last inputs of the convolution."""
    key_width = c.linear_num_heads * c.linear_key_head_dim
    value_width = c.linear_num_heads * c.linear_value_head_dim
    recurrent = c.linear_num_heads * c.linear_key_head_dim * c.linear_value_head_dim * c.bytes_per_state_number
    conv = (2 * key_width + value_width) * (c.linear_conv_kernel_dim - 1) * c.bytes_per_weight
    return recurrent + conv


def kv_bytes_per_token(c: TextConfig) -> int:
    """The key and the value of one token in all full-attention layers."""
    return 2 * c.full_attention_layers * c.num_key_value_heads * c.head_dim * c.bytes_per_weight


def decode_state_bytes(c: TextConfig, context_tokens: int) -> int:
    """The bytes of state that one decode step moves for one request, in addition to the weights.

    The step reads and writes each Gated DeltaNet state one time, and it reads the keys and the values of
    `context_tokens` positions. The write of the key and the value of the new token is left out.
    """
    return 2 * c.linear_attention_layers * linear_state_bytes(c) + context_tokens * kv_bytes_per_token(c)


def call_flops(c: TextConfig, new_tokens: int, logits_rows: int = 1) -> int:
    """`F`: the matrix work of one call with `new_tokens` tokens and `logits_rows` rows of logits."""
    return new_tokens * flops_per_token(c) + logits_rows * flops_per_logits_row(c)


def call_weight_bytes(c: TextConfig) -> int:
    """`W_step`: the bytes of the language model. One call reads each of them one time, for any token count."""
    return sum(part_params(c).values()) * c.bytes_per_weight


def memory_floor_s(weight_bytes: int, machine: Machine) -> float:
    """`t_mem`: a call cannot end before the device has read each weight one time."""
    return weight_bytes / machine.bytes_per_second


def compute_floor_s(flops: int, machine: Machine) -> float:
    """`t_cmp`: a call cannot end before the device has done its work at the peak rate."""
    return flops / machine.flops_per_second


def call_floor_s(c: TextConfig, machine: Machine, new_tokens: int, weight_bytes: int | None = None) -> float:
    """The larger of the two floors for one call with `new_tokens` tokens of one request."""
    read = call_weight_bytes(c) if weight_bytes is None else weight_bytes
    return max(memory_floor_s(read, machine), compute_floor_s(call_flops(c, new_tokens), machine))


def step_floor_s(c: TextConfig, machine: Machine, batch: int, context_tokens: int) -> float:
    """The floor of one decode step for `batch` requests: the weights one time, and the state of each request."""
    read = call_weight_bytes(c) + batch * decode_state_bytes(c, context_tokens)
    return max(memory_floor_s(read, machine), compute_floor_s(batch * call_flops(c, 1), machine))


def balance_tokens(c: TextConfig, machine: Machine, weight_bytes: int | None = None) -> float:
    """`T*`: the token count of one call at which the compute floor reaches the memory floor."""
    read = call_weight_bytes(c) if weight_bytes is None else weight_bytes
    head = compute_floor_s(flops_per_logits_row(c), machine)
    per_token = compute_floor_s(flops_per_token(c), machine)
    return (memory_floor_s(read, machine) - head) / per_token


def request_latency_s(ttft_s: float, tpot_s: float, new_tokens: int) -> float:
    """The time of a whole reply: the first token, then `new_tokens - 1` more tokens."""
    return ttft_s + (new_tokens - 1) * tpot_s


def throughput_tokens_per_s(batch: int, step_s: float) -> float:
    """`X`: each step gives one token to each of the `batch` requests."""
    return batch / step_s


def main() -> None:
    """Print the counts and the floors of Qwen3.5-2B on the datasheet rates of the RTX 4090."""
    c = TextConfig()
    machine = RTX_4090_DATASHEET
    print("parameters by part, from the config:")
    for part, params in part_params(c).items():
        print(f"  {part:16s} {params:>14,}")
    print(f"  {'language model':16s} {sum(part_params(c).values()):>14,}")
    print(f"layer matrix weights      {layer_matrix_params(c):>14,}")
    print(f"F_tok   FLOP per token    {flops_per_token(c):>14,}")
    print(f"F_head  FLOP per logits   {flops_per_logits_row(c):>14,}")
    print(f"W_step  bytes per call    {call_weight_bytes(c):>14,}")
    decode = call_flops(c, 1)
    print(f"decode step: {decode:,} FLOP, {decode / call_weight_bytes(c):.3f} FLOP per byte")
    print(f"machine: {machine.name}, {machine.source}")
    print(f"  balance {machine.balance:.1f} FLOP per byte")
    print(f"  t_mem {memory_floor_s(call_weight_bytes(c), machine) * 1e3:.3f} ms")
    print(f"  estimate for one more token {compute_floor_s(flops_per_token(c), machine) * 1e6:.2f} us")
    print(f"  T* {balance_tokens(c, machine):.1f} tokens")
    state = linear_state_bytes(c)
    print(
        f"state of one request: {state:,} bytes per Gated DeltaNet layer, {kv_bytes_per_token(c):,} bytes of keys and values per token"
    )
    for context in (32, 1024, 8192):
        moved = decode_state_bytes(c, context)
        print(
            f"  decode step, {context:5d} tokens of context: {moved:>12,} bytes of state per request, "
            f"{memory_floor_s(moved, machine) * 1e6:.1f} us"
        )
    print("decode step floor with the weights and the state of B requests, 32 tokens of context:")
    for batch in (1, 2, 8, 81, 128):
        floor = step_floor_s(c, machine, batch, 32)
        print(
            f"  B = {batch:3d}: {floor * 1e3:6.3f} ms, {throughput_tokens_per_s(batch, floor):8,.0f} tokens per second"
        )
    print("the larger of t_mem and the work at the rate of the machine, by the token count of one call:")
    for tokens in (1, 26, 64, 256, 1024, 2048, 4096, 8192):
        attn = attention_score_flops(c, causal_pairs(tokens))
        print(
            f"  {tokens:5d} tokens: {call_floor_s(c, machine, tokens) * 1e3:8.2f} ms, "
            f"attention scores add {100 * attn / call_flops(c, tokens):.1f} % of the work"
        )


if __name__ == "__main__":
    main()
