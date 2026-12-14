"""Print the KV cache bytes of one request for a model that mixes sliding window layers and global layers.

A global layer keeps the keys and the values of each token of the context. A sliding window layer keeps only the
rows of its window. The script reads the attention fields of a `config.json` and prints the bytes of both kinds
for a list of context lengths. Run from the repository root:

    uv run python -m topics.codesign.src.kv_budget                       # Amazon Ergo, 1 byte per number
    uv run python -m topics.codesign.src.kv_budget --model gpt_oss_20b --bytes 2
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DATA = Path(__file__).resolve().parents[1] / "test" / "data"
CONFIGS = {"ergo": DATA / "ergo_config.json", "gpt_oss_20b": DATA / "gpt_oss_20b_config.json"}
CONTEXTS = (512, 4_096, 32_768, 131_072, 1_048_576)
GIB = 2**30
MIB = 2**20


@dataclass(frozen=True)
class AttentionLayout:
    """The attention fields of a model that decide the size of its KV cache.

    Attributes:
        is_sliding: One entry per layer, in layer order. True for a sliding window layer.
        window: The count of tokens that a sliding window layer can read.
        kv_heads: The count of key-value heads of one layer.
        query_heads: The count of query heads of one layer.
        head_dim: The numbers of one head.
    """

    is_sliding: tuple[bool, ...]
    window: int
    kv_heads: int
    query_heads: int
    head_dim: int

    @property
    def sliding_layers(self) -> int:
        """The count of sliding window layers."""
        return sum(self.is_sliding)

    @property
    def global_layers(self) -> int:
        """The count of global layers."""
        return len(self.is_sliding) - self.sliding_layers

    def row_bytes(self, bytes_per_number: int) -> int:
        """The bytes of one token in one layer: a key and a value in each key-value head."""
        return 2 * self.kv_heads * self.head_dim * bytes_per_number


@dataclass(frozen=True)
class KvBytes:
    """The KV cache bytes of one request, split by the kind of the layer."""

    global_bytes: int
    sliding_bytes: int

    @property
    def total(self) -> int:
        """The bytes of all layers."""
        return self.global_bytes + self.sliding_bytes


def layout_from_config(config: dict[str, Any]) -> AttentionLayout:
    """Read the attention layout from the fields of a `config.json`.

    Two forms are known. Ergo gives a period: each layer `i` with `(i + 1) % n == 0` is global. gpt-oss and
    Gemma 4 give the list `layer_types`.

    Args:
        config: The fields of the file.

    Returns:
        The layout.
    """
    layers = config["num_hidden_layers"]
    if "layer_types" in config:
        is_sliding = tuple(kind == "sliding_attention" for kind in config["layer_types"])
        window = config["sliding_window"]
    else:
        period = config["global_attention_every_n_layers"]
        is_sliding = tuple((layer + 1) % period != 0 for layer in range(layers))
        window = config["local_attention_window"]
    assert len(is_sliding) == layers
    return AttentionLayout(
        is_sliding=is_sliding,
        window=window,
        kv_heads=config["num_key_value_heads"],
        query_heads=config["num_attention_heads"],
        head_dim=config["head_dim"],
    )


def kv_bytes(
    layout: AttentionLayout,
    context: int,
    global_bytes_per_number: int,
    sliding_bytes_per_number: int | None = None,
    *,
    windowed: bool = True,
) -> KvBytes:
    """Return the KV cache bytes of one request with `context` tokens.

    Args:
        layout: The attention layout of the model.
        context: The count of tokens of the request.
        global_bytes_per_number: The bytes of one cached number in a global layer.
        sliding_bytes_per_number: The same for a sliding window layer. None uses the value of the global layers.
        windowed: False keeps all tokens in the sliding window layers also, as a stack of global layers does.

    Returns:
        The bytes of the global layers and of the sliding window layers.
    """
    if sliding_bytes_per_number is None:
        sliding_bytes_per_number = global_bytes_per_number
    sliding_tokens = min(context, layout.window) if windowed else context
    return KvBytes(
        global_bytes=layout.global_layers * context * layout.row_bytes(global_bytes_per_number),
        sliding_bytes=layout.sliding_layers * sliding_tokens * layout.row_bytes(sliding_bytes_per_number),
    )


def load_layout(name: str) -> AttentionLayout:
    """Read the layout of one of the configs in `test/data/`."""
    return layout_from_config(json.loads(CONFIGS[name].read_text()))


def main() -> None:
    """Print the layout and the table of the bytes."""
    parser = argparse.ArgumentParser(description="KV cache bytes of sliding window layers and global layers.")
    parser.add_argument("--model", choices=sorted(CONFIGS), default="ergo")
    parser.add_argument("--bytes", type=int, default=1, help="bytes of one cached number (1 for FP8, 2 for BF16)")
    parser.add_argument("--contexts", type=int, nargs="+", default=list(CONTEXTS))
    args = parser.parse_args()

    layout = load_layout(args.model)
    row = layout.row_bytes(args.bytes)
    print(f"model: {args.model}, bytes per number: {args.bytes}")
    print(
        f"layers: {len(layout.is_sliding)} = {layout.sliding_layers} sliding (window {layout.window})"
        f" + {layout.global_layers} global"
    )
    print(f"one token in one layer: 2 x {layout.kv_heads} x {layout.head_dim} x {args.bytes} = {row:,} bytes")
    print(f"one token, all layers global: {len(layout.is_sliding) * row:,} bytes")
    print(f"one token, global layers only: {layout.global_layers * row:,} bytes")
    print(f"the sliding layers, full window: {layout.sliding_layers * layout.window * row / MIB:,.3f} MiB")
    print()
    print(f"{'context':>9}  {'all global':>12}  {'global part':>12}  {'sliding part':>12}  {'mixed':>12}  {'ratio':>6}")
    for context in args.contexts:
        dense = kv_bytes(layout, context, args.bytes, windowed=False)
        mixed = kv_bytes(layout, context, args.bytes)
        print(
            f"{context:>9,}  {dense.total / GIB:>8.3f} GiB  {mixed.global_bytes / GIB:>8.3f} GiB"
            f"  {mixed.sliding_bytes / MIB:>8.3f} MiB  {mixed.total / GIB:>8.3f} GiB  {dense.total / mixed.total:>6.3f}"
        )


if __name__ == "__main__":
    main()
