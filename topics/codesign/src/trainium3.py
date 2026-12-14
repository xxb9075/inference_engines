"""Check the attention shape of a model against the published numbers of Trainium3 and of one of its kernels.

No number of this module is measured by us. Each constant names its source: the AWS Neuron documentation (read
on 2026-12-13) or the open kernel library `aws-neuron/nki-library` at commit `7c9c531` (2026-11-30). The script
does the arithmetic of the note on those numbers. Run from the repository root:

    uv run python -m topics.codesign.src.trainium3
    uv run python -m topics.codesign.src.trainium3 --model gpt_oss_20b --draft-tokens 1
"""

import argparse
from dataclasses import dataclass

from topics.codesign.src.kv_budget import CONFIGS, GIB, AttentionLayout, kv_bytes, load_layout

# Trainium3 Architecture Guide for NKI (nki/guides/architecture/trainium3_arch.html)
HBM_BYTES = 144 * GIB
HBM_BYTES_PER_SECOND = 4.7e12

# Guideline to Avoid Under-Utilizing DMA Bandwidth (nki/deep-dives/nki-dma-bandwidth-guide.html)
DMA_MIN_PARTITION_BYTES = 2 * 2**10
DMA_TARGET_PARTITION_BYTES = 4 * 2**10
DMA_OVERHEAD_BOUND_BYTES = 256

# nki-library, src/nkilib_src/nkilib/experimental/attention_mxfp8/attention_mxfp8_tkg.py
PARTITIONS = 128  # :110, the partitions of the on-chip buffer SBUF
BLOCK_PARTITIONS = 32  # :113, the partitions of one operand of the MX matrix product
KERNEL_HEAD_DIM = 128  # :853
KERNEL_QUERY_HEADS = (32, 64)  # :151
KERNEL_ACTIVE_TOKENS = (1, 2, 4, 8)  # :152
BLOCKS_PER_FOLD = 4  # :177
FOLDS_PER_CHUNK = 4  # :180
FLOAT32_BYTES = 4


@dataclass(frozen=True)
class Tiling:
    """The three sizes that the MXFP8 decode attention kernel cuts a KV cache into.

    Attributes:
        block_tokens: The tokens of one block. The kernel sets it to the head dimension (:170).
        fold_tokens: The tokens of one fold. A fold stacks 4 blocks and fills the 128 partitions.
        chunk_tokens: The tokens of one chunk. A chunk is one iteration of the online softmax.
        block_bytes: The bytes of one block in memory: `[32, 160]` numbers of 4 bytes.
        block_data_bytes: The bytes of the keys or the values in one block, without the scales.
        row_bytes: The bytes that one partition of one block holds: 160 numbers of 4 bytes.
        chunk_partition_bytes: The bytes that the load of one chunk brings to one partition.
    """

    block_tokens: int
    fold_tokens: int
    chunk_tokens: int
    block_bytes: int
    block_data_bytes: int
    row_bytes: int
    chunk_partition_bytes: int


def tiling(head_dim: int = KERNEL_HEAD_DIM) -> Tiling:
    """Return the block, the fold, and the chunk of the kernel for one head dimension."""
    block_tokens = head_dim
    packed_columns = block_tokens + block_tokens // 4  # :173, the data and the scale columns
    row_bytes = packed_columns * FLOAT32_BYTES
    fold_tokens = BLOCKS_PER_FOLD * block_tokens
    return Tiling(
        block_tokens=block_tokens,
        fold_tokens=fold_tokens,
        chunk_tokens=FOLDS_PER_CHUNK * fold_tokens,
        block_bytes=BLOCK_PARTITIONS * row_bytes,
        block_data_bytes=block_tokens * head_dim,
        row_bytes=row_bytes,
        chunk_partition_bytes=FOLDS_PER_CHUNK * row_bytes,
    )


@dataclass(frozen=True)
class Check:
    """One condition of the kernel, and the value of the model."""

    name: str
    required: str
    actual: int
    ok: bool


def kernel_checks(layout: AttentionLayout, draft_tokens: int, max_context: int) -> list[Check]:
    """Compare the attention shape of a model with the conditions that the kernel asserts.

    Args:
        layout: The attention layout of the model.
        draft_tokens: The tokens that one decode step verifies (1 without speculative decoding).
        max_context: The longest context of the model, as the bucket of the kernel.

    Returns:
        One check per condition.
    """
    chunk = tiling().chunk_tokens
    return [
        Check("head dimension", f"== {KERNEL_HEAD_DIM}", layout.head_dim, layout.head_dim == KERNEL_HEAD_DIM),
        Check("query heads", f"in {KERNEL_QUERY_HEADS}", layout.query_heads, layout.query_heads in KERNEL_QUERY_HEADS),
        Check("tokens of one step", f"in {KERNEL_ACTIVE_TOKENS}", draft_tokens, draft_tokens in KERNEL_ACTIVE_TOKENS),
        Check("bucket", f"multiple of {chunk}", max_context, max_context >= chunk and max_context % chunk == 0),
    ]


def hbm_fraction(nbytes: int) -> float:
    """Return the part of the memory of one Trainium3 device that `nbytes` take."""
    return nbytes / HBM_BYTES


def read_seconds(nbytes: int) -> float:
    """Return the time to read `nbytes` one time at the memory bandwidth of one device."""
    return nbytes / HBM_BYTES_PER_SECOND


def main() -> None:
    """Print the tiling, the checks of one model, and the memory arithmetic at its longest context."""
    parser = argparse.ArgumentParser(description="The attention shape of a model against Trainium3.")
    parser.add_argument("--model", choices=sorted(CONFIGS), default="ergo")
    parser.add_argument("--draft-tokens", type=int, default=8)
    parser.add_argument("--context", type=int, default=1_048_576)
    args = parser.parse_args()
    layout = load_layout(args.model)

    tile = tiling()
    print(f"block: {tile.block_tokens} tokens, {tile.block_bytes:,} bytes ({tile.block_data_bytes:,} bytes of data)")
    print(f"fold: {tile.fold_tokens} tokens = {BLOCKS_PER_FOLD} blocks x {BLOCK_PARTITIONS} partitions = {PARTITIONS}")
    print(f"chunk: {tile.chunk_tokens} tokens = {FOLDS_PER_CHUNK} folds")
    rows = PARTITIONS * BLOCKS_PER_FOLD
    print(f"load of one chunk: {rows} rows x {tile.row_bytes} bytes = {rows * tile.row_bytes:,} bytes")
    print(
        f"  per partition: {tile.chunk_partition_bytes:,} bytes"
        f" (minimum {DMA_MIN_PARTITION_BYTES:,}, target {DMA_TARGET_PARTITION_BYTES:,})"
    )
    print(f"one token of one head at 1 byte: {layout.head_dim} bytes (below {DMA_OVERHEAD_BOUND_BYTES}: overhead)")
    print(f"window {layout.window} = {layout.window / tile.fold_tokens:g} folds")
    print()
    print(f"model: {args.model}")
    for check in kernel_checks(layout, args.draft_tokens, args.context):
        print(f"  {check.name}: {check.actual} ({check.required}) -> {'ok' if check.ok else 'no'}")
    print()
    dense = kv_bytes(layout, args.context, 1, windowed=False)
    mixed = kv_bytes(layout, args.context, 1)
    print(f"context {args.context:,}, 1 byte per number, one request:")
    for name, nbytes in (("all layers global", dense.total), ("mixed", mixed.total)):
        print(
            f"  {name}: {nbytes / GIB:.3f} GiB = {100 * hbm_fraction(nbytes):.1f} % of one device,"
            f" one read: {1e3 * read_seconds(nbytes):.2f} ms"
        )


if __name__ == "__main__":
    main()
