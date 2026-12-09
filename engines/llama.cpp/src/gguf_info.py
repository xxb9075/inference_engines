"""Print the model shape and the tensor types of one GGUF file, and the KV cache size per token.

The script reads the file with ``gguf-py`` of the submodule, so it runs with the Python of the llama.cpp
environment. By default it reads the f16 file of Qwen2.5-1.5B-Instruct from the Hugging Face cache, where
``llama-server -hf`` stored it. From the repository root:

    engines/llama.cpp/env/.venv/bin/python engines/llama.cpp/src/gguf_info.py
    engines/llama.cpp/env/.venv/bin/python engines/llama.cpp/src/gguf_info.py --file path/to/model.gguf
"""

import argparse
from collections import Counter
from typing import Any

from gguf import GGUFReader
from huggingface_hub import hf_hub_download

# The KV cache of llama-server holds f16 keys and values by default (--cache-type-k, --cache-type-v).
KV_BYTES_PER_ELEMENT = 2


def parse_args() -> argparse.Namespace:
    """Parse the command line.

    Returns:
        The parsed arguments.
    """
    parser = argparse.ArgumentParser(description="Print the model shape and the tensor types of one GGUF file.")
    parser.add_argument("--file", help="path of a GGUF file; if absent, the file of --hf-repo in the HF cache")
    parser.add_argument("--hf-repo", default="Qwen/Qwen2.5-1.5B-Instruct-GGUF")
    parser.add_argument("--hf-file", default="qwen2.5-1.5b-instruct-fp16.gguf")
    return parser.parse_args()


def field_value(reader: GGUFReader, key: str) -> Any:
    """Return the value of one metadata key, or None when the file does not have the key.

    Args:
        reader: The reader of the GGUF file.
        key: The metadata key, e.g. ``qwen2.block_count``.

    Returns:
        The value as a Python scalar, string, or list.
    """
    field = reader.get_field(key)
    return None if field is None else field.contents()


def main() -> None:
    """Read the GGUF file and print its shape, its tensor types, and the KV cache size per token."""
    args = parse_args()
    path = args.file or hf_hub_download(args.hf_repo, args.hf_file)
    reader = GGUFReader(path)

    arch = field_value(reader, "general.architecture")
    n_layer = field_value(reader, f"{arch}.block_count")
    n_head = field_value(reader, f"{arch}.attention.head_count")
    n_head_kv = field_value(reader, f"{arch}.attention.head_count_kv")
    n_embd = field_value(reader, f"{arch}.embedding_length")
    # A file without key_length uses the default of llama.cpp: the embedding split evenly over the heads.
    head_dim = field_value(reader, f"{arch}.attention.key_length") or n_embd // n_head

    print(f"file: {path}")
    print(f"architecture: {arch}, name: {field_value(reader, 'general.name')}")
    print(f"context length of the training: {field_value(reader, f'{arch}.context_length')}")
    print(f"layers: {n_layer}, query heads: {n_head}, KV heads: {n_head_kv}, head dim: {head_dim}, embedding: {n_embd}")

    elements: Counter[str] = Counter()
    n_bytes: Counter[str] = Counter()
    for tensor in reader.tensors:
        elements[tensor.tensor_type.name] += tensor.n_elements
        n_bytes[tensor.tensor_type.name] += tensor.n_bytes
    print(f"tensors: {len(reader.tensors)}")
    for type_name, count in elements.most_common():
        print(f"  {type_name:>6}: {count / 1e6:9.1f} M elements, {n_bytes[type_name] / 2**30:6.3f} GiB")

    # One key and one value per layer and per KV head.
    kv_per_token = 2 * n_layer * n_head_kv * head_dim * KV_BYTES_PER_ELEMENT
    print(f"KV cache per token (f16): 2 x {n_layer} x {n_head_kv} x {head_dim} x 2 = {kv_per_token} bytes")


if __name__ == "__main__":
    main()
