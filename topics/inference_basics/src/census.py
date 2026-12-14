"""Count the parameters and the bytes of a model by part, from the header of its weight file.

A `.safetensors` file starts with a JSON header that gives the name, the data type, and the shape of each
tensor. The script reads only that header, so it loads no weight. It then gives each tensor to one part of
the model and compares the counts with the formulas of `cost.py`. Download the model first
(`uv run python -m models.src.fetch qwen3_5_2b`). Run from the repository root:

    uv run python -m topics.inference_basics.src.census
    uv run python -m topics.inference_basics.src.census --dump topics/inference_basics/test/data/qwen3_5_2b_header.json
"""

import argparse
import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import snapshot_download

from models.src.fetch import load_catalog
from topics.inference_basics.src import cost

DTYPE_BYTES = {"BF16": 2, "F16": 2, "F32": 4, "F64": 8, "I64": 8, "I32": 4, "U8": 1, "BOOL": 1}
LANGUAGE_PARTS = ("table", "mlp", "attention", "gated_delta_net", "norm")

Header = dict[str, tuple[str, list[int]]]
"""The tensors of a weight file: the name, then the data type and the shape."""


@dataclass
class Part:
    """The tensors of one part of the model."""

    tensors: int = 0
    params: int = 0
    bytes: int = 0


def read_header(path: Path) -> Header:
    """Read the tensor list of one `.safetensors` file.

    The file starts with the length of the header as 8 bytes, little endian, and then the header as JSON.
    """
    with path.open("rb") as file:
        (length,) = struct.unpack("<Q", file.read(8))
        raw = json.loads(file.read(length))
    raw.pop("__metadata__", None)
    return {name: (entry["dtype"], entry["shape"]) for name, entry in raw.items()}


def load_header(path: Path) -> Header:
    """Read a header that `--dump` wrote as JSON."""
    return {name: (dtype, shape) for name, (dtype, shape) in json.loads(path.read_text()).items()}


def part_of(name: str) -> str:
    """Name the part of the model that one tensor belongs to."""
    if ".visual." in name:
        return "vision"
    if name.startswith("mtp."):
        return "mtp"
    if name.endswith("embed_tokens.weight"):
        return "table"
    if ".linear_attn." in name:
        return "gated_delta_net"
    if ".self_attn." in name:
        return "attention"
    if ".mlp." in name:
        return "mlp"
    if "norm" in name:
        return "norm"
    raise ValueError(f"no part for the tensor {name}")


def census(header: Header) -> dict[str, Part]:
    """Sum the tensors, the parameters, and the bytes of each part."""
    parts: dict[str, Part] = {}
    for name, (dtype, shape) in header.items():
        part = parts.setdefault(part_of(name), Part())
        params = math.prod(shape)
        part.tensors += 1
        part.params += params
        part.bytes += params * DTYPE_BYTES[dtype]
    return parts


def language_bytes(parts: dict[str, Part]) -> int:
    """The bytes of the language model: the parts that a text request reads in each call."""
    return sum(parts[name].bytes for name in LANGUAGE_PARTS)


def weight_file(model: str) -> Path:
    """Find the weight file of a model of the catalog in the Hugging Face cache."""
    entry = load_catalog()[model]
    snapshot = Path(snapshot_download(entry["repo"], revision=entry["revision"], local_files_only=True))
    files = sorted(snapshot.glob("*.safetensors"))
    if len(files) != 1:
        raise ValueError(f"expected one .safetensors file in {snapshot}, found {len(files)}")
    return files[0]


def main() -> None:
    """Print the census of one model, the formulas of `cost.py` next to it, and the floors that follow."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="qwen3_5_2b", help="the name of the model in models/catalog.toml")
    parser.add_argument("--dump", type=Path, help="also write the names, data types, and shapes to this JSON file")
    args = parser.parse_args()

    header = read_header(weight_file(args.model))
    if args.dump:
        args.dump.write_text(json.dumps(header, separators=(",", ":"), sort_keys=True) + "\n")
    parts = census(header)
    formula = cost.part_params(cost.TextConfig())

    print(f"{len(header)} tensors, {sum(p.params for p in parts.values()):,} parameters")
    print(f"{'part':16s} {'tensors':>7s} {'parameters':>14s} {'bytes':>14s} {'formula':>14s}")
    for name in (*LANGUAGE_PARTS, "mtp", "vision"):
        part = parts[name]
        expected = f"{formula[name]:>14,}" if name in formula else f"{'':>14s}"
        print(f"{name:16s} {part.tensors:>7d} {part.params:>14,} {part.bytes:>14,} {expected}")
    read = language_bytes(parts)
    print(f"{'language model':16s} {'':>7s} {sum(parts[n].params for n in LANGUAGE_PARTS):>14,} {read:>14,}")
    print(
        f"{'whole file':16s} {'':>7s} {sum(p.params for p in parts.values()):>14,} "
        f"{sum(p.bytes for p in parts.values()):>14,}"
    )

    c = cost.TextConfig()
    machine = cost.RTX_4090_DATASHEET
    step = cost.call_weight_bytes(c)
    print(f"language model in the file {read:,} bytes, {read - step:,} more than 2 bytes for each parameter")
    print(f"W_step {step:,} bytes = {step / 1e9:.3f} GB = {step / 2**30:.3f} GiB")
    print(f"F_tok {cost.flops_per_token(c):,} FLOP, F_head {cost.flops_per_logits_row(c):,} FLOP")
    print(f"machine: {machine.name}, {machine.source}")
    t_mem = cost.memory_floor_s(step, machine)
    print(f"t_mem {t_mem * 1e3:.3f} ms, at most {1 / t_mem:.0f} tokens per second for one request")
    estimate = cost.compute_floor_s(cost.flops_per_token(c), machine)
    print(f"estimate for one more prompt token {estimate * 1e6:.2f} us")
    print(f"T* {cost.balance_tokens(c, machine):.1f} tokens")


if __name__ == "__main__":
    main()
