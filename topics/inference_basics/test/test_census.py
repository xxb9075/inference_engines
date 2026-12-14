"""Check the census of a weight file against a file that the test writes and against the size of the real file."""

import json
import struct
from pathlib import Path

from topics.inference_basics.src.census import census, language_bytes, load_header, part_of, read_header

HEADER = Path(__file__).parent / "data" / "qwen3_5_2b_header.json"

# `ls -lL` of the weight file of Qwen/Qwen3.5-2B at the pinned revision, and the length of its JSON header.
FILE_BYTES = 4_548_221_488
HEADER_BYTES = 76_648


def test_read_header_returns_the_tensors_of_a_file_that_the_test_writes(tmp_path: Path) -> None:
    """A `.safetensors` file is 8 bytes of length, the JSON header, and then the data."""
    header = {
        "__metadata__": {"format": "pt"},
        "model.language_model.embed_tokens.weight": {"dtype": "BF16", "shape": [10, 4], "data_offsets": [0, 80]},
        "model.language_model.norm.weight": {"dtype": "F32", "shape": [4], "data_offsets": [80, 96]},
    }
    raw = json.dumps(header).encode()
    path = tmp_path / "small.safetensors"
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + bytes(96))

    tensors = read_header(path)
    assert tensors == {
        "model.language_model.embed_tokens.weight": ("BF16", [10, 4]),
        "model.language_model.norm.weight": ("F32", [4]),
    }
    parts = census(tensors)
    assert (parts["table"].params, parts["table"].bytes) == (40, 80)
    assert (parts["norm"].params, parts["norm"].bytes) == (4, 16)


def test_each_tensor_name_goes_to_one_part() -> None:
    """One name of each kind that the weight file of Qwen3.5-2B holds."""
    names = {
        "model.language_model.embed_tokens.weight": "table",
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight": "gated_delta_net",
        "model.language_model.layers.0.linear_attn.norm.weight": "gated_delta_net",
        "model.language_model.layers.3.self_attn.q_proj.weight": "attention",
        "model.language_model.layers.3.self_attn.q_norm.weight": "attention",
        "model.language_model.layers.3.mlp.down_proj.weight": "mlp",
        "model.language_model.layers.3.input_layernorm.weight": "norm",
        "model.language_model.norm.weight": "norm",
        "mtp.layers.0.mlp.down_proj.weight": "mtp",
        "model.visual.blocks.0.mlp.linear_fc1.weight": "vision",
    }
    for name, part in names.items():
        assert part_of(name) == part, name


def test_the_bytes_of_all_tensors_are_the_size_of_the_weight_file() -> None:
    """The census sums shapes. The file system gives the size of the file. Both count the same data."""
    parts = census(load_header(HEADER))
    assert sum(part.tensors for part in parts.values()) == 632
    assert sum(part.bytes for part in parts.values()) == FILE_BYTES - 8 - HEADER_BYTES


def test_the_language_model_is_most_of_the_file_and_not_all_of_it() -> None:
    """A text request does not read the vision encoder and the multi-token prediction head."""
    parts = census(load_header(HEADER))
    assert language_bytes(parts) == 3_763_655_360
    assert language_bytes(parts) + parts["vision"].bytes + parts["mtp"].bytes == FILE_BYTES - 8 - HEADER_BYTES
