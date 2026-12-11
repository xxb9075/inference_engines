# teach_visualize — Project Reference
# Workspace: inference_engines (`{workspaceFolder}`)

## Substrates already drawn
| Substrate | File | What it shows | Which questions reuse it |
|---|---|---|---|
| none yet | | | |

Add a row for each figure that a later figure can reuse (e.g. the token-by-token decode strip, the block table of the KV cache).

## Real shapes to shrink from
The running example is the model of the vLLM usage runs, `Qwen/Qwen3.5-2B` at the revision of `models/catalog.toml`. The values are from its `config.json` in the Hugging Face cache and from the vLLM log in `engines/vllm/doc/architecture.md`. The model is hybrid: every fourth layer is full attention, and the others are Gated DeltaNet layers with a state of fixed size.

| Tensor / buffer | Real shape and dtype | Small example used in figures |
|---|---|---|
| Hidden state of one token | `[2048]`, `bfloat16` | `[4]` |
| Layers | 24: 6 full attention, 18 Gated DeltaNet | 4: 1 full attention, 3 Gated DeltaNet |
| Query heads, key-value heads, head dimension (full attention) | 8, 2, 256 | 4, 2, 2 |
| Key or value of one token in one full-attention layer | `[2, 256]` (key-value heads, head dimension), `bfloat16` | `[2, 2]` |
| KV cache of one token, all full-attention layers | `2 x 6 x 2 x 256` values = 12,288 bytes | `2 x 1 x 2 x 2` values |
| State of one Gated DeltaNet layer, one request | `[16, 128, 128]` in `float32` plus a convolution state = 1,085,440 bytes, for any length | `[2, 2, 2]` |
| One KV block of vLLM | 576 tokens = 1,179,648 bytes per layer, the size of one padded state | 4 tokens |
| KV cache of the server | 2300 blocks = 15.16 GiB | 8 blocks |
| Context limit, vocabulary | 262144 tokens, 248320 entries | 16 tokens, 8 entries |

## Vocabulary and colour assignments in use
| Term | Symbol on canvas | Colour role |
|---|---|---|
| none assigned yet | | |

Use the palette of the user-level reference. Record an assignment here the first time a figure fixes one (e.g. prompt tokens against generated tokens, cached against computed).

## Where figures live
- Output directory: `figures/` next to the note that embeds the figure: `topics/{topic}/doc/figures/` or `engines/{engine}/doc/figures/`.
- Name: `{part}_{nn}_{slug}.svg` and the render `{part}_{nn}_{slug}.png`. In a topic, `{part}` is the part of the note that embeds the figure: `theory`, the engine directory name, `experiment`, or a short name of a part of our own (e.g. `topics/kv_cache/doc/figures/theory_01_decode_strip.svg`, `topics/kv_cache/doc/figures/vllm_01_block_table.svg`). In an engine, `{part}` is the file name of the note without its extension (e.g. `engines/vllm/doc/figures/architecture_01_request_path.svg`).
- Git tracks the SVG and the PNG. A note embeds the PNG with a relative path.
- An interactive page goes to the same directory as `{part}_{nn}_{slug}.html`, as one self-contained file.
