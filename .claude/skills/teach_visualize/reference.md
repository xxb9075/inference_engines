# teach_visualize — Project Reference
# Workspace: inference_engines (`{workspaceFolder}`)

## Substrates already drawn
| Substrate | File | What it shows | Which questions reuse it |
|---|---|---|---|
| none yet | | | |

Add a row for each figure that a later figure can reuse (e.g. the token-by-token decode strip, the block table of the KV cache).

## Real shapes to shrink from
The running example is the model of the vLLM usage runs, `Qwen/Qwen2.5-1.5B-Instruct`. The values are from its `config.json` in the Hugging Face cache and from the vLLM log in `engines/vllm/doc/architecture.md`.

| Tensor / buffer | Real shape and dtype | Small example used in figures |
|---|---|---|
| Hidden state of one token | `[1536]`, `bfloat16` | `[4]` |
| Layers | 28 | 2 |
| Query heads, key-value heads, head dimension | 12, 2, 128 | 4, 2, 2 |
| Key or value of one token in one layer | `[2, 128]` (key-value heads, head dimension), `bfloat16` | `[2, 2]` |
| KV cache of one token, all layers | `2 x 28 x 2 x 128` values = 28,672 bytes | `2 x 2 x 2 x 2` values |
| One KV block of vLLM | 64 tokens = 1,835,008 bytes | 4 tokens |
| KV cache of the server | 10400 blocks = 665,600 tokens = 17.77 GiB | 8 blocks |
| Context limit, vocabulary | 32768 tokens, 151936 entries | 16 tokens, 8 entries |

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
