# teach_videolize: Project Reference
# Workspace: inference_engines (`{workspaceFolder}`)

## Series in progress
| Series | Running example | Episodes done (slug, what it left open) |
|---|---|---|
| none yet | | |

When a series starts, use the running example of the figures: one chat request to `Qwen/Qwen2.5-1.5B-Instruct` on vLLM (`engines/vllm/doc/architecture.md`).

## Substrates already animated
| Substrate | File (videos/<slug>/index.html section) | What it shows | Reuse in |
|---|---|---|---|
| none yet | | | |

## Real shapes and where the truth is
The table of real shapes is in `.claude/skills/teach_visualize/reference.md` (Real shapes to shrink from). Use the same small shapes in a video as in the figures.

| Tensor / buffer / stage | Real shape and dtype | Drawn shape | Command that produces the real artifact |
|---|---|---|---|
| Startup log of the vLLM server (backend per layer, size of the KV cache) | text | a cropped log panel | the serve command in `engines/vllm/doc/architecture.md` |
| Reply of one chat request with its `usage` block | JSON | a cropped JSON panel | the `curl` command in `engines/vllm/doc/architecture.md` |

## Vocabulary and colour assignments in use
| Term | On screen | Colour role (or per-symbol colour, §6) |
|---|---|---|
| none assigned yet | | |

Take the assignments from `.claude/skills/teach_visualize/reference.md` once a figure fixes them, so that a figure and a video of one topic match.

## Where videos live
- Output directory: `archive/videos/<slug>/` for the HyperFrames project and `archive/videos/<slug>/handover/` for the result. `archive/` is gitignored, so git tracks no video file. Start `<slug>` with the topic or the engine (e.g. `kv_cache_why_cache`).
- No size cap is set. Keep a render out of `topics/` and `engines/`. The note of the topic links to the place where the user publishes the video.
- HyperFrames is not installed in this project, and the tool check of the skill (`env.py`) was not run here. Run it and ask the user before the first video.
