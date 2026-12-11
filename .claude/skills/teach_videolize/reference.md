# teach_videolize: Project Reference
# Workspace: inference_engines (`{workspaceFolder}`)

## Series in progress
| Series | Running example | Episodes done (slug, what it left open) |
|---|---|---|
| vLLM study | one request to `Qwen/Qwen3.5-2B` at the revision of `models/catalog.toml`, on vLLM at the pin, GPU 1 | not listed here. The `**Video**` line of a walkthrough names its render, and the storyboard of a video names what it leaves open. |

The series has one video per walkthrough (`doc/walkthrough/{nn}_{section}.md`). A video is the narrated form of the note that the section fills, and its slug is the name of the walkthrough without the number (e.g. `01_vllm_bringup.md` gives `vllm_bringup`). This file holds the rules and the parts to use again. It holds no list of videos and no status.

## Rules for a video of this series

These rules add to the user-level reference. Where they differ from it, they win for this series.

- **The chapters follow the note.** The order of the chapters is the section order of the note type (`doc/CLAUDE.md`, Walkthrough). That section has the table of the two orders, for an engine note and for a topic note.
- **One video per walkthrough, with no length cap.** A video has one chapter per mechanism or per task, so it can have more than 4 chapters. Keep each tab label at 20 characters or less. Then 7 tabs fit.
- **Each chapter keeps the chapter grammar**: the naive idea, a real counterexample from a run on this machine, the cause, the fix, the name.
- **Code is on screen with its `file:line` at the pin.** A code panel shows the real lines, cut with `…`, and its title bar gives the path from the submodule root. The line that the narration names is lit.
- **A chapter ends with a pause card** that names the walkthrough step to run ("Pause. Run Step 2."). The card holds for 3 s. The video explains, and the walkthrough makes the author act.
- **A prediction comes before each result.** The narration asks the question, and the canvas holds silent (`ponder`). Then the real artifact gives the answer. The same question is the `Predict` field of the walkthrough step.
- **Theory before the engine in a topic video.** No vLLM name, path, or log appears before the chapter that reads the engine.
- **The artifacts of a video come from one script**, `artifacts/capture.sh` of the video project. A probe wraps a function of the engine from outside. It changes no engine code. A probe that gives a number of the note lives in `src/` of the engine or the topic, and `capture.sh` calls it there. A probe that only the video needs stays next to `capture.sh`.
- **A code panel shows the code that ran.** A run (a trace, a probe, or a breakpoint) names the function before a panel shows it. The file that proves it is in `artifacts/`.

## Substrates already animated
| Substrate | File (videos/<slug>/index.html section) | What it shows | Reuse in |
|---|---|---|---|
| Build tooling | `engines/vllm/doc/videos/vllm_bringup/src/` (`assemble.py`, `base.html`, `extra.css`, `extra.js`, `shots.py`) | one fragment pair `ch_<id>.html` and `ch_<id>.js` per chapter, assembled into `index.html`. The tags `<codepanel>` and `<tokrow>` make code panels with line ids and token rows | every video of the series: copy `src/` and replace the chapters |
| Engine map | `ch_map` | five entrypoints, two frontends, `EngineCore`, the GPU worker, with wires | any view of the engine as a whole |
| Startup time line | `ch_start`, `ch_close` | one bar of 24.88 s with a segment per phase (`segbar`) | any phase breakdown |
| Step heat grid | `ch_generate` | tokens scheduled for each request (rows) in each step (columns) | any quantity per request and per step |
| Token row | `ch_chat` | the prompt as token cells, template tokens in orange | any view of a prompt as tokens |
| Process and queue diagram | `ch_stream` | generators, queues, the output handler, the ZeroMQ socket, `EngineCore.step_fn`, with moving dots (`hop`) | the path of a request between processes |
| Memory bar, block tiles, concurrency plot | `ch_memory` | `M_req`, `M_used`, `M_peak`, `M_kv` at one scale, 17 blocks of one request, `C = N / R(L)` with a `sweep` | memory of the KV cache |

## Real shapes and where the truth is
The table of real shapes is in `.claude/skills/teach_visualize/reference.md` (Real shapes to shrink from). Use the same small shapes in a video as in the figures.

| Tensor / buffer / stage | Real shape and dtype | Drawn shape | Command that produces the real artifact |
|---|---|---|---|
| Startup log of the vLLM server (backend per layer, size of the KV cache) | text | a cropped log panel | the serve command in `engines/vllm/doc/architecture.md` |
| Reply of one chat request with its `usage` block | JSON | a cropped JSON panel | the `curl` command in `engines/vllm/doc/architecture.md` |

## Vocabulary and colour assignments in use
| Term | On screen | Colour role (or per-symbol colour, §6) |
|---|---|---|
| structure (a process, a module, a code panel) | box outline | blue `#7c86ee` |
| `EngineCore`, a named quantity (`M_req`, `L`, `U`) | box outline, symbol | pink `#f0798f` |
| an operation, the frontend, `M_peak` | box outline, segment | cyan `#78d2f5` |
| movement (wires, dots), the active tab | wire, dot | lime `#a5f04a` |
| measured data that the beat points at, template tokens, full-attention layers, `M_kv` | fill, number | orange `#f5b476` |
| a guess, Gated DeltaNet layers, `M_used` | fill | purple `#c778f5` |

Take the assignments from `.claude/skills/teach_visualize/reference.md` once a figure fixes them, so that a figure and a video of one topic match.

## Where videos live
- Output directory: `doc/videos/<slug>/` of the engine or the topic that owns the note (e.g. `engines/vllm/doc/videos/vllm_bringup/`, `topics/kv_cache/doc/videos/<slug>/`). It holds the HyperFrames project, and `handover/` in it holds the result.
- Git tracks no video file. The `.gitignore` of that `doc/` directory has the line `videos/`. Add the file when the first video of an engine or a topic starts.
- No size cap is set. The note of the engine or the topic links to the place where the user publishes the video.
- HyperFrames is installed at project scope (`hyperframes@claude-plugins-official`, pinned at 0.8.61). Run the tool check of the skill (`env.py check`) at the start of each video. It prints the pinned command.
