# Update Todo — Project Reference
# Workspace: inference_engines

## Todo file
`doc/todo.md`. Its format is in `doc/CLAUDE.md` (Task management). That file wins where it differs from the skill body: the file has two top sections, `# Planned` and `# Landed`, the markers are `[ ]` planned, `[~]` in progress, and `[√]` landed with a date, and it has no "Last Updated" line.

## Where to look for changes
- `git log --oneline -10` and `git status --short` in the root
- `topics/` at every level (topics nest) — a new or changed note, script, test, figure, or record
- `engines/*/doc/*.md` — a new or changed architecture note or module study note
- `engines/*/src/`, `engines/*/test/` — a new or changed script or test
- `engines/*/env/` — a new environment script
- `git submodule status` — a pin that moved

## Section structure

`# Planned`
- The list nests in this order: a stage (`##`), a master topic (`###`), then a sub-topic. A sub-topic is a bold bullet with no marker, and its tasks are one level below it. A master topic or a sub-topic names its home in brackets. A heading has no number.
- `## Stage 1: bring-up and structure of vLLM and llama.cpp` — one `###` heading per engine (e.g. `### vLLM (engines/vllm/)`), with the sub-topics "Bring-up and basic profiling" and "Structure".
- `## Stage 2: common foundations, each read in vLLM and in llama.cpp` — `### Inference basics` first, then one `###` heading per layer of an inference stack: `### Inference engine`, `### Inference server`, `### Model compression`, `### Model architecture`. Below a layer, each master topic is a `####` heading (e.g. `#### KV cache (topics/kv_cache/)`, with the sub-topic "KV cache management"). A common topic is complete when the note has the vLLM part and the llama.cpp part.
- `## Stage 3: cloud inference with vLLM`, `## Stage 4: on-device inference with llama.cpp` — one `###` heading per section of the roadmap, with sub-topics. A task that continues a master topic of Stage 2 names the same home.
- `## Parked` — work that is not planned now, one `###` heading per subject (SGLang today)
- A task that follows a video lesson cites it in brackets (B5 for the basic vLLM series, A8 for the advanced series). The links and the roadmap that gives the order of the stages are in the lines under `# Planned`.

`# Landed`
- One `##` heading per subject area or week. A landed task keeps its date.

## What belongs in todo

One step of the learning cycle for one topic or one engine, with one artefact:
- a part of a topic note (theory, one engine, one experiment), an engine map, a usage section, or a module study note of an engine
- a script or an implementation in a `src/` directory with its test in `test/`, or a branch of a fork
- a figure or a video of a note
- a script with its test, when a claim needs a check
- a measurement with its record
- an environment that builds and serves a request
- a pin move with the notes checked again

## What does NOT belong in todo

- Code reviews and AI tooling tasks (`/review_codex`, `/commit`, `/pr`)
- Housekeeping: README, `CLAUDE.md`, skill references
- Vague items ("learn vLLM", "understand attention") without an artefact that ends them
