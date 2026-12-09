# Update docs — project reference
# Workspace: inference_engines

`{workspace}` is the repository root. The notes live in the two collections, `topics/` and `engines/`. The submodules in `engines/{engine}/{engine}` are not ours, and this skill never edits their docs.

## Files to update (paths relative to `{workspace}`)

### Top-level architecture

- `doc/architecture.md`
  The sole design document. Update it when the structure, the learning cycle, or a decision changes. Each decision keeps its rejected alternative and its reason.

### User-facing README

- `README.md` — the three sections that the root `CLAUDE.md` requires

### Notes

The rules and the skeleton of each type are in `doc/CLAUDE.md`.

- `topics/{topic}/doc/{topic}.md` — update `**Status**` when a part of the note lands. Correct an experiment section when its result changes. The note has no log. Keep the tree in "Experiment, Setup" equal to the content of `src/` and `test/`.
- `engines/{engine}/doc/architecture.md`, `engines/{engine}/doc/{module}.md`, and `## Implementation in Inference Engines` of each topic note — after a pin of that engine moves, check each `path:line` again and update `**Commit**` or `**Commits**`. When a topic reads an engine, link the topic from the study note of the module that the technique lives in, or from its entry in `## Core Modules`.
- `## Usage` of `engines/{engine}/doc/architecture.md` — change a command or a result when a new run replaces it. Keep the tree in `## Structure` equal to the content of the engine directory.

### Todo list

- `doc/todo.md`
  The plan and the status only. Markers: `[ ]` planned, `[~]` in progress, `[√]` landed with its date. `doc/CLAUDE.md` owns the format.

### AI context

- `CLAUDE.md`, `doc/CLAUDE.md`, `engines/CLAUDE.md`, `topics/CLAUDE.md`, `.claude/skills/CLAUDE.md`
  Each file holds only the context of its own directory. Propose a rule change to the user before you write it.
- `.claude/skills/*/reference.md` — when a path, a command, or a table that a reference routes to changes (e.g. `engines/CLAUDE.md` after a new environment, `teach_ai_system/reference.md` after a new record, `teach_visualize/reference.md` after a figure that later figures reuse)

## Facts with one owner

| Fact | Owner | The others link to it |
|---|---|---|
| A design decision and its reason | `doc/architecture.md` | every `CLAUDE.md` |
| Fork, upstream, branch, and environment state of each engine | `engines/CLAUDE.md` | `doc/architecture.md`, engine notes, skill references |
| Machine spec and machine numbers | `.claude/skills/teach_ai_system/reference.md` | engine notes, other skill references |
| The build and start procedure of an engine | `## Usage` of `engines/{engine}/doc/architecture.md` | topic notes, skill references |
| A technique | `topics/{topic}/doc/{topic}.md` | the engine architecture notes, other topics |
