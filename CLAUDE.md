## Overview

A personal workbench for LLM inference engines, with three uses: study the engines and the techniques, track the original projects, and change engine code (experiments now, contributions later). It has two collections. `engines/` holds four engines (vLLM, SGLang, llama.cpp, DeepInfer) as pinned submodules of our forks, each with its environment. `topics/` holds one directory per technique, model architecture, or hardware platform (e.g. KV cache, FlashAttention, the Apple GPU). Our part of every engine directory and every topic directory has the same three directories: `doc/` (notes), `src/` (our code), `test/` (our tests). The main product is the notes.

`doc/architecture.md` is the sole design document. It holds every structural decision and its reason. This file holds only the project-wide rules.

## Structure

```
inference_engines/
├── doc/          # architecture.md, todo.md, implementation/ (git workflow, models), walkthrough/ (the steps of each todo section, gitignored), progress/ (one folder per group of tasks: the slides of each finished task, and the report for the team of a measured task), and the writing rules for all notes
├── engines/      # {engine}/: {engine} (the submodule), env, doc (architecture, module study notes), src, test
├── topics/       # {topic}/: doc ({topic}.md, the one note, with figures, records, papers), src, test, and nested sub-topics
├── models/       # catalog.toml (the models of the notes, each at a pinned revision) and src/fetch.py
├── archive/      # scratch space, gitignored
├── pyproject.toml, uv.lock   # the root uv application: one environment for the code of all topics and all tests
└── .claude/skills/           # local only (gitignored, as .vscode/ at each level): project skills, and project references for user skills
```

## Rules
- **Permission-first**: only modify or generate files on explicit request. Commit / push / PR / release are user-triggered only.
- **Learning cycle** (explanation first, each step leaves one artefact in the directory of the engine or the topic): **Map** (`mental-model`) -> **Explain** (`teach`, with `teach-visualize` / `teach-videolize` when a figure or a video carries the idea) -> **Read the engine at its pinned commit** (`teach`, `teach-ai-kernel`) -> **Implement and experiment** (`evaluate-ai-parity`, `profile-ai`, `teach-ai-system`) -> **Close** (`update-todo`, `update-docs`) -> **Manual version control** (`\commit, \push, \pr` skills). The steps and their outputs are in `doc/architecture.md`.
- **Engine cycle**: **Track** the original project (`pull-upstream`) -> **Move the pin** only on purpose -> **Change** engine code only on a branch of the fork inside `engines/{engine}/{engine}/`. The rules are in `engines/CLAUDE.md`.
- **Code cycle** (for code in a `src/` or `test/` directory): **plan mode** -> **Agree on plan, update todo (with `update-todo` skill)** -> **Implement** -> **Test and debug, abstract some skills that fit the project** -> **Cleanup (`code-cleanup` skill) and Review (`review-codex` skill)** -> **Mark finished in todo (`update-todo` skill), update docs (`update-docs` skill)** -> **Manual version control (`\commit, \pr, \release` skills)**.
- **Team develop cycle**: **Review PR comments (`\review-pr` skill)** -> **Commit (`commit` skill)** -> **Address PR comments (`\address-pr` skill)**.
- **One home per subject**: the structure of one engine goes to `engines/{engine}/doc/` (`architecture.md`, then one study note per module). A technique, a model architecture, or a hardware platform goes to the one note `topics/{topic}/doc/{topic}.md`, also when it reads only one engine. Our code goes to the `src/` of the same directory, and its tests to `test/`.
- **Verify before you write**: a claim about an engine cites `path:line` in the submodule at its pinned commit. A claim about the Metal API cites a header of the macOS SDK at the Xcode version that the note names. A number is measured on a study machine and names it, or it is marked as an estimate with its source.
- **Engines are subjects, not products**: never format, lint, or restructure code under `engines/{engine}/{engine}`. The rules for changes there are in `engines/CLAUDE.md`.
- **Python** (if needed): managed with `uv` (`uv add`, `uv run`, `uv sync`, etc.). Never hand-edit `pyproject.toml` deps directly except for exceptional custom cases. The root project is an application, not a library. An engine never becomes a dependency of the root project. Its environment is in `engines/{engine}/env/`.
- **Version control**: Never add Co-authored-by or AI attribution. A contribution to an original project is the one exception: it follows the rules of that project (`engines/CLAUDE.md`, Change and contribute). This repository and the four forks belong to the GitHub account `xxb9075`. The machine default identity and the SSH key belong to a different account, so check `git config user.email` before the first commit of a clone. One author today: merge a branch into `main` locally with a squash, then push `main`. A finished task lands as one commit: its notes, its todo lines marked as finished, and the slides of its video in `doc/progress/`.

## README.md

`README.md` is the external entry point — anyone landing on this repo on GitHub should get a surface-level grasp without reading further. Required sections:

- **Overview** — one short paragraph: what the repo holds and who it's for.
- **## Structure** — directory tree with one-line descriptions of each top-level entry.
- **## Usage** — how to read, review, and contribute (no internal process detail).

Keep it short and external-facing. Do not include development cycle, skill references, or implementation detail.

## CLAUDE.md

All `CLAUDE.md` files in this repo follow these rules:
- **Context only**: Provide context for AI agents — not tutorials or format guides
- **Small and scoped**: Only include information relevant to the immediate directory
- **Modular**: Each level adds specifics, never repeats parent-level content
- **Preferred layout**: `## Overview`, `## Structure`, `## Rules`, `## Document reference`
- **Dynamic update**: If you feel context or rule changes are necessary, please first review the proposed changes with me, then update the appropriate CLAUDE.md file.

Hierarchy:
- `CLAUDE.md` (this file) — project-wide context
- `doc/CLAUDE.md` — the note types and the writing rules
- `engines/CLAUDE.md` — the one rule set for every `engines/{engine}/`: submodule, environment, `doc/`, `src/`, `test/`, tracking, changes and contributions
- `topics/CLAUDE.md` — the one rule set for every `topics/{topic}/`: `doc/` (the one note), `src/`, `test/`
- `.claude/skills/CLAUDE.md` — AI agent skills context (local, gitignored)

A submodule `engines/{engine}/{engine}` can carry its own `CLAUDE.md` or `AGENTS.md`. That file belongs to the original project and applies only to work inside that submodule.

## Document reference

- [doc/architecture.md](doc/architecture.md): scope, the two collections, the learning steps, and every design decision with its reason
- [doc/todo.md](doc/todo.md): the learning plan and its status
- [doc/implementation/git_workflow.md](doc/implementation/git_workflow.md): the git setup and the commands for each git action
- [doc/implementation/models.md](doc/implementation/models.md): the model catalog, the Hugging Face cache and token, and the commands to add and use a model
- [doc/CLAUDE.md](doc/CLAUDE.md): the note types and the writing rules
