# Familiarize — Project Reference
# Workspace: inference_engines

## Files to read

**Context (CLAUDE.md)**
Read the root file first, then the file of each collection that the session will touch:
- `{workspace}/CLAUDE.md`
- `{workspace}/doc/CLAUDE.md`
- `{workspace}/engines/CLAUDE.md`
- `{workspace}/topics/CLAUDE.md`
- `{workspace}/.claude/skills/CLAUDE.md`

**Architecture and plan**
- `{workspace}/doc/architecture.md` — scope, the two collections, the learning steps, every design decision
- `{workspace}/doc/todo.md` — the plan by stage, and what landed
- `{workspace}/doc/implementation/*.md` — how the repository itself runs (git workflow, models), when the session touches git or models

**User-facing README**
- `{workspace}/README.md`

**State of the study**
- `git submodule status` — the pinned commit of each engine
- `find {workspace}/topics {workspace}/engines \( -path '*/engines/vllm/vllm' -o -path '*/engines/sglang/sglang' -o -path '*/engines/llama.cpp/llama.cpp' -o -path '*/engines/DeepInfer/DeepInfer' -o -name .venv \) -prune -o -type f \( -path '*/doc/*.md' -o -path '*/src/*' -o -path '*/test/*' \) -print` — which notes, scripts, and tests exist
- `git submodule foreach 'git status --short --branch | head -3'` — whether a submodule is off its pin on a study or contribution branch
- `{workspace}/engines/vllm/doc/architecture.md` — how the vLLM environment is built and started

When the session is about one topic or one engine, read all notes of that directory. Do not read the other topics.

Do not read the `CLAUDE.md`, `AGENTS.md`, or README of a submodule (`engines/{engine}/{engine}`) at session start. Read them only before work inside that submodule.
