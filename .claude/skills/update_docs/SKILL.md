---
name: update_docs
description: Review latest changes and codebase status, then align project documentation (architecture, READMEs, implementation docs, todo). Use when documentation should reflect the current state of the repo.
allowed-tools: Read, Edit, Bash, Glob, Grep
---

Review recent changes and current codebase status, then update documentation across `{workspace}` per the layout in [reference.md](reference.md).

**Runs**: Read/write documentation files (no dedicated script — editorial pass over docs).
**Output**: Updated markdown that matches the project’s documentation structure and conventions.
**Use when**: After substantive code or behavior changes, or when asked to refresh or reconcile docs.

## Principles

- Prefer the existing documentation structure; add sections or append only when necessary.
- **Architecture** (`docs/architecture.md`): concise high-level overview of the whole project; diagrams may use [Mermaid](https://mermaid.live) or similar.
- **User-facing READMEs**: only concise, user-facing information per scope (root or submodule).
- **Implementation docs** (`docs/*`, `{submodule}/docs/*`): detailed implementation detail; follow each scope’s `CLAUDE.md` under that `docs/` tree for documentation rules.
- **Todo list** (`docs/todo.md`): schedules and implementation status only — not duplicated in other docs. Status markers: `[√]` completed, `[-]` cancelled, `[ ]` pending, `[?]` optional.
- **AI Context** (`**/CLAUDE.md or **/AGENTS.md`): update the AI Context to reflect the current state of the project.
- **Concise and to the point**: Do not include any unnecessary information, everytime calling this skill, it should also cleanup, merge, remove redundant information.
- **Lint the prose**: for technical docs, run the `asd-ste100` user skill's `scripts/ste-lint.py` once, at the end, on the parts of each doc that you changed. Fix a hard finding (semicolon, sentence length, phrasal verb, nominalization) when the fix reads as clearly, and leave it when the fix costs precision. The target is about 80 %, not zero. Ignore the advisory findings.

See [reference.md](reference.md) for path templates (`{workspace}`, `{submodule}`).
