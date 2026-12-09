---
name: familiarize
description: Read all CLAUDE.md, README, and architecture docs to build full project context. Always run at the start of a new session.
allowed-tools: Read
---

Build project context by reading all CLAUDE.md, README, and architecture docs across {workspace}.

**Runs**: Read (no scripts — context loading only)
**Output**: In-context understanding of the full project.
**Use when**: Start of a new session before making any changes.

## Reading order

1. Root `CLAUDE.md` — project-wide rules and architecture
2. Each submodule `CLAUDE.md` — component-specific context
3. Architecture docs — high-level system design
4. User-facing READMEs — public API and usage

See [reference.md](reference.md) for the exact file list for {workspace}.
