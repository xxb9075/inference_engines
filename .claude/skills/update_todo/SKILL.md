---
name: update_todo
description: Review recent changes across {workspace} and update the shared todo list. Use after completing any development work.
allowed-tools: Read, Edit, Bash, Glob, Grep
---

Reconcile the project's shared todo list against what's actually been done across the {workspace}.

**Runs**: Read codebase + git log, then edit the todo file.
**Output**: Updated todo list with current task statuses and date.

## Steps

1. Survey recent changes — `git log --oneline -10` and the working tree diff across submodules in [reference.md](reference.md).
2. Read the todo file (path in [reference.md](reference.md)).
3. Mark newly completed tasks with `[√]` + `(YYYY-MM-DD)`, move from Pending to Completed sections; 
4. Add tasks discovered during the work to the Pending sections.
4. Update the "Last Updated" date at the bottom.

## Rules

- **Status markers**: `[√]` completed (always add date) · `[-]` cancelled · `[ ]` pending · `[?]` optional.
- **Group by phase/component**: Generally there are Pending, Completed, and Optional sections. Then there is per-task grouping under the existing hierarchical headers (e.g. `##`, `###` headers) — don't reshuffle structure.
- **Subtask numbering**: Prefer plain bullet points (`-`) and nested bullets for common tasks; use hierarchical decimal (`5.1`, `5.1.2`) only for complex tasks with multiple subtasks, (no alphabetic suffixes `A5a`, `5b`, etc.). 
- **Technical items only**: key kernel implementations, API changes, validation runs, integration milestones, bug fixes with reproduction scope, do not go into details.
- **One line per task** — if it needs more, that belongs in a component doc. One line should be concise and to the point.
- **Keep completed items visible** with `(YYYY-MM-DD)`; do not delete history.
- **Not in todo**: doc updates (a consequence of code work), code reviews, AI-tooling invocations (`/commit`, `/review_codex`), process/coordination tasks, vague items without a concrete deliverable.
