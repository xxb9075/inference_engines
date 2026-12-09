---
description: Stage and commit changes in semantic batches using project conventions. Use when you have local changes ready to commit.
allowed-tools: Bash, Read, Glob, Grep
---

Stage and commit changes in semantic batches using project conventions.

**Runs**: `git add <files> && git commit -m "[type] description"`
**Output**: One or more commits on the current branch.
**Use when**: You have local changes ready to commit.

## Steps

1. Inspect changes: `git status && git diff`
2. If not on a feature branch: `git checkout -b {branch-type}/{short-name}`
3. Run lint + format for {workspace} (see [reference.md](reference.md))
4. Group related changes into semantic batches — one commit per logical change
5. For each batch:
   ```bash
   git add <files...>
   git commit -m "[type] short description

   - bullet explaining change 1
   - bullet explaining change 2"
   ```

## Rules

- Commit format: `[type] description` — see [reference.md](reference.md) for allowed types
- Add bullet points in commit body for each logical change within the batch
- Number of document changes commit should be few, if possible, combine with earlier commits.
- Describe the change in externally-meaningful terms; **never** mention AI/tools (Claude, Codex, AI, Co-Authored-By), internal task indices (A5, 7c.12, plan slugs), or process chatter (review feedback, planning).

## Project-specific config
See [reference.md](reference.md) for: branch types, lint commands, commit type list.
