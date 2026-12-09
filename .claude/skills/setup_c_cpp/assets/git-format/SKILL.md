---
name: git-format
description: Format only the C/C++ lines a git diff changed, using `git clang-format`. Project-independent — the caller (a commit/push/pr skill, or the user) supplies the scope as the argument. Pairs with clang-tidy (lint); this is the format side only.
allowed-tools: Bash
---

Reformat only the lines a git diff touched, via `git clang-format`. Unrelated lines
are left alone, so the diff stays minimal even in a repo that isn't uniformly
formatted. This is the C/C++ analogue of `ruff format` for Python.

**Runs**: `git clang-format <scope>` in the current git repo.
**Output**: Reformatted hunks land in the working tree as **unstaged** edits; the
caller/user reviews and re-stages. Never auto-stage, auto-commit, or auto-amend.
**Use when**: a caller skill (commit/push/pr) or the user wants changed C/C++ hunks
formatted before committing or before checking a branch.

## Scope is caller-supplied (not hardcoded)

This skill has no project knowledge. Run it from the git repo that holds the C/C++
changes; `git clang-format` auto-discovers the nearest `.clang-format`. The caller
passes one scope argument:

| Argument | Meaning | Command |
|----------|---------|---------|
| `staged` | only staged changes (pre-commit) | `git clang-format` |
| *(none)* | the latest commit's changes | `git clang-format HEAD~1` |
| `<ref>` | any commit-ish (branch base, tag, sha) | `git clang-format <ref>` |
| `branch` | whole branch vs its base | `git clang-format $(git merge-base HEAD "$(git symbolic-ref --quiet --short refs/remotes/origin/HEAD || echo origin/main)")` |

`branch` resolves the remote's default branch generically (falls back to `origin/main`),
so it works in any repo without naming a branch.

Preview before applying:
```bash
git clang-format --diff <scope>   # show what would change, touch nothing
git clang-format <scope>          # apply to working tree (unstaged)
```

## Workflow (pre-commit, the common case)

1. The caller has staged the C/C++ changes (`git add ...`).
2. Run with `staged`.
3. If hunks were rewritten they appear as **unstaged** edits — review `git diff`, then
   re-stage and commit. If nothing changed, proceed.

## After running

- Show `git diff` of any formatting changes.
- Do NOT auto-stage, auto-commit, or auto-amend — the caller/user decides.
- Report the scope used and how many files were touched (or "no formatting needed").

## On failure

- `git clang-format` missing (ships with `clang-format`) → report and stop.
- No `.clang-format` found in the repo → report and stop (don't invent a style).
- Requested ref absent (e.g. `origin/main` not fetched) → report and stop; don't auto-fetch.
- Same files dirty+unstaged while formatting `staged` → warn and stop.