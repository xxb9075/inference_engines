---
description: Run on-push correctness checks then push the current branch to the remote. Use after `/commit` when a branch is ready to publish but not yet under PR review.
allowed-tools: Bash, Read, Glob, Grep
---

Run on-push checks (fast lint + tests + build) and push the current branch.

**Runs**: `<lint/test/build commands> && git push -u origin HEAD`
**Output**: Branch pushed to `origin`; check failures reported.
**Use when**: After `/commit`, before `/pr` or adding to an existing PR.

## Steps

1. Show what will be pushed: `git log @{u}..HEAD --oneline` (or `... HEAD` if no upstream)
2. Run on-push checks for the touched workspace (see [reference.md](reference.md)) — abort on failure
3. Push: `git push -u origin HEAD`
4. Report: commits pushed, branch URL, follow-up (`/pr` if new branch, otherwise done)

## Rules

- **Never** push to `main` directly — abort if on `main`
- **Never** use `--force` / `--no-verify` unless the user explicitly asks
- Run language-specific checks only for files actually changed (e.g., skip C build if only Python changed)
- If checks fail: report the failure, do not push, do not attempt fixes unless asked
- Pre-push is **fast correctness**, not full review — leave coverage / sanitizers / multi-config builds to CI on PR

## Project-specific config
See [reference.md](reference.md) for: Python + C/C++ on-push commands, per-submodule entry points.
