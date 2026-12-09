---
name: pr
description: Push the current branch and open a pull request on GitHub. Use when a feature branch is ready for review.
allowed-tools: Bash, Read
---

Push the current branch and open a pull request on GitHub.

**Runs**: `git push -u origin HEAD && gh pr create ...`
**Output**: A GitHub pull request URL.
**Use when**: A feature branch is ready for review.

## Steps

1. Run tests for {workspace} (see [reference.md](reference.md))
2. Push branch: `git push -u origin HEAD`
3. Create PR using the template in [reference.md](reference.md)
4. Confirm with the user and finalize the PR.
5. After merge: `git checkout main && git pull && git branch -d <branch>`

## Rules

- PR title format: `[type] description` — types in [reference.md](reference.md)
- **Never** add AI attribution in PR title or body
- Squash and merge only — no merge commits or rebase merge

## Project-specific config
See [reference.md](reference.md) for: test command, PR body template.
