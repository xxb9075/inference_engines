---
description: Push committed fixes and draft reply messages for PR review threads. Use after code changes are already committed via /commit.
allowed-tools: Bash, Read, Glob, Grep
---

Push committed review fixes to an open PR and draft reply messages for each thread.

**Runs**: `git push` + draft reply messages per thread
**Output**: PR updated with new commits, plus copy-paste reply messages for each review thread.
**Use when**: After you've fixed code and committed via `/commit`, ready to update the PR.

## Prerequisites

- Code changes already made and committed (via `/commit`)
- `/review_pr` already run in this conversation (to know which threads exist)

## Arguments

- PR number + repo: e.g. `/address_pr 4 <owner>/<repo>` (default repo in [reference.md](reference.md))

## Workflow

### 1. Verify ready to push

Check that:
- Working tree is clean (`git status`)
- Branch has new commits ahead of remote (`git log @{u}..HEAD --oneline`)
- Lint and tests passed (commands in [reference.md](reference.md))

If any check fails, stop and report to the user.

### 2. Confirm push with user

Show the commits to be pushed and ask: "Push these N commits to update PR #X?"

### 3. Push

```bash
git push
```

### 4. Fetch latest thread state

Re-run the GraphQL query from `/review_pr` to get current unresolved threads (some may have been resolved since last check).

### 5. Draft reply messages

For each thread (resolved by the new commits or not), draft a reply. Present to user for review before posting:

```
### Thread replies (copy-paste to GitHub)

**[1] <path>:<line> — <reviewer>**
> <original comment>
Reply: "Fixed in <short-hash> — <brief explanation of what changed>"

**[2] <path>:<line> — <reviewer>**
> <original comment>
Reply: "<rationale if no code change needed, e.g. 'This is intentional because...'>"
```

### 6. Confirm replies with user

Ask: "Post these replies? Edit any before I proceed, or say 'post all'."

### 7. Post replies (only if user confirms)

For each confirmed reply, post via:
```bash
gh api repos/<owner>/<repo>/pulls/<number>/comments/<comment_id>/replies \
  --method POST -f body="<reply text>"
```

### 8. Summary

```
## PR #<number> update
- Pushed: <N> commits (<hash range>)
- Threads replied: #1, #2, #3
- Threads skipped: #5 (deferred)
- Remaining unresolved: <N>
```

## Rules

- Do NOT make code changes — that's the developer's job before calling this skill
- Confirm with user before pushing and before posting replies
- If no new commits exist, skip push and only draft replies
- Draft replies should be concise (1-2 sentences) — reference commit hash when applicable

## Project-specific config
See [reference.md](reference.md) for repo list and gh notes.
