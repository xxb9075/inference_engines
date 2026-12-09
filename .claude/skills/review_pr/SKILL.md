---
description: Fetch and summarize review comments for a pull request. Use when you want to see what is unresolved on any PR — yours or someone else's.
allowed-tools: Bash, Read
---

Fetch all review comments for a pull request and produce an actionable summary.

**Runs**: `gh api` to pull PR metadata, review threads, and comments
**Output**: Grouped summary of unresolved vs resolved threads + action items list
**Use when**: You want to triage PR feedback before addressing it, or review someone else's PR.

## Arguments

- PR number is required: passed as the argument to this skill (e.g. `/review_pr 4` or `/review_pr 4 <owner>/<repo>`)
- If no repo is specified, default to the repo for the current working directory (see [reference.md](reference.md))
- Parse `owner/repo` and `number` from the argument

## Steps

1. Fetch PR metadata to determine author, title, branch, state:
   ```bash
   GIT_CONFIG_NOSYSTEM=1 gh api repos/<owner>/<repo>/pulls/<number> \
     --jq '{number, title, url, state, author: .user.login, branch: .head.ref, base: .base.ref}'
   ```

2. Check if you are the author (compare against the GitHub user in [reference.md](reference.md)). This determines the summary framing:
   - **Your PR**: focus on what reviewers want you to fix
   - **Others' PR**: focus on what you should comment on or approve

3. Fetch inline review threads via GraphQL (gives resolution status):
   ```bash
   GIT_CONFIG_NOSYSTEM=1 gh api graphql -f query='
   {
     repository(owner: "<owner>", name: "<repo>") {
       pullRequest(number: <number>) {
         reviewThreads(first: 50) {
           nodes {
             id
             isResolved
             comments(first: 10) {
               nodes { path line body author { login } createdAt }
             }
           }
         }
       }
     }
   }'
   ```

4. Fetch review-level (PR-level) comments — overall approval/change-request text:
   ```bash
   GIT_CONFIG_NOSYSTEM=1 gh api repos/<owner>/<repo>/pulls/<number>/reviews \
     --jq '.[] | select(.body != "") | {state, body, user: .user.login, submitted_at}'
   ```

5. Fetch issue-level comments (general PR discussion, not inline):
   ```bash
   GIT_CONFIG_NOSYSTEM=1 gh api repos/<owner>/<repo>/issues/<number>/comments \
     --jq '.[] | {id, body, user: .user.login, created_at}'
   ```

6. Produce summary in the format below.

## Output Format

```
## PR #<number>: <title>
Repo: <owner>/<repo> | Branch: <branch> → <base>
Author: <author> | State: <state>
URL: <url>

---

### Unresolved threads (<N>)

**[1] <path>:<line> — <reviewer>**
> <comment body>

**[2] ...**

### Resolved threads (<N>) — no action needed
- <path>:<line> (<reviewer>)
- ...

### Review-level feedback
- <APPROVED|CHANGES_REQUESTED> by <reviewer>: "<body>"

### General comments
- <reviewer>: "<body>"

---

### Action items
- [ ] #1 (<path>:<line>): <one-line task — what to fix>
- [ ] #2 ...
```

**If you are the PR author**: end with "Paste the action items above to your coding agent to address them in order."

**If you are reviewing someone else's PR**: replace "Action items" with "Review notes" and frame each item as feedback to give ("Consider renaming X", "This will break if Y").

## Rules

- Unresolved threads: show full body
- Resolved threads: one line each (path:line + reviewer), no body
- If 0 unresolved threads: say "All threads resolved — no action needed"
- Do NOT make any code changes
- Do NOT resolve threads or post comments unless explicitly asked

## Project-specific config
See [reference.md](reference.md) for default repos and owner.
