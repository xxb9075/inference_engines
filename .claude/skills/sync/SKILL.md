---
name: sync
description: Sync local main with origin and rebase the current feature branch onto it. Use at the start of a work session, or before /push when main has advanced.
allowed-tools: Bash, Read
---

Bring local main up to date with origin, then rebase the current feature branch onto it.

**Runs**: `git fetch --prune`, fast-forward main, `git rebase main`
**Output**: Current feature branch rebased onto latest main; stale remote tracking refs pruned; a read-only report of other local branches now behind main.
**Use when**: Starting a session after teammates merged PRs, or before `/push`/`/pr` when main has advanced.

## Steps

1. Guard: `git status --short` — if uncommitted changes exist, stop and tell the user to `/commit` first. Do not auto-stash.

2. `git fetch origin --prune` — updates tracking refs, removes refs for deleted remote branches.

3. Note the starting branch and whether its upstream is gone:
   ```bash
   git rev-parse --abbrev-ref HEAD        # the branch we're on
   git branch -vv | grep ': gone]'        # branches whose remote was deleted (= merged)
   ```
   A branch shows `: gone]` after its PR squash-merged and the remote branch was deleted. Squash merge preserves all content on main, so a gone branch has no unique value.

4. Fast-forward main:
   ```bash
   git checkout main && git merge --ff-only origin/main && git checkout -
   ```
   Use `--ff-only` — if main diverged, stop and report instead of creating a merge commit. (`git checkout -` returns to the starting branch; skip the return hop if the starting branch is about to be deleted in step 5/6.)

5. Decide based on the **starting** branch:
   - **Was on `main`** → nothing more; fetch + fast-forward + prune only.
   - **Was on a feature branch whose upstream is gone (merged)** → that branch is done. Switch to main and delete it:
     ```bash
     git checkout main
     git branch -D <merged-branch>
     ```
     End on `main`.
   - **Was on a live feature branch (upstream not gone, or never pushed)** → rebase and stay on it:
     ```bash
     git rebase main
     ```
     On conflict: stop, list conflicting files, tell the user to resolve and run `git rebase --continue`. Never auto-resolve. End on the feature branch.

6. **Delete other merged branches** — any *non-current* local branch with a `: gone]` upstream:
   ```bash
   git branch -vv | grep ': gone]' | grep -v '^\*' | awk '{print $1}' | xargs -r git branch -D
   ```

7. **Stale-branch report** — after main is advanced, list every *other* live local branch (skip `main` and the current branch) that is now behind the new main, so the user can follow up with a per-branch rebase. Do **not** rebase them here — this is read-only:
   ```bash
   cur=$(git rev-parse --abbrev-ref HEAD)
   for b in $(git for-each-ref --format='%(refname:short)' refs/heads/ | grep -vxE "main|$cur"); do
     behind=$(git rev-list --count "$b..main")
     ahead=$(git rev-list --count "main..$b")
     [ "$behind" -gt 0 ] && echo "$b: $behind behind / $ahead ahead of main (tip $(git rev-parse --short "$b"))"
   done
   git stash list   # note any stashes; they branched off old main and are untouched
   ```
   Present each stale branch with its tip sha so the user can reply e.g. "rebase <tip> / branch <name> onto new main". Say "all other branches up to date" when the loop prints nothing. Stashes: report their existence only — never auto-pop or rebase them.

8. Report: final branch, commits ahead of main, anything rebased, branches deleted, refs pruned, plus the step-7 stale-branch list (or "all other branches up to date").

## Rules

- See [reference.md](reference.md) for project-specific branch conventions and rebase-vs-merge policy.
- **Never** rebase if a PR is still open on the branch — offer `git merge main` instead. (A *merged* branch is a different case: it's deleted, not rebased.)
- **Never** use `--force` at any step.
- The merged-branch cleanup uses `-D`: squash merges never satisfy git's `-d` merged-check, but the content is provably on main.
