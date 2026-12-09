# Sync — Project Reference
# Workspace: inference_engines

## Branch conventions

- Feature branches: `{type}/{short-name}` — e.g. `notes/kv_cache`, deleted on the remote after the PR merges
- `main` is always the latest stable state
- Policy: local branches whose remote tracking ref is pruned (merged PR) are deleted automatically — squash merge preserves all content on main, so the local copy has no unique value. The current branch is never deleted.

## Rebase vs merge decision table

| Situation | Action |
|-----------|--------|
| Feature branch not yet pushed | Rebase — keeps history linear for the future PR |
| Feature branch pushed, no PR open | Rebase + force-push (via `/push`) |
| Feature branch pushed, PR open | `git merge main` — don't rewrite history reviewers already saw |
| Already on main | Fetch + fast-forward + prune only |

## Submodule awareness

The root has four submodules in `engines/`. `/sync` works on the root only: `git fetch --prune` and the rebase never move a submodule checkout. After the sync, run `git submodule status`. A line that starts with `+` means that main now pins a different commit of that engine. Report it and let the user run `git submodule update`. The checkout of an engine can hold a `study/` branch with local work.

To follow the original project of an engine, use `/pull_upstream`, not `/sync`.

## Squash-and-merge convention

All PRs are squash-merged. A rebase of a feature branch onto main after a merge is safe and expected.
