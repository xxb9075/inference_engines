---
description: Cut a versioned release via PR, then tag and publish. Use when main is stable and a new version is ready to ship.
allowed-tools: Bash, Read, Edit
---

Cut a versioned release: update changelog, open a release PR, tag, and publish.

**Runs**: `git tag vX.Y.Z && git push origin vX.Y.Z && gh release create vX.Y.Z --generate-notes`
**Output**: A tagged GitHub release.
**Use when**: Main is stable and a new version is ready to ship.

## Steps

### Pre-release
1. Clean working tree: `git status`
2. Up to date with remote: `git fetch --prune && git status -sb`
3. Run {workspace} pre-release checks (see [reference.md](reference.md))
4. Decide version: patch / minor / major

### Changelog
Update `CHANGELOG.md` — see format in [reference.md](reference.md).

### Release PR (never commit directly to main)
```bash
git checkout -b release/vX.Y.Z
git add CHANGELOG.md && git commit -m "[release] vX.Y.Z"
git push -u origin HEAD
gh pr create --title "[release] vX.Y.Z" --body "Release vX.Y.Z"
```

### Tag and Publish (after PR merge)
```bash
git checkout main && git pull origin main
git tag vX.Y.Z && git push origin vX.Y.Z
gh release create vX.Y.Z --generate-notes
```

## Rules

- Always release via PR — never commit directly to `main`
- See [reference.md](reference.md) for versioning scheme and changelog format
