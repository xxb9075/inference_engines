# Release — Project Reference
# Workspace: inference_engines

## Status
No release is planned. This is a study repository: it has no `CHANGELOG.md`, no tags, and no published package. Confirm with the user before the first run of this skill.

## Versioning
The version is the static field `version` in the root `pyproject.toml` (`0.1.0`). If a release is wanted, change it with `uv version --bump patch|minor|major`, never by hand.
Version format: `vX.Y.Z`

## Pre-release checks
```bash
uv run ruff check . && uv run ruff format --check . && uv run pyright && uv run pytest
git submodule status        # no line may start with `+` (a pin that differs from the checkout)
```

## Changelog format
Add an entry at the top of `CHANGELOG.md` (create the file at the first release):
```
[YY/MM/DD] vX.Y.Z: topic1 [PR #N](url), topic2 [PR #N](url)
```
