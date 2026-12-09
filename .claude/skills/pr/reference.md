# PR — Project Reference
# Workspace: inference_engines

## GitHub account
The pull request belongs to `xxb9075/inference_engines`. `gh` must act as `xxb9075`. Check with `gh auth status`. If the active account is a different one, stop and ask the user to run `gh auth switch --user xxb9075` (after a first `gh auth login` for that account).

## Before opening PR

`/push` already ran the local checks. Run them again only if the branch was not pushed yet:

```bash
uv run ruff check . && uv run ruff format --check . && uv run pyright && uv run pytest
```

## CI gates

None. The repository has no workflow in `.github/`. The local checks are the only gate.

## PR body template
```bash
gh pr create --title "[type] title" --body "$(cat <<'BODY'
# Summary

- bullet1
- bullet2

# Key files / changes
- `topics/{topic}/doc/{topic}.md`
- `topics/{topic}/src/{module}.py`

# Test plan

- [ ] Python: ruff + pyright + `uv run pytest` pass
- [ ] Notes: each engine citation checked at the pinned commit; each number names its run
- [ ] Engine tests (only if code that talks to a server changed): `uv run pytest -m engine` pass
BODY
)"
```

## PR title types
`notes` / `feat` / `fix` / `refactor` / `docs` / `test` / `chore` / `release`
