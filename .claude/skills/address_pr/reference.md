# address_pr — Project Reference
# Workspace: inference_engines

## Default repo per working directory
| Working directory | Default repo |
|---|---|
| repository root, `doc/`, `topics/`, and our files in `engines/{engine}/` | `xxb9075/inference_engines` |
| `engines/{engine}/{engine}/` | `xxb9075/{engine}` (the fork) |

## Lint + test commands
From the repository root:
```bash
uv run ruff check . --fix && uv run ruff format . && uv run pyright && uv run pytest
```
`pytest` exits with code 5 while no topic has a test. Treat code 5 as a pass until the first test exists.

## Commit skill
Use `/commit` for semantic batching — never raw `git commit`.

## gh note
A push and a reply need the account `xxb9075`. Check `gh auth status` first. If the active account is a different one, stop and ask the user.
