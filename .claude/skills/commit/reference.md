# Commit — Project Reference
# Workspace: inference_engines

## Identity
This repository belongs to the GitHub account `xxb9075`. Before the first commit of a clone, check that `git config user.email` is the address of that account. Stop and ask the user when it is not.

## Branch naming
`{type}/{short-name}` — e.g. `notes/kv_cache`, `notes/vllm_map`, `feat/kv_cache_parity`

## Commit types
`notes` / `feat` / `fix` / `refactor` / `docs` / `test` / `chore` / `release`

- `notes` — a topic note, an engine architecture note, or a module study note (the `doc/` directory of a topic or an engine), with its figures and records
- `feat` / `fix` / `refactor` / `test` — our code in a `src/` or `test/` directory of a topic or an engine
- `docs` — README, `CLAUDE.md`, `architecture.md`, `todo.md`, skill references
- `chore` — a move of a submodule pin, an `env/install.sh`, tool configuration

## Semantic batches
- One topic or one engine per commit: the note, the code, and the tests of one `topics/{topic}/` directory can go together.
- A commit inside `engines/{engine}/{engine}` is not a commit of this repository. It follows the rules of the original project (`engines/CLAUDE.md`, Change and contribute).
- A move of a submodule pin is its own commit. Its body names the engine, the old and the new short sha, and the notes that were checked again.
- Fold `doc/todo.md` into the commit of the work that it reports. Never commit it alone.
- Never stage a change inside a submodule from the root. A change of engine code is a commit in `engines/{engine}/{engine}`, on a `study/{topic}` branch (`engines/CLAUDE.md`).

## Pre-commit checks (format only — fast; type-check and tests run at `/push`)

**Python** — configuration in the root `pyproject.toml` (line-length 120; rules I, UP, B, SIM; `engines/{engine}/{engine}`, `engines/*/env`, `archive/` excluded):
```bash
uv run ruff check . --fix && uv run ruff format .
```
**Shell scripts** (`engines/*/env/install.sh`):
```bash
bash -n engines/*/env/install.sh
```
**C and C++** — only our code in a `src/` or `test/` directory that has its own `.clang-format` (the `setup_c_cpp` skill), never `engines/{engine}/{engine}`. After `git add`, format the staged lines, then look at the result and stage it again:
```bash
git clang-format && git diff
```
**Notes** — the linter of the `asd-ste100` user skill, on each note that changed:
```bash
python ~/.claude/skills/asd-ste100/scripts/ste-lint.py <file>
```
