---
name: setup_python
description: Scaffold a new Python project with uv + the standard format/lint/test/type toolchain (ruff, pytest, pyright) and the matching VS Code setup. Use when starting a fresh Python package. Arg `lib`/`library` → `uv init --lib`; default (no arg / `app`) → application.
allowed-tools: Bash, Read, Edit, Write
---

Scaffold a uv Python project with ruff (format + lint), pytest (test), pyright (type-check), and a VS Code setup that runs the same tools with the same configuration. Self-contained and project-independent: run it in any new/empty directory.

**Runs**: `uv init [--lib] && uv add <runtime> && uv add --dev ruff pytest pyright` + config + `.vscode/`.
**Output**: A uv project with `pyproject.toml` (deps + `[tool.ruff]`, `[tool.pyright]`, `[tool.pytest.ini_options]`), one starter test, `.vscode/settings.json`, `.vscode/extensions.json`, and a git repo, ready to commit.
**Use when**: Starting a new Python package from scratch.

## Steps

1. **Pick the layout** from the argument: default/`app`/none → `uv init <name>` (application). Inside an existing empty dir, use `uv init [--lib] .`; `lib`/`library` → `uv init --lib <name>` (importable `src/<name>/` package). `uv init` creates `pyproject.toml`, `.python-version`, `README.md`, `.gitignore` (ignores `.venv`), the starter code (`main.py` for an application, `src/<name>/__init__.py` for a library), and runs `git init` when the directory is not already in a git repo.

2. **Runtime deps** — add only what is actually needed (ask if unsure): `uv add numpy`. A uv environment has no `pip`: install with `uv add`, and use `uv pip` only for a one-off look.

3. **Dev toolchain** — the format/lint/test/type tools in one command:
   ```bash
   uv add --dev ruff pytest pyright
   ```

4. **Tool config** — append to `pyproject.toml` (config tables, not deps — safe to edit). Pylance in VS Code reads `[tool.pyright]` too, so the editor and `uv run pyright` report the same errors. Without that table, pyright uses `standard` and Pylance uses `off`.
   ```toml
   [tool.ruff]
   line-length = 120

   [tool.ruff.lint]
   extend-select = ["I", "UP", "B", "SIM"]

   [tool.pyright]
   include = ["main.py", "tests"]      # library: ["src", "tests"]
   exclude = ["**/.venv", "**/__pycache__"]

   [tool.pytest.ini_options]
   testpaths = ["tests"]
   pythonpath = ["."]                  # application only: tests import main.py from the root
   ```

5. **Starter test** — pytest exits with code 5 when it collects no test, so the scaffold gets one. Application: `tests/test_main.py` imports `main` and checks one thing it does. Library: `tests/test_<name>.py` imports the package and checks one public function.

6. **VS Code** — write `.vscode/settings.json` and `.vscode/extensions.json`. The editor uses the tools in `.venv`, so a save gives the same result as the checks in step 7.
   ```jsonc
   // .vscode/settings.json
   {
   	"python.defaultInterpreterPath": "${workspaceFolder}/.venv/bin/python",
   	"[python]": {
   		"editor.defaultFormatter": "charliermarsh.ruff",
   		"editor.formatOnSave": true,
   		"editor.codeActionsOnSave": { "source.organizeImports.ruff": "explicit" }
   	},
   	// Use ruff from .venv, the version in uv.lock, not the copy that the extension brings.
   	"ruff.importStrategy": "fromEnvironment",
   	// Ruff is the linter. Pylance reads [tool.pyright], the Test Explorer reads [tool.pytest.ini_options].
   	"pylint.enabled": false,
   	"python.testing.pytestEnabled": true,
   	"autoDocstring.docstringFormat": "google"
   }
   ```
   ```json
   // .vscode/extensions.json
   {
   	"recommendations": [
   		"ms-python.python",
   		"ms-python.vscode-pylance",
   		"ms-python.debugpy",
   		"charliermarsh.ruff",
   		"njpwerner.autodocstring"
   	]
   }
   ```
   Put the type, lint, and test settings in `pyproject.toml`, never in `python.analysis.*` or `ruff.*` settings: Pylance ignores `python.analysis.*` type settings when it finds `[tool.pyright]`, and the command-line tools never read `.vscode/`.

7. **Verify** the toolchain is clean on the scaffold:
   ```bash
   uv run ruff check . && uv run ruff format --check . && uv run pyright && uv run pytest -q
   ```

## Rules

- **uv only** — `uv add` / `uv add --dev`. Never hand-edit `pyproject.toml` deps (config tables like `[tool.ruff]` are fine).
- **One home per setting** — tool behaviour in `pyproject.toml`, editor behaviour (interpreter, format on save, extensions) in `.vscode/`.
- Self-contained: no dependency on any external repo or path.
- Stop after scaffolding — do **not** commit. Report the layout, deps, and that it's ready to commit.
