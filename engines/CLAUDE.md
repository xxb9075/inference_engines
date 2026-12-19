## Overview

`engines/` holds the four inference engines that this repository studies, tracks, and changes. Every engine directory has the same layout, and this file is the rule set for all of them. An engine directory has no `CLAUDE.md` of its own. `{engine}/` (e.g. `vllm/vllm/`) is the complete project of the engine as a git submodule of our fork: its source, its own tests, its own docs. `env/` is the environment that runs that source. The other three directories are ours and follow the project template: `doc/` for the notes, `src/` for our scripts, `test/` for our tests. The pin of a submodule is the commit that every note cites, so a pin moves only on purpose.

## Structure

```
engines/{engine}/
├── {engine}/             # the submodule: a fork that the GitHub account xxb9075 owns
├── env/                  # install.sh, requirements.frozen.txt, .venv and build/ (both gitignored)
├── doc/                  # our notes
│   ├── architecture.md   # the engine as a whole: the path of one request, how we build and run it, its modules
│   ├── {module}.md       # one study note per module of the engine that we study (e.g. scheduler.md)
│   └── figures/, records/
├── src/                  # our scripts that import or drive this engine
└── test/                 # our tests: test_*.py against a running server of this engine
```

`engines/conftest.py` holds the pytest fixture `engine_base_url` that the tests of every engine share. Nothing else sits at the top of an engine directory. Create `doc/`, `src/`, `test/`, and each file in them when the first content exists.

| Engine | Fork (`origin`) | Original project (`upstream`) | Branch | Core language | Environment |
|---|---|---|---|---|---|
| `vllm` | `xxb9075/vllm` | `vllm-project/vllm` | `main` | Python, with CUDA and C++ in `csrc/` and Rust in `rust/` | Python 3.12 managed by uv, vLLM editable with the compiled extensions of its wheel, CLI `engines/vllm/env/.venv/bin/vllm` |
| `sglang` | `xxb9075/sglang` | `sgl-project/sglang` | `main` | Python in `python/sglang/`, with Rust in `rust/` and `sgl-router/` | not built |
| `llama.cpp` | `xxb9075/llama.cpp` | `ggml-org/llama.cpp` | `master` | C and C++ in `src/` and `ggml/`, built with CMake | CMake builds `env/build/cuda` and `env/build/cpu`, with the CUDA toolkit from pip in `env/.venv`. The Python of `env/.venv` runs the conversion scripts. CLI `engines/llama.cpp/env/build/cuda/bin/llama-server` |
| `DeepInfer` | `xxb9075/DeepInfer` | `deepseek-ai/DeepInfer` | `main` | Python in `deepinfer/`, with C++ in `csrc/` | none. The hardware of the study machines is not supported. |

The environments in the table exist on the Linux workstation only (`doc/architecture.md`, decision 24). The MacBook Pro has no engine environment yet. `git submodule status` prints the pinned commit of each engine. `vllm` and `llama.cpp` have content today. Each has `doc/architecture.md` (the usage part), `src/`, and `test/`. What each engine is for is in `doc/architecture.md` (Core Modules, Engines).

`DeepInfer/DeepInfer/vendor/` holds six nested submodules (FlashMLA, DeepGEMM, DeepEP, DeepSelect, and two Ascend variants). A recursive clone (`--recurse-submodules`) initializes them. Use one only when a note needs its code.

## Rules

### Notes (`doc/`)

- **One architecture note, then one study note per module.** `architecture.md` is about the engine as a whole: the path of one request, how we build and run it (`## Usage`), and the list of its modules. `{module}.md` studies one module in depth (e.g. `scheduler.md`). There is no other kind of note.
- **A note holds the present state.** It has no dated log. Git holds the history.
- **Structure here, techniques in `topics/`.** A note of an engine explains its processes, the path of a request, a module, how to run and measure it. How the engine implements one technique (KV cache, an attention variant) goes to `## Implementation in Inference Engines` of the topic note, and the study note of the module links to it.
- **The map comes first.** `## Architecture` of `architecture.md` follows one request end to end. Each module study note and each engine section of a topic note starts from one box of that map.
- **Figures and records are in `doc/figures/` and `doc/records/`.** Git ignores the `raw/` directory of a record.
- **The note skeletons and the writing rules are in `doc/CLAUDE.md`.**

### Source (`{engine}/{engine}/`)

- **Read-only by default.** Do not edit, format, or lint code in a submodule as part of other work. The root tools exclude `engines/{engine}/{engine}`.
- **Cite at the pin.** A claim about engine code gives the path from the submodule root with a line number, and the note header gives the commit.
- **Manage a submodule only with the commands of git.** `git submodule` adds, updates, and removes one. `git mv` moves one, and it updates `.gitmodules` and the link to the git data of the submodule. Never edit `.gitmodules` or `.git/modules/` by hand, and never move the directory of a submodule with `mv`.
- **The root pins a release tag of the original project.** A project without releases (DeepInfer) pins a commit of its default branch. Never stage a pin that points to a branch of ours. A reader must find the pinned commit in the original project, and the fork must have the tag.
- **Move a pin as its own change.** Use the `pull-upstream` skill to see what changed. After the move, build the environment of that engine again and check the citations of its notes in `engines/` and in `topics/`.
- **The agent files of the original project win inside a submodule.** `vllm/vllm`, `llama.cpp/llama.cpp`, and `sglang/sglang/docs` carry their own `CLAUDE.md` or `AGENTS.md`. Follow them for work inside that tree.

After a new clone of this repository, each submodule needs its second remote and the tags. The forks carry no tags, and vLLM takes its version from the tags.

```bash
git submodule update --init
git -C engines/vllm/vllm remote add upstream https://github.com/vllm-project/vllm.git
git -C engines/sglang/sglang remote add upstream https://github.com/sgl-project/sglang.git
git -C engines/llama.cpp/llama.cpp remote add upstream https://github.com/ggml-org/llama.cpp.git
git -C engines/DeepInfer/DeepInfer remote add upstream https://github.com/deepseek-ai/DeepInfer.git
git submodule foreach 'git fetch upstream --tags'
```

### Official documentation

- **Read the official documentation of an engine first.** Read it before you plan study material for the engine. It names the features, the commands, and the terms of the project.

  | Engine | Site | Start with | At the pin |
  |---|---|---|---|
  | `vllm` | https://docs.vllm.ai/en/latest/ | https://docs.vllm.ai/en/latest/usage/, https://docs.vllm.ai/en/latest/contributing/ | `vllm/vllm/docs/` |
  | `llama.cpp` | https://github.com/ggml-org/llama.cpp (no other site) | `README.md`, `docs/build.md`, `tools/server/README.md` | `llama.cpp/llama.cpp/docs/` |
  | `sglang` | https://docs.sglang.io/ | the Get Started pages | `sglang/sglang/docs/` |

- **The sites show the newest code, not the pin.** A claim of a note still cites `path:line` in the submodule at the pin. When the `docs/` directory of the submodule covers the subject, use it, because it matches the pin.

### Our code (`src/`)

- **A script here is about this engine.** It imports the engine, drives its CLI, or sends requests to its server (e.g. `vllm/src/offline_generate.py`). An experiment of a topic that runs on this engine only also lives here, and the topic note links to it. Our own implementation of a technique and a comparison of several engines go to `topics/{topic}/src/`.
- **Run it with the Python of the engine.** The root environment does not have the packages of an engine.

  ```bash
  CUDA_VISIBLE_DEVICES=1 engines/vllm/env/.venv/bin/python engines/vllm/src/offline_generate.py
  ```

- **Never copy engine code into `src/`.** A change to the engine is a branch of the fork (see "Change and contribute").
- **Keep a script short and single-purpose**, with type hints and a docstring that gives its run command. The code rules of `topics/CLAUDE.md` apply.
- **Format, lint, and types come from the root** (`uv run ruff format .`, `uv run ruff check .`, `uv run pyright`). pyright resolves the imports of `vllm/src` from `vllm/env/.venv`, so that environment must exist. A new engine with a `src/` needs its own `executionEnvironments` entry in the root `pyproject.toml`.

### Our tests (`test/`)

- **The root pytest runs them, in the root environment.** A test file is `test/test_*.py`. It never imports the engine. A check that needs the Python API of the engine is a script in `src/`.
- **A test talks to a running server over HTTP.** It has `@pytest.mark.engine` and uses the fixture `engine_base_url` of `engines/conftest.py`. The fixture reads the environment variable `ENGINE_BASE_URL` and skips the test when it is absent. The default `uv run pytest` deselects the marker. A test never starts a server itself. The general rules for tests are in `topics/CLAUDE.md`.

  ```bash
  ENGINE_BASE_URL=http://127.0.0.1:8000 uv run pytest -m engine engines/vllm
  ```

- **The tests of an engine itself are its own.** They live in the `tests/` directory of the submodule and run with the Python of `env/.venv`. `install.sh` does not install the test dependencies of an engine. Add them to the script when a change needs them.

### Track

- **`pull-upstream` makes the digest.** Each run reports, for each engine: the commit range since the pin, the merged and pending pull requests, the issues, and what is relevant for the study. The digest is an answer in the session. No file stores it, because GitHub holds the history of the project.
- **Keep only what needs an action.** A pull request or an issue that we follow becomes a task in `doc/todo.md` with its link. A change that touches a module that we studied is checked in the study note of that module.
- **A digest does not move the pin.** The digest recommends a move or not. The user decides.

### Change and contribute

A change to the code of an engine is always a branch of the fork inside the submodule. The vLLM environment installs `vllm/vllm/` as editable, so the checked-out branch is the code that runs.

| Kind | Branch | Starts from | Leaves the fork |
|---|---|---|---|
| A change for study (a print, a counter, an experiment) | `study/{topic}` | the pin | never |
| A contribution to the original project | the name that the original project asks for | `upstream/<default branch>`, fetched new | as a pull request from `xxb9075/{engine}` |

- **Never commit to `main` or `master` of a fork.** The default branch only follows the original project.
- **A quick edit without a branch is allowed during a study session.** Revert it, or move it to a `study/{topic}` branch, before the session ends.
- **Return to the pin when the work stops.** `git submodule update engines/{engine}/{engine}` checks the pin out again. `git -C engines/{engine}/{engine} status --short` must then print nothing.
- **A contribution follows the rules of its project, not the rules of this repository.** Read them before the first change. They include rules on AI assistance that differ from the root rule of this repository:

  | Engine | Read first | Rules that differ from ours |
  |---|---|---|
  | `vllm` | `AGENTS.md`, `docs/contributing/README.md`, `docs/contributing/agent-workflow.md` | Each commit needs `Signed-off-by` (`docs/contributing/README.md:193`). A pull request states that AI assistance was used (`docs/contributing/agent-workflow.md:77`). The human submitter reviews every changed line and runs the tests (`AGENTS.md:45`). |
  | `llama.cpp` | `AGENTS.md`, `CONTRIBUTING.md` | A commit uses the trailer `Assisted-by` (`AGENTS.md:14`). The pull request template has a field "AI usage disclosure" (`AGENTS.md:17`). |
  | `sglang` | `.github/pull_request_template.md` | not read yet |
  | `DeepInfer` | `CONTRIBUTING.md` | not read yet |

- **Commit, push, and the pull request are user-triggered**, as everywhere in this repository. A pull request to an original project needs the `gh` login of `xxb9075`.
- **Record the change in the study note of the module that it touches** (`## Experiment`): the branch, its commit, the test command, and the result. A change that tests a technique is recorded in the note of the topic.

The contribution flow, not exercised yet:

```bash
git -C engines/vllm/vllm fetch upstream
git -C engines/vllm/vllm switch -c <branch> upstream/main
# edit and test; build the environment again if build inputs changed since the pin
git -C engines/vllm/vllm push -u origin <branch>
gh pr create --repo vllm-project/vllm --head xxb9075:<branch>
git submodule update engines/vllm/vllm        # back to the pin
```

### Environment (`env/`)

- **One script builds one environment.** `env/install.sh` is the only procedure. A dependency of an engine is never added by hand to its `.venv`, and an engine is never added to the root project.
- **Follow the install that the engine documents**, and cite the document in the script header. Use `uv venv --managed-python` and `uv pip install`, so that no environment depends on the conda or system Python.
- **Install the engine as editable from the submodule** when the engine supports it, so that the code that runs is the code that the notes cite.
- **A compiled engine builds with CMake into `env/build/{variant}`**, one directory per configuration: `cuda` and `cpu` from `install.sh` are the builds that we measure, and `vscode` is the debug build of the editor. The parts of its toolchain that pip provides (e.g. the CUDA toolkit) go into `env/.venv`, so that the build does not depend on a system toolkit.
- **Build again after a pin moves.** The compiled parts of an environment belong to one commit of the engine.
- **Run by path, do not activate.** Call `engines/{engine}/env/.venv/bin/{cli}` or `engines/{engine}/env/build/{variant}/bin/{program}` from the repository root. The shell then keeps the root environment for `uv run`.
- **Select the GPU explicitly** on the workstation with `CUDA_VISIBLE_DEVICES`. GPU 0 drives the desktop. GPU 1 is free.
- **Stop a server when the task ends.** vLLM takes almost all memory of its GPU by default, so a server that stays up blocks the next run.

## Document reference

- [../doc/architecture.md](../doc/architecture.md): decisions 2, 3, 5 to 7, 10 to 15, 18, and 21
- [../doc/CLAUDE.md](../doc/CLAUDE.md): the skeletons of the engine architecture note and of the module study note
- [vllm/doc/architecture.md](vllm/doc/architecture.md): the vLLM build, the serve command, offline inference, and the measured startup
- [llama.cpp/doc/architecture.md](llama.cpp/doc/architecture.md): the llama.cpp builds, the serve command, the GGUF file, and the measured startup
- [../doc/implementation/git_workflow.md](../doc/implementation/git_workflow.md): the commands of a pin move. The monitor list and the digest rules are in the local reference of `pull-upstream` (`.claude/skills/`, gitignored)
