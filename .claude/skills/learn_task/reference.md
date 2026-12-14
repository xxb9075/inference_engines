# learn_task: Project Reference
# Workspace: inference_engines (`{workspaceFolder}`)

This file is a routing map. It says where each artefact of a task lives and which rule file and which skill own it. It copies no rule and holds no status.

## Task sources

| Source | How the task enters |
|---|---|
| A section or a task line of `doc/todo.md` | Use the line as it is. The section heading names the home. |
| A subject that the user gives in words | Propose the task line and its section, in the format of `doc/CLAUDE.md` (Task management). Add it with `update_todo` after the user agrees. |

The unit of one run is one walkthrough with one video: a section of `doc/todo.md` with the tasks that the user names. Other tasks of the section stay planned. A change to a finished video is not a run of this skill. The user asks for it, or uses `teach_videolize`.

## Homes

"One home per subject" of the root `CLAUDE.md` decides the home. Read the rule file of the home before the first write.

| The task is about | Note that it fills | Rule files | Code and tests |
|---|---|---|---|
| An engine as a whole: how to run it, the path of one request, the list of its modules | `engines/{engine}/doc/architecture.md` | `engines/CLAUDE.md`, `doc/CLAUDE.md` (Engine architecture) | `engines/{engine}/src/`, `engines/{engine}/test/` |
| One module of an engine | `engines/{engine}/doc/{module}.md`, and its entry in `## Core Modules` of the architecture note | `engines/CLAUDE.md`, `doc/CLAUDE.md` (Module study note) | `engines/{engine}/src/`, `engines/{engine}/test/` |
| A technique or a model architecture | `topics/{topic}/doc/{topic}.md` | `topics/CLAUDE.md`, `doc/CLAUDE.md` (Topic note) | `topics/{topic}/src/`, `topics/{topic}/test/` |
| A technique as one engine implements it | `### [Engine]` of the topic note. The study note of the module links to it. | all of the above | the script that drives one engine is in `engines/{engine}/src/`, and the record stays with the topic (`doc/architecture.md`, decision 21) |

A task that reads an engine starts from the official documentation of that engine: the sites and the rule for the pin are in `engines/CLAUDE.md` (Official documentation). Use it to scope the task and to name the features. Cite the code at the pin, not the site.

A task for both an engine and a topic has the topic as its home. Its walkthrough and its video then use the order of a topic note: the theory comes before the engine.

## Artefacts

| Artefact | Place | Git | Owner of its rules | Skill that makes it |
|---|---|---|---|---|
| Note, or a part of one | see "Homes" | tracked | `doc/CLAUDE.md` | `mental_model` for the map, `teach` for a mechanism, `teach_ai_kernel` for one operator, `teach_ai_system` for a whole workload |
| Figure | `doc/figures/` of the home | tracked | `.claude/skills/teach_visualize/reference.md` | `teach_visualize` |
| Script, probe, implementation | `src/` of the home | tracked | `engines/CLAUDE.md` (Our code), `topics/CLAUDE.md` (Code) | none: the code cycle of the root `CLAUDE.md` |
| Test | `test/` of the home | tracked | `engines/CLAUDE.md` (Our tests), `topics/CLAUDE.md` | none |
| Measurement under a protocol | `doc/records/` of the home: `record.json` tracked, `raw/` ignored | partly | `doc/architecture.md`, decision 19 | `profile_ai`, `evaluate_ai_parity` |
| Raw output of an experiment | `doc/videos/<slug>/artifacts/` of the home, with `commands.md` | ignored | `.claude/skills/teach_videolize/reference.md` | this skill, step 3 |
| Output that a test compares against | `test/data/` of the home, a small file | tracked | the rules of the test | this skill, step 5 |
| Walkthrough | `doc/walkthrough/{section}.md` | ignored | `doc/CLAUDE.md` (Walkthrough) | this skill, step 6 |
| Video plan | `doc/videos/<slug>/storyboard.md`, `script.txt` | ignored | `.claude/skills/teach_videolize/reference.md` | `teach_videolize`, steps 1 to 5 |
| Video, slides, handover | `doc/videos/<slug>/handover/` | ignored | the same | `teach_videolize`, steps 6 to 9 |

`<slug>` is the name of the walkthrough without its extension (e.g. `vllm_structure.md` gives `vllm_structure`).

## How the artefacts share one capture

- A probe or a script that gives a number of the note lives in `src/` of the home. The note cites its command and the date of the run.
- The capture script of the video project (`artifacts/capture.sh`) calls those scripts. It writes each output to `artifacts/` one time. The note and the video read the same files.
- A probe that only the video needs can stay next to `capture.sh`.
- `src/` and `test/` are tracked, so each probe and each test stays. An intermediate result stays in `artifacts/` of the video. It moves to `test/data/` only when a test reads it.
- A measurement under a fixed protocol also gets a record in `doc/records/`, and the note links to the record.
- A run checks each code location of the running example before a document cites it. The file that proves it is in `artifacts/`.

## Commands

| Goal | Command or place |
|---|---|
| Run a script that imports vLLM | `CUDA_VISIBLE_DEVICES=1 engines/vllm/env/.venv/bin/python engines/vllm/src/{script}.py` (`engines/CLAUDE.md`, Our code) |
| Run code of a topic | `uv run python -m topics.{topic}.src.{module}` from the repository root |
| Format, lint, types, tests of our code | `uv run ruff format .`, `uv run ruff check .`, `uv run pyright`, `uv run pytest` |
| Tests against a running server | `engines/CLAUDE.md` (Our tests) |
| Lint the prose | `python ~/.claude/skills/asd-ste100/scripts/ste-lint.py <file>` |
| Model and revision of the running example | `models/catalog.toml`, `doc/implementation/models.md` |
| Debug configs that a walkthrough step names | `engines/{engine}/.vscode/launch.json` |
| The pinned commit of an engine | `git submodule status` |

## Gates of this repository

- **GPU.** Use GPU 1 (`CUDA_VISIBLE_DEVICES=1`). Stop each server that the run started (`engines/CLAUDE.md`, Environment).
- **Measurement under a protocol.** `profile_ai` shows its plan and waits. A baseline that the user holds back stays held back.
- **Engine source.** `engines/{engine}/{engine}` is read-only. A probe wraps a function from outside. A change to an engine is a `study/{topic}` branch, and it is a task of its own.
- **Context files.** A change to a `CLAUDE.md` or to `doc/architecture.md` is a proposal to the user, not an edit.
- **Version control.** The author commits, one commit per walkthrough step. A commit message names no video and no walkthrough, because git ignores both. The format of a message is in `.claude/skills/commit/reference.md`.
- **Secrets.** `doc/implementation/models.md` names the file of the Hugging Face token. No document holds its value.

## Who does what

| Part | The agent | The author |
|---|---|---|
| Note | writes the sections with the values of its own run. Each experiment has its purpose, environment, command and outcome (`doc/CLAUDE.md`, For `## Experiment`) | runs the experiment again, confirms the value or corrects it, commits the section |
| Walkthrough | writes the steps. `Predict` and `Observed` stay empty | writes the prediction before the run and the observation after it |
| Code and tests | writes them and runs the project checks | reads, changes, commits |
| Video | plans it, then generates it after the review and the confirmation | watches a chapter, then runs the step that its pause card names |
| `doc/todo.md` | proposes the line of a new task | marks a task as landed |

## Model for the video generation

Steps 1 to 9 need the strongest model, because they decide what is true. Step 10 executes the storyboard and the script, and it can run on a cheaper model. The user can change the model before the confirmation of step 9. The storyboard is the brief of step 10: its section "Open checks" lists what step 10 must not decide alone.
