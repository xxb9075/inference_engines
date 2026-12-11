# Agent Skills Rules

Reference:
- General: [Agent Skills specification](https://agentskills.io/specification)
- Claude Code: [Extend Claude with Skills](https://code.claude.com/docs/en/skills)
- OpenAI Codex: <https://developers.openai.com/codex/skills/>
- Cursor: <https://cursor.com/docs/context/skills>

## Structure

A skill lives in its own directory: `.claude/skills/<skill-name>/`. This repository holds two kinds of directory.

- **Project skill**: a full skill with its own `SKILL.md` (e.g. `commit/`, `pull_upstream/`). The body of `SKILL.md` is generic. Everything that is specific to this repository is in `reference.md`.
- **Project reference for a user skill**: a directory with only `reference.md` and no `SKILL.md` (e.g. `teach/`, `profile_ai/`). The skill itself is at user level in `~/.claude/skills/<skill-name>/`. It reads this file first, and the headings of the file are a contract that the user-level `reference.md` of the skill defines.

Files of a skill:

- **`SKILL.md`** — required for a project skill. YAML frontmatter + Markdown body. Loaded into context only when the skill is activated.
- **`reference.md`** — optional. Project-specific details, command tables, troubleshooting. Loaded on demand. Use `references/` (directory) only if you need multiple focused reference files.
- **`scripts/`** — optional. Executable code referenced by filename; not loaded as context.
- **`assets/`** — optional. Templates, schemas, lookup tables.

### SKILL.md frontmatter


```yaml
---
name: skill-name               # 1–64 chars, must match parent directory
description: One-line purpose. # 1–1024 chars; what it does + when to use
allowed-tools: Bash, Read      # optional, experimental
---
```

Spec note: `name` should be lowercase letters/numbers/hyphens with no leading/trailing/consecutive hyphens, and must match the parent directory. Existing skills in this repo use underscores to match their current directory names.

### SKILL.md body template

```
One-sentence description of what the skill does.

**Runs**: `scripts/<script>` (or "raw command")
**Output**: `<output path>` (if applicable)
**Use when**: <trigger condition>.

## Additional resources
- <What the file covers>: [reference.md](reference.md)
```

## Rules
### Progressive disclosure

Per the spec, content is loaded in three tiers:

1. **Metadata** (~100 tokens): `name` and `description` — loaded at startup for every skill.
2. **Body** (< 1000 tokens recommended): full `SKILL.md` — loaded when the skill activates.
3. **Resources** (on demand): `reference.md`, `scripts/`, `assets/` — loaded only when needed.

Keep `SKILL.md` under 300 lines, only include general skill description and usage instructions. Move project specific, long command tables, repo-specific configuration, and troubleshooting to `reference.md`.

### Self-contained scripts

- A skill's scripts depend only on files inside its own directory; never import from, or call scripts of, another skill, unless they are explicit shared helpers (e.g. `asd-ste100`). Copy a shared helper into each skill that needs it.
- Python scripts set up their own uv environment: declare dependencies inline (PEP 723 `# /// script` block, empty `dependencies = []` for stdlib-only scripts) and run as `uv run <skill>/scripts/<name>.py`. No `pip install` instructions, no shared or global environment, and no `.venv` or `__pycache__` written into the skill directory.
- System tools a script needs but cannot bring (Node, ffmpeg, a browser, a plugin) are checked and reported; the skill tells the agent to stop and ask the user, with the install command. The agent will install the tool and run the script again if user asks to.

### Project references

- A project reference is a routing map. It says where a fact is (a note, a file in a submodule, a command), and it does not copy the fact.
- A number appears in a reference only when it was measured on this machine or read from a file, and the reference names the source.
- The platform spec and the machine numbers of the study machine are only in `teach_ai_system/reference.md`. The other references point to it.
- A path into an engine is valid for the pinned commit of that submodule. Check the path after a pin moves.

### Dynamic update

- When skill content becomes stale, update it and this CLAUDE.md if necessary. 

## Available Skills

Project skills (`SKILL.md` and `reference.md` in this directory): `familiarize`, `sync`, `commit`, `push`, `pr`, `review_pr`, `address_pr`, `release`, `pull_upstream`, `update_docs`, `update_todo`. `setup_python` and `setup_c_cpp` are generic and have no reference. Git and project housekeeping; each `SKILL.md` carries its own trigger.

`learn_task` is the project skill of the study. It prepares one task of `doc/todo.md` as a package: the note with its documented experiments, the code and tests, the walkthrough, and the video plan. After one review with the user it generates the video and its slides. It calls the skills of the table below and adds no format of its own.

The study uses the teach series first. User skills that have a project reference here, by the step of the learning cycle (`doc/architecture.md`) that uses them:

| Step | Skill | One line |
|---|---|---|
| Map | `mental_model` | the big picture of a topic or a subsystem on one screen: boxes, arrows, roles |
| Explain, Read | `teach` | a full explanation for an amateur: motivation, math, worked numbers, real implementation |
| Explain, Read | `teach_visualize` | one companion figure as SVG rendered to PNG, or the same canvas as an interactive page |
| Explain | `teach_videolize` | a narrated explainer video for an idea that unfolds in steps |
| Read | `teach_ai_kernel` | one operator kernel on one backend end to end: math, real path, cost and roofline |
| Implement and experiment | `teach_ai_system` | one model on the whole machine: where the time and the memory go, which lever to use first |
| Implement and experiment | `profile_ai` | one measurement under a fixed protocol, written as one profile record |
| Implement and experiment | `evaluate_ai_parity` | one check that a candidate still computes the result of its reference, written as one parity record |

User skills without a project reference: `learn_karpathy` (optional, for a from-scratch build when a topic is worth one), `asd-ste100` (the linter `~/.claude/skills/asd-ste100/scripts/ste-lint.py` that `update_docs` and the teach series use), `code_cleanup`, `review_agent`, `review_codex`.

The teach series is a ladder of output formats, each reached for when the one below stops carrying the idea: prose (`mental_model`, `teach`, `teach_ai_kernel`), then one figure, then an interactive page (`teach_visualize`), then a video (`teach_videolize`). All prose follows Simplified Technical English at about 80 % of ASD-STE100. The rule table is in `doc/CLAUDE.md`.
