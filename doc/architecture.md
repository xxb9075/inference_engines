# inference_engines - A workbench for the study of LLM inference engines

**Last Updated**: 2026-12-18

This repository is one person's workbench for LLM inference engines. The subject is the path from a model and a stream of requests to tokens at low cost. Four open-source engines are the worked examples: vLLM, SGLang, llama.cpp, and DeepInfer. The repository has three uses.

- **Study.** Explain how each engine is built, and how each technique and each new model architecture works.
- **Track.** Follow what changes in the original projects: commits, pull requests, issues.
- **Change.** Run experiments on the code of an engine, and later contribute a change to its original project.

The main product is a set of notes. Each note must survive two checks. A claim about an engine cites the code at a pinned commit. A number comes from a run on a study machine, and its record names the machine (decision 24). One machine is a Linux workstation (one AMD Ryzen 9 9950X, two NVIDIA RTX 4090 with 24 GB each). The other is a MacBook Pro (one Apple M5, 16 GB of unified memory).

## Architecture

The study has two collections, because it asks two kinds of question.

- **`engines/`** answers "how is this engine built, and what changes in it?". One directory per engine holds its source as a pinned submodule of our fork and the environment that runs it. Next to them are our notes on its structure, our scripts that drive it, and our tests.
- **`topics/`** answers "how does this technique work, how does each engine do it, and can we do it ourselves?". One directory per technique or model architecture (e.g. the KV cache, FlashAttention, linear attention) holds one note, our code, and our tests. Topics nest by family (e.g. `topics/attention/flash_attention/`).

Our part of an engine directory and of a topic directory follows the project template. It has three directories: `doc/` for the notes, `src/` for the code, `test/` for the tests. Each kind of material has one home:

| Material | Home |
|---|---|
| An engine as a whole: the path of one request, its modules, how we build and run it | `engines/{engine}/doc/architecture.md` |
| One module of an engine in depth, and what we measured or changed on it | `engines/{engine}/doc/{module}.md` |
| A script of ours that imports or drives one engine, also when it serves an experiment of a topic | `engines/{engine}/src/` |
| A test of ours against a running server of one engine | `engines/{engine}/test/` |
| A change to the code of an engine | a branch of our fork, in `engines/{engine}/{engine}` |
| A technique or a model architecture: its theory, its form in each engine, our results | `topics/{topic}/doc/{topic}.md` |
| Our implementation of a technique (baseline, variants), and a comparison of several engines | `topics/{topic}/src/` |
| The tests of that implementation | `topics/{topic}/test/` |
| A new checkpoint of an architecture that a topic already covers | a row in "Models tried" of `engines/{engine}/doc/architecture.md`, for each engine that runs it |
| The models that the notes use, each at a pinned revision, and the script that downloads them | `models/` |

```mermaid
flowchart LR
    O[original project<br/>on GitHub]
    subgraph E[engines/vllm]
        R[vllm/<br/>our fork at the pin] -->|editable install| V[env/]
        R -->|read| M[doc/architecture.md<br/>map, usage, modules]
        M --> MS[doc/scheduler.md, ...<br/>one study note per module]
        V -->|runs| ES[src/, test/<br/>our scripts and tests]
        ES -->|commands and results| M
    end
    subgraph T[topics/kv_cache]
        TH[doc/kv_cache.md<br/>Theory] --> EN[doc/kv_cache.md<br/>Implementation in<br/>Inference Engines]
        TH -->|a claim to check| C[src/, test/<br/>baseline, variants, tests]
        C --> TL[doc/kv_cache.md<br/>Experiment]
    end
    O -->|fetch, digest, pin move| R
    R -->|branch, pull request| O
    M -->|names the box that the technique lives in| EN
    R -->|cited at the pin| EN
    V -->|OpenAI-compatible server| C
    TL -->|confirms or corrects| TH
```

The study method is explanation first. A session uses the teach series of skills to produce a part of a note. It writes code when the note makes a claim that needs a check, or when we want to try an implementation of our own. Each step below has one output, so a session can stop after any step.

Steps for an engine:

| Step | Action | Output in `engines/{engine}/` | Skill |
|---|---|---|---|
| 1. Run | Build the environment and use the engine: serve, offline inference, benchmark | `env/`, `src/`, `test/`, `doc/architecture.md`: `## Usage` | |
| 2. Map | Follow one request from the HTTP call to the token stream | `doc/architecture.md`: `## Architecture`, `## Structure`, `## Core Modules` | `mental-model`, `teach-visualize` |
| 3. Explain | Study one module of the map in depth | `doc/{module}.md` | `teach` |
| 4. Measure | Find where the time and the memory go for one workload | `## Usage` for the whole engine, or `## Experiment` of a module study note; `doc/records/` | `teach-ai-system`, `profile-ai` |
| 5. Track | Read what changed in the original project since the pin | a digest in the session, and a decision on the pin | `pull-upstream` |
| 6. Change | Change the code of the engine on a branch of the fork and test it. Open a pull request when the change is worth one. | a branch in `engines/{engine}/{engine}/`, `## Experiment` of the module study note | |

Steps for a topic. Each step fills one part of the one note, `topics/{topic}/doc/{topic}.md`:

| Step | Action | Output in `topics/{topic}/` | Skill |
|---|---|---|---|
| 1. Map | Draw the big picture: the problem, inputs, outputs, a few boxes | the intro, and `## Theory`, "Why it exists" | `mental-model` |
| 2. Explain | Derive the mechanism and its cost from a simple baseline | `## Theory`, `doc/figures/` | `teach`, `teach-visualize`, `teach-videolize` |
| 3. Read | Trace the technique in one engine at its pinned commit | `## Implementation in Inference Engines`, `### [Engine]` | `teach`, `teach-ai-kernel` |
| 4. Implement | Write the baseline and a variant of our own, with a test that compares them | `src/`, `test/`, `## Experiment` (Setup) or a part of our own | `evaluate-ai-parity` |
| 5. Experiment | Check one claim with a measurement, on our code or on an engine. A script for one engine is in `engines/{engine}/src/`. | `## Experiment`, `doc/records/` | `profile-ai`, `teach-ai-system` |
| 6. Close | Correct the theory, update the plan, keep the slides of the video | `**Status**` of the note, `doc/todo.md`, `doc/progress/` | `update-todo`, `update-docs` |

### Design decisions

| # | Decision | Alternative rejected | Reason |
|---|---|---|---|
| 1 | Two collections, `engines/` and `topics/`. | One tree of notes sorted by type (`doc/theory/`, `doc/engines/`, `doc/labs/`). | The structure of an engine and a technique are different subjects with different lifetimes. A technique is read across engines. An engine is read once as a whole. Sorted by type, the material of one technique was in four directories. |
| 2 | An engine directory and a topic directory each hold all material of their subject. Our part has the three directories of the project template: `doc/` for the notes, `src/` for our code, `test/` for our tests. | One `doc/`, one `src/`, and one `test/` tree at the root, as the project template had. Notes at the top of each directory, with the tests next to the code (an earlier layout of this repository). | A study session works on one subject. One directory is then the complete context for the reader and for an agent. Every engine and every topic then has the same three directories, so one rule set serves all of them (`engines/CLAUDE.md`, `topics/CLAUDE.md`). The top of a directory has no loose files. |
| 3 | The number of notes is fixed. A topic has one note, `doc/{topic}.md`, with fixed parts: an intro, `## Theory`, `## Implementation in Inference Engines`, `## Experiment`, then optional parts of our own. An engine has one architecture note and one study note per module that we study. No note has a dated log or a source list. | One file per part of a topic: a theory note, a note per engine, a lab (the first layout of this repository). A lab file and a watch log per engine. A log and a source list at the end of each note. | One technique is one chain. The theory predicts, the engine shows the real form, and our code checks. One file keeps the chain in order and needs no links between its parts. An engine is too large for one file, so its notes follow its modules, as the project template does with `architecture.md` and its detail documents. A note holds the present state. Git holds the history, and a paper is linked where its claim is made. When a topic note grows too long, the topic is split. |
| 4 | A model architecture is a topic. A new checkpoint of a covered architecture is a row in the usage part of each engine that runs it. | A third collection of notes, one per model. | What is new in a model is one or two mechanisms (e.g. an attention variant, a state layer). Those are techniques, and they outlive the model. A third collection would split their material again. |
| 5 | Each engine source is a git submodule at `engines/{engine}/{engine}`, on the fork of `xxb9075`. Each submodule has a second remote `upstream` for the original project. The root pins a release tag of the original project, and a pin moves only to a newer release tag. A project without releases (DeepInfer today) is pinned to a commit of its default branch. | Plain clones that git ignores. A pin on a branch of ours. A pin on the newest commit of the default branch. | A note cites `path:line`. The submodule pin records the commit that makes each citation valid, and a commit of the original history is valid for every reader. A release tag is a commit of the original history that a reader finds by its name. A release has release notes and documentation of its version. The original project publishes its wheels or binaries, so we can build the environment again long after the pin. |
| 6 | A change to the code of an engine is a branch of the fork inside `engines/{engine}/{engine}/`: `study/{topic}` for a change that stays ours, and a branch from the head of the original project for a contribution. | Patch files or copies of engine files in `src/`. A second clone for contributions. | The editable install runs the checked-out branch directly. A branch of the fork is the form that a pull request to the original project needs. A copy of an engine file is stale after the next pin move. |
| 7 | The `pull-upstream` skill makes a digest of what changed in an original project. The digest is read in the session and is not stored. A pin moves on purpose, not with each digest. | Move every pin each week and read the diff. A stored watch log per engine. | The original projects move fast: 919 commits for vLLM, 1168 for SGLang, and 417 for llama.cpp in the 14 days before 2026-12-03 (`git log` on the `upstream` remotes). A pin move costs a rebuild of the environment and a check of every citation. A digest costs one read. GitHub holds the history of each project, so a stored digest is a copy that goes stale. |
| 8 | Git tracks the notes. | Notes that git ignores, as the project template had for implementation documents. | The notes are the main product of this repository. |
| 9 | The root is one uv application with one lock file. It serves the code of all topics, all tests, and the host tools. | A library with a `src/` layout. A uv project per topic. | The code is scripts and small modules that we run. Nothing is published or installed elsewhere. One lock file keeps every topic on one toolchain. A topic gets its own environment only if its dependencies conflict with the root. |
| 10 | Each engine has its own environment in `engines/{engine}/env/`. | One environment for all engines, or the engines as dependencies of the root. | The engines pin different builds of PyTorch at their pinned commits: vLLM requires `torch == 2.14.0` (`engines/vllm/vllm/pyproject.toml:10`), SGLang requires `torch==2.14.1` (`engines/sglang/sglang/python/pyproject.toml:6`). One environment cannot hold both. |
| 11 | An engine environment is built by a script, `env/install.sh`, that runs the install that the engine documents. The record of the result is the submodule commit and `requirements.frozen.txt`. | A uv project with a lock file per engine. | The documented vLLM install needs `uv pip install --torch-backend=auto` and the variable `VLLM_USE_PRECOMPILED=1`. In uv 0.11.2, `uv add` and `uv sync` do not have `--torch-backend` (checked in their `--help`). |
| 12 | vLLM is installed editable from the submodule, with the compiled extensions from the wheel that vLLM publishes for the commit. | The release wheel from PyPI. | The code that runs is then the code that the notes cite, and a change on a branch of the submodule has an effect at once. The cost: a change to C++, CUDA, or Rust code needs a full source build. |
| 13 | The import boundary follows the environments. A script in `engines/{engine}/src/` can import its engine and runs with the Python of that environment. Code in `topics/{topic}/src/` never imports an engine and runs in the root environment. | All our code in the root environment. | A script that calls the Python API of an engine (e.g. the `LLM` class of vLLM) needs the packages of that engine, and decision 10 keeps them out of the root. The boundary also says what a result depends on. A topic result depends on our code only. |
| 14 | The OpenAI-compatible HTTP API is the one interface between root code and a running engine. All our tests (the `test/` directory of each engine and each topic) run with the root pytest. A test that needs a server is in `engines/{engine}/test/` and has the marker `engine`. | A client per engine on top of each Python API. pytest in each engine environment. | vLLM (`engines/vllm/vllm/vllm/entrypoints/openai/`), SGLang (`engines/sglang/sglang/python/sglang/srt/entrypoints/openai/`), and the llama.cpp server (`engines/llama.cpp/llama.cpp/tools/server/README.md:9`) all have this API. One client and one test command then work for three engines. DeepInfer has offline inference only (`engines/DeepInfer/DeepInfer/README.md:3`). The test suite of an engine itself stays in the submodule and belongs to its project. |
| 15 | DeepInfer is a read-only subject on the study machines. It has no environment. | Build DeepInfer here. | Its README lists NVIDIA SM100 GPUs and Ascend 950 NPUs as the supported hardware, and CUDA 13.2 or newer (`engines/DeepInfer/DeepInfer/README.md:35`, `:61`). The workstation has two RTX 4090 with compute capability 8.9, and the driver reports CUDA 13.0 (`nvidia-smi`). That "SM100" means compute capability 10.0 is an inference from the name. |
| 16 | Explanation comes first. Code follows a claim of the note, or a wish to try an implementation of our own. | Build each concept from scratch before the engine is read. | The goal is to understand the engines. The teach series produces a checked explanation faster than a rebuild does. Our own implementation is then small, because the note already says what it must show. |
| 17 | Our code is Python, formatted and linted with ruff, type-checked with pyright, tested with pytest. Code for the Apple GPU is Swift with Metal Shading Language kernels, built with the toolchain of Xcode. | C++ or Rust experiment code. Metal only through a Python library (PyTorch MPS, MLX). | Experiment code must be short and inspectable. If a topic needs a native kernel, that code follows the `setup-c-cpp` skill (clang-format, clang-tidy) inside the `src/` of the topic. A Python library hides the pipeline state, the encoder, and the dispatch that the Apple GPU study measures. |
| 18 | Model weights stay in the Hugging Face cache of the user (`~/.cache/huggingface`). `models/catalog.toml` lists each model that a note uses, with a pinned revision of its Hugging Face repository, and `models/src/fetch.py` downloads it into the cache. | The weights in the repository. Each engine downloads the newest revision at its first start. | The engines read the cache by default, and all environments share one copy. A Hugging Face repository can change after its release (weights, tokenizer, chat template). A measurement is then valid only for one revision, as a citation is valid only for one engine commit. The download is not an engine task, so it runs in the root environment and serves every engine. |
| 19 | An engine and a topic keep their measurement records in their own `doc/records/` directory. Git tracks `record.json` and ignores the `raw/` directory next to it. Papers are in `doc/papers/` of the topic, and git ignores them. | All run output and all papers in `archive/`. | A number in a note must trace to a file, and the record is small. Raw traces are large and can be made again. A paper is not ours to redistribute, so the note links to it. |
| 20 | Topics nest. A family of techniques is a topic, and its members are sub-topics inside it (e.g. `topics/attention/flash_attention/`). Every level has the same `doc/`, `src/`, `test/`. | A flat list of topics. A fixed set of category directories that hold no note. | The techniques come in families that share a problem and a baseline (the attention kernels, the memory of the KV cache). The note of the family holds the shared part one time, and a sub-topic starts from it. Code that the members share goes to the `src/` of the family. A category directory without a note has no place for the shared part. |
| 21 | Code for one engine lives in `engines/{engine}/src/` and `test/`, also when it serves an experiment of a topic. `topics/{topic}/src/` holds code that needs no engine (our own implementation) and code that compares several engines. The topic note links to the engine script, and the record stays with the topic. | A topic experiment that drives one engine over HTTP lives in the topic. | Each engine then has one home for all code that depends on it, so a pin move checks one directory. A script for one engine can move from the HTTP API to the Python API and keep its place. Topic code then depends only on our code or on several engines alike. |
| 22 | The steps to work through a todo section are a walkthrough in `doc/walkthrough/`, one file per section, separate from the notes. A step gives the goal, the command or the debug config, what to look at, and the note section to check. The walkthrough and the video of a section follow the section order of the note that they teach. The author writes a prediction before each run, and each step ends in one commit of the note. A video lives in `doc/videos/` of the engine or the topic that owns its note, and git ignores it. | A walkthrough section in each note. Only the task line in `todo.md`. | A note is a summary of results, and a walkthrough is a procedure for the reader. In one file, the procedure repeats the results and the two go out of step. A task line names the result, not the path to it. One file per todo section follows the plan and links to the note for each number. A finished walkthrough stays for a new check after a pin move. One order for the note, the steps, and the video lets each one serve as the index of the other two. Git ignores the walkthrough, so the commit of the note is the proof that the author ran the step. |
| 23 | The agent skills and settings (`.claude/`) and the editor settings (`.vscode/`, at the root and in each engine) stay on the machine of the author. Git ignores them. | Track them with the notes. | The repository is shared with readers who do not use the same agent or the same editor. These files are tools of one author: they route an agent to the facts of the notes, and they hold debug configs of one machine. A reader needs only the notes, the code, the tests, and the commands that the notes give. A note that names a debug config also gives the command that it runs. |
| 24 | The study has two machines: a Linux workstation with two RTX 4090, and a MacBook Pro with an Apple M5. A record names its machine. | A second repository for the work on the Mac. | The Apple GPU study uses the same note types, skills, and records. A number is valid for one machine, as a citation is valid for one commit. |
| 25 | A claim about the Metal API cites a header of the macOS SDK, and the note names the version of Xcode. | Cite the online documentation of Apple. | The online documentation shows only the newest SDK. The headers are the API that our code compiles against, so an update of Xcode is a pin move. |
| 26 | A hardware platform can be a topic (e.g. `topics/apple_gpu_bringup/`). | A third collection for platforms. | A platform has no source to pin. Its material is theory, our code, and measurements, which is the shape of a topic note. |

## Structure

```
inference_engines/
├── CLAUDE.md               # project-wide rules for agents
├── README.md               # external entry point
├── pyproject.toml          # root uv application: dev tools and tool configuration
├── uv.lock, .python-version
├── doc/                    # architecture.md, todo.md, implementation/ (git workflow, models), walkthrough/ (the steps of each todo section, gitignored), progress/ (one folder per group of tasks: the slides of each finished task, and the report for the team of a measured task), and the writing rules for all notes
├── engines/                # one directory per engine: {engine}/ (submodule), env/, doc/, src/, test/
├── topics/                 # one directory per technique, nested by family: doc/ (the one note, figures, records), src/, test/
├── models/                 # catalog.toml (each model at a pinned revision) and src/fetch.py; the weights stay in the HF cache
├── archive/                # scratch space, gitignored
└── .claude/skills/         # local only, gitignored (decision 23): project skills, and project references for user skills
```

## Core Modules

### Engines (`engines/`)

An engine directory makes one engine readable, runnable, and changeable at a known commit. The input is our fork on GitHub and its original project. The output is the source at the pin, an environment that serves requests from that source, and our scripts and tests that drive it. The notes are one architecture note and one study note per module. It is a separate module for two reasons. We do not own the code in the submodule, and the structure of an engine does not depend on any one technique.

| Engine | Language of the core | Role in the study | Runs on the workstation |
|---|---|---|---|
| vLLM | Python, with CUDA, C++, and Rust parts | The first engine. Each topic is read here first. | Yes (see [../engines/vllm/doc/architecture.md](../engines/vllm/doc/architecture.md)) |
| SGLang | Python, with Rust parts | The second view of each topic: a different scheduler and a radix-tree prefix cache | Not built yet |
| llama.cpp | C and C++ (ggml) | The path without Python and without PyTorch: GGUF, quantization, CPU and CUDA backends | Yes (see [../engines/llama.cpp/doc/architecture.md](../engines/llama.cpp/doc/architecture.md)) |
| DeepInfer | Python, with C++ parts | A production design for one model family: parallelism, scheduling, kernels | No (decision 15) |

The rules are in [../engines/CLAUDE.md](../engines/CLAUDE.md).

### Topics (`topics/`)

A topic directory explains one technique, shows how each engine implements it, and holds our own implementation of it. The input is the papers, the engine code in `engines/{engine}/{engine}`, and runs on the study machines. The output is one note with its figures and records, our code, and its tests. It is a separate module because a technique outlives any one engine, and because its material is used together. The rules are in [../topics/CLAUDE.md](../topics/CLAUDE.md).

### Models (`models/`)

The models directory says which model weights the notes use, and downloads them. The input is `catalog.toml`: for each model, the Hugging Face repository, a pinned revision, and the engines that use it. The output is a snapshot of each revision in the Hugging Face cache, which every engine environment reads. It is a separate module because a model serves several engines and several topics, and its download needs no engine (decision 18). It holds no note. What a model architecture does is a topic (decision 4). The commands are in [implementation/models.md](implementation/models.md).

### Root project (`pyproject.toml`)

The root project gives one Python environment to the code of all topics and to all tests. The input is `uv.lock`. The output is `.venv` with ruff, pyright, pytest, `huggingface_hub` for `models/`, and the dependencies that the topics add. It is separate from the engine environments because of decision 10. It never installs an engine.

### Project documentation (`doc/`)

`doc/` holds what is about the repository and not about a subject. That is this design document, the plan in [todo.md](todo.md), the slides of each finished task and the report for the team of a measured task in `progress/`, one folder per group of tasks, the writing rules and note skeletons in [CLAUDE.md](CLAUDE.md), and the implementation documents in `implementation/`: how the repository itself works and runs ([git_workflow.md](implementation/git_workflow.md), [models.md](implementation/models.md)). It is separate so that a rule or a decision has one place.

### Agent skills (`.claude/skills/`, local)

A project skill runs one step of repository work (commit, sync, update of the plan, the digest of upstream changes). A project reference tells a user-level skill (the teach series, `profile-ai`, `evaluate-ai-parity`) where the facts of this project are. The skills stay on the machine of the author, and git ignores them (decision 23). So no tracked document depends on them: a rule that a reader needs is in a tracked document.
