## Overview

`topics/` holds one directory per technique of GenAI inference, per model architecture, or per hardware platform (e.g. KV cache, FlashAttention, the Apple GPU). Topics nest: a family of techniques is a topic, and each member of the family is a sub-topic inside it. Every topic directory, at every level, has the same layout, and this file is the rule set for all of them. A topic directory has no `CLAUDE.md` of its own. The layout follows the project template: `doc/` for the one note and its figures, `src/` for our code, `test/` for our tests. `doc/todo.md` lists the planned topics.

## Structure

```
topics/{topic}/
├── doc/
│   ├── {topic}.md   # the one note: intro, ## Theory, ## Implementation in Inference Engines, ## Experiment, optional parts
│   ├── figures/     # SVG source and PNG render of each figure
│   ├── records/     # profile and parity records; raw/ is gitignored
│   └── papers/      # local copies of papers, gitignored
├── src/             # our code that no single engine owns: the baseline, variants, comparisons of engines
├── test/            # our tests: test_*.py
└── {sub_topic}/     # zero or more sub-topics, each with the same layout
```

The topics that exist:

```
topics/
├── inference_basics/  # what one generated token costs, and where TTFT, TPOT, and throughput come from
├── kv_cache/          # what a decoder caches, and how much memory it needs
├── attention/         # what full attention costs in prefill and in decode
├── gemm/              # GEMM and GEMV on the roofline
├── context_length/    # speed, memory, and replies from a short prompt to the maximum context
└── codesign/          # how a model shape fits its hardware (Amazon Ergo on Trainium3)
```

A topic directory holds `doc/`, `src/`, `test/`, and sub-topics. Nothing else. Only the note is required. Create each other entry when its first content exists.

In a path of this repository, `{topic}` stands for the path of a topic below `topics/` (e.g. `attention/flash_attention`). The note has the last name of that path (`topics/attention/flash_attention/doc/flash_attention.md`). Each name is snake_case, a valid Python package name, and used one time in the whole tree. The code of a topic is imported as `topics.attention.flash_attention.src.{module}`.

## Rules

### What a topic is

- **One technique, one directory, one note.** A topic is a technique that more than one engine implements or that a paper defines. A model architecture is a topic, and so is a hardware platform with its toolchain (`doc/architecture.md`, decision 26). The structure of one engine (its processes, its request path) is not a topic. It belongs to `engines/{engine}/`.
- **Split the topic, not the note.** When a variant has its own mechanism and its own papers, it gets its own topic (e.g. `linear_attention` is not a section of `flash_attention`). Link related topics in "Variants and trade-offs".
- **A family is a topic with sub-topics.** Its note holds what the family shares: the problem, the baseline and its cost, and the map of the sub-topics. A sub-topic starts from that note and does not repeat it. The `## Implementation in Inference Engines` and `## Experiment` parts are usually in the sub-topics.
- **Nest when a second member exists, not before.** Start a technique as a top-level topic. Move it below a family when the family has a second member. Two levels are the normal depth.
- **A new model is a topic only when its architecture is new.** A new checkpoint of a covered architecture is a row in "Models tried" of `engines/{engine}/doc/architecture.md`.

### Note (`doc/`)

- **One Markdown file per topic, with the name of the topic** (e.g. `topics/kv_cache/doc/kv_cache.md`, `topics/kv_cache/paged_attention/doc/paged_attention.md`). The directory has no `README.md`.
- **The parts are fixed and come in this order**: an intro without a heading, `## Theory`, `## Implementation in Inference Engines` (with `### vLLM` and one `###` per other engine), `## Experiment`. After them, a note can have parts of its own (e.g. `## Custom Implementation`). The full skeleton and the writing rules are in `doc/CLAUDE.md`.
- **Write the note in the order of its parts.** A reading of an engine without the theory has no ideal to compare with. `**Status**` in the header says how far the note goes.
- **Figures, records, and papers are in `doc/`**: `doc/figures/`, `doc/records/`, `doc/papers/`. The note embeds a figure with a relative path (`figures/{name}.png`).

### Code (`src/`)

`src/` holds the code of the topic that no single engine owns. There are three kinds. The first kind checks a claim of the note with our own code: a cost curve, a memory count, a parity between a baseline and its optimized variant. The second kind is exploration: our own implementation of the technique, or a variant that we want to try. The third kind compares engines: one script sends the same workload to the servers of two or more engines.

- **Start with the baseline.** The first module of a topic is the simplest version that works and costs too much. Each variant is then one file next to it.
- **A variant shares one interface with its baseline**, so a test can compare their outputs.
- **Show the mechanism in plain tensor operations.** Do not call the library function that hides the mechanism under study.
- **Code for one engine lives with that engine.** A script or a test that drives one engine belongs to `engines/{engine}/src/` or `engines/{engine}/test/`. It can use the Python API or the HTTP API of the engine. This is also true when only a topic note uses it. The note links to it from `## Experiment`, and the record of the result stays in `doc/records/` of the topic.
- **Never import an engine.** The root environment does not install `vllm`, `sglang`, or the other engines. A comparison of engines reaches each engine only through its OpenAI-compatible HTTP API.
- **A change to an engine is not code of the topic.** It is a branch `study/{topic}` of the fork (`engines/CLAUDE.md`). The note names the branch and its commit.
- **Add a dependency with `uv add`, and only when a script needs it.** The root project has one runtime dependency today: `huggingface_hub`, for `models/`.
- **Keep a module short and single-purpose.** Follow the SOLID principles where they apply to a script: one module does one thing, public names are intentional, and a caller depends on an interface, not on one implementation.
- **Comments only when the reason is not obvious from the code.** No section dividers, no restating what the code does.
- **Shared code goes to the lowest topic that all its users have in common.** Code that two sub-topics of one family need goes to the `src/` of the family (e.g. the baseline attention in `topics/attention/src/`). Code that two families need goes to `topics/inference_basics/src/` (e.g. the cost model in `cost.py`). The note of the topic that imports it links to the note that explains it.

Run code from the repository root, so that imports resolve:

```bash
uv run python -m topics.attention.flash_attention.src.{module}
```

### Tests (`test/`)

- **A test file is `test/test_{module}.py`**, and it imports the code by its full path from the repository root (e.g. `topics.attention.flash_attention.src.{module}`). No `__init__.py` is needed.
- **Two paths to one answer.** A test compares the code with an independent path: the baseline without the optimization, a value worked by hand in the note, or a library function. A test that only checks that the code runs is not a test.
- **State the tolerance and its reason.** An exact match is the claim only when both paths run the same operations in the same order.
- **Small and deterministic.** A test fixes its seed and uses shapes that a reader can check by hand.
- **A topic test needs no server.** It runs on our code only. A check against one running engine is a test in `engines/{engine}/test/`. A comparison of several engines is a script in `src/` that takes the URL of each server as an argument.

```bash
uv run pytest                          # all topics and engines, no server needed
uv run pytest topics/attention         # one family with its sub-topics
uv run pytest topics/attention/flash_attention    # one topic
```

### Format, lint, types

The configuration is in the root `pyproject.toml`. Run from the repository root:

```bash
uv run ruff format . && uv run ruff check . --fix && uv run pyright
```

Native code (C, C++, CUDA) is not planned. If a topic needs it, it follows the `setup-c-cpp` skill: clang-format and clang-tidy, with their configuration files in the `src/` of the topic.

Code for the Apple GPU is Swift with Metal Shading Language kernels in the `src/` of its topic (`doc/architecture.md`, decision 17). The toolchain of Xcode builds it, and `swift format` formats it. Its test runs on macOS only and compares the GPU result with numpy.

## Document reference

- [../doc/architecture.md](../doc/architecture.md): decisions 1 to 4, 9, 13, 14, 16, 17, 19, and 21
- [../doc/CLAUDE.md](../doc/CLAUDE.md): the skeleton of the topic note
- [../engines/CLAUDE.md](../engines/CLAUDE.md): how to cite, run, and change an engine
