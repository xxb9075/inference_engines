# inference_engines

Study notes and experiment code on how LLM inference engines work. One collection explains how four open-source engines are built (vLLM, SGLang, llama.cpp, DeepInfer), read at pinned commits. The other collection explains the techniques that make inference cheap (KV cache, efficient attention, batching, quantization). Each technique has one note with its theory, its implementation in the engines, and our own experiments. The repository is for people who know transformers and want to understand what an engine adds.

## Structure

```
inference_engines/
├── engines/    # one directory per engine: the source (git submodule), its environment, and our doc/, src/, test/
├── topics/     # one directory per technique, nested by family: doc/ (one note), src/ (our code), test/
├── doc/        # the design of this repository, the study plan, and the writing rules
├── models/     # the models of the notes, each at a pinned revision, and the script that downloads them
└── archive/    # local scratch space, not tracked
```

## Usage

Read `doc/architecture.md` first. It explains how the notes are organized and why. To learn how an engine is built, start at `engines/{engine}/doc/architecture.md`. To learn a technique, read `topics/{topic}/doc/{topic}.md` from the top: the theory, then the engines, then our experiments.

To run the code:

```bash
git clone --recurse-submodules https://github.com/xxb9075/inference_engines.git
cd inference_engines
uv sync                        # the root environment: the code of the topics and all tests
uv run pytest
engines/vllm/env/install.sh    # the vLLM environment; needs an NVIDIA GPU
engines/llama.cpp/env/install.sh   # the llama.cpp builds for CUDA and for the CPU; needs CMake, Ninja, and gcc
```

A note cites engine code by path and line at the commit that the submodule pins. If you find a claim that the code does not support, open an issue with the path and the line.
