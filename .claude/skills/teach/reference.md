# teach — Project Reference
# Workspace: inference_engines (`{workspaceFolder}`)

Placeholders used below: `{engine}` is one of `vllm`, `sglang`, `llama.cpp`, `DeepInfer`. `{topic}` is the name of a topic directory (e.g. `kv_cache`). Engine paths in the tables start at the submodule root, `engines/{engine}/{engine}/`, and are valid for the pinned commit (`git submodule status`).

This project is studied mostly with this skill, so a full answer becomes a note. Use the skeletons of `doc/CLAUDE.md` and pick the home by the subject:

| The answer explains | It becomes |
|---|---|
| A technique with no engine in it | `## Theory` of the topic note `topics/{topic}/doc/{topic}.md` |
| A technique in one engine | `## Implementation in Inference Engines`, subsection `### [Engine]`, of the same note |
| How an engine is built: a process, a queue, a subsystem | the module study note `engines/{engine}/doc/{module}.md`, starting from a box of the map in `engines/{engine}/doc/architecture.md` |

Before a topic answer, read every file of `topics/{topic}/`, including the papers in `doc/papers/` when they exist.

## Which source owns the answer
| The question is about | Where the truth is |
|---|---|
| A concept without an engine (why a KV cache, the cost of attention) | `topics/{topic}/doc/{topic}.md` if it exists, else the papers in `topics/{topic}/doc/papers/` and a derivation from the baseline |
| How one engine does a technique | The code in `engines/{engine}/{engine}/` at the pinned commit, then `## Implementation in Inference Engines` of `topics/{topic}/doc/{topic}.md` |
| How one engine is built | The code in `engines/{engine}/{engine}/`, then `engines/{engine}/doc/architecture.md` and the module study notes next to it |
| Why this repository is built this way | `doc/architecture.md`, Design decisions |
| A number of this machine (startup time, memory, tokens per second) | `## Usage` of `engines/{engine}/doc/architecture.md`, or `## Experiment` of a module study note or of a topic note, and the records in `records/` next to it |
| The machine itself | `.claude/skills/teach_ai_system/reference.md`, Platform spec |
| What is planned or done | `doc/todo.md` |

## vLLM (`engines/vllm/vllm/`)
| Sub-question | Read |
|---|---|
| The path of a request, the processes | `docs/design/arch_overview.md`, then `vllm/v1/engine/async_llm.py`, `vllm/v1/engine/core.py` |
| Scheduling and batching | `vllm/v1/core/sched/scheduler.py` (`Scheduler.schedule`) |
| KV cache blocks, prefix caching | `docs/design/prefix_caching.md`, `docs/design/hybrid_kv_cache_manager.md`, `vllm/v1/core/kv_cache_manager.py`, `vllm/v1/core/block_pool.py` |
| Attention backends and their selection | `docs/design/attention_backends.md`, `docs/design/paged_attention.md`, `vllm/v1/attention/selector.py`, `vllm/v1/attention/backends/` |
| The forward pass on the GPU | `docs/design/model_runner_v2.md`, `vllm/v1/worker/gpu/model_runner.py` |
| CUDA graphs, `torch.compile` | `docs/design/cuda_graphs.md`, `docs/design/torch_compile.md` |
| Native kernels | `csrc/` |

## SGLang (`engines/sglang/sglang/`)
| Sub-question | Read |
|---|---|
| Scheduling and batching | `python/sglang/srt/managers/scheduler.py`, `schedule_policy.py`, `schedule_batch.py` in the same directory |
| Prefix cache, memory pools | `python/sglang/srt/mem_cache/radix_cache.py`, `memory_pool.py` |
| Attention backends | `python/sglang/srt/layers/attention/attention_registry.py`, `base_attn_backend.py` |
| The server | `python/sglang/srt/entrypoints/http_server.py`, `python/sglang/launch_server.py` |
| User documentation | `docs/docs/` |

## llama.cpp (`engines/llama.cpp/llama.cpp/`)
| Sub-question | Read |
|---|---|
| Context, batch, decode | `src/llama-context.cpp`, `src/llama-batch.cpp`, `src/llama-graph.cpp` |
| KV cache and other memory types | `src/llama-kv-cache.cpp`, `src/llama-memory.h`, `src/llama-memory-recurrent.cpp` |
| Tensor library and backends | `ggml/src/ggml.c`, `ggml/src/ggml-cpu/`, `ggml/src/ggml-cuda/` |
| Quantization and the file format | `src/llama-quant.cpp`, `ggml/src/ggml-quants.c`, `ggml/src/gguf.cpp` |
| The server | `tools/server/README.md`, `tools/server/README-dev.md` |
| Build | `docs/build.md` |

## DeepInfer (`engines/DeepInfer/DeepInfer/`, read-only on this machine)
| Sub-question | Read |
|---|---|
| What the release contains, deployment design | `README.md`, `doc/inference_deployment_qa.md` |
| Scheduler and block management (C++) | `csrc/engine/scheduler.hpp`, `csrc/engine/block_manager.hpp`, `csrc/engine/block_allocator.cpp` |
| Engine and worker (Python) | `deepinfer/engine/llm_engine.py`, `deepinfer/worker/worker.py`, `deepinfer/worker/model_runner.py` |
| Attention | `deepinfer/model_executor/layers/attention_backend.py` |

The paths above exist at the pinned commits (checked 2026-12-03). Their roles are read from file and class names, not yet from a full reading. Correct a row when an engine note finds a better entry point.

## Verify by running
- Our code: `uv run pytest` from the repository root (the root environment, CPU only).
- vLLM: the commands of "Online serving" in `engines/vllm/doc/architecture.md`. The CLI is `engines/vllm/env/.venv/bin/vllm`, and the GPU is selected with `CUDA_VISIBLE_DEVICES=1`.
- A line of engine code: `git -C engines/{engine}/{engine} blame -L <line>,<line> <path>` gives the commit and the pull request number that explain it.
- Anchor to the startup log of the server (attention backend per layer, size of the KV cache) and to the `usage` block of a reply.
- SGLang and llama.cpp have no environment yet, and DeepInfer cannot run here. For them, a claim is "read in the code", never "observed".

## Before explaining, check whether it is already written down
| Layer | Authoritative doc |
|---|---|
| Scope and structure of this repository | `doc/architecture.md` |
| A technique: its theory, its form in each engine, our experiments | `topics/{topic}/doc/{topic}.md`, the one note of the topic |
| The structure of one engine | `engines/{engine}/doc/architecture.md` and `engines/{engine}/doc/{module}.md`, then the design documents of the engine itself (`engines/vllm/vllm/docs/design/`) |
| A procedure or a measurement | `## Usage` of `engines/{engine}/doc/architecture.md`, `## Experiment` of a module study note or of a topic note |
| What changed in the original project of an engine | a new run of `pull_upstream`. No file stores a digest. |
| Writing rules for a note | `doc/CLAUDE.md` |

## What this project adds to ideal vs real
- **Ideal** is `## Theory` of the topic note, and the baseline in `topics/{topic}/src/` when it exists: one request, plain tensor operations, float32 on the CPU, no batching.
- **Real** is an engine at its pinned commit: many requests in one batch, memory in blocks, `bfloat16` weights (vLLM log), compiled kernels, CUDA graphs.
- There is no bit-exact contract between the ideal and an engine, or between two engines. An agreement is stated with a level and a tolerance, and `evaluate_ai_parity` checks it.
- Arithmetic in this project is float. Do not add an integer or quantization angle to a topic that has none. Quantization is its own topic (GGUF in llama.cpp, quantized linear layers in vLLM).
- The server applies the `generation_config.json` of the model as default sampling. A comparison of outputs must set `temperature` to 0 in the request (`engines/vllm/doc/architecture.md`, Pitfalls).

## Vocabulary already in use
| Term | Meaning |
|---|---|
| topic | one technique with its own directory in `topics/`, e.g. the KV cache |
| engine map | `## Architecture` of `engines/{engine}/doc/architecture.md`: the path of one request through the engine |
| topic note, engine architecture note, module study note | the note types of `doc/CLAUDE.md` |
| pin | the commit of an engine that the submodule records |
| learning cycle | the steps Map, Explain, Read, Experiment, Close (`doc/architecture.md`) |
| study machine | the workstation with two RTX 4090 |
| prefill, decode | the phase that processes the prompt, and the phase that produces one token per step |
| block | the unit of KV cache memory in vLLM: 64 tokens for the model of the vLLM usage runs |
| ideal against real | the comparison between `## Theory` and `## Implementation in Inference Engines` of a topic note |
