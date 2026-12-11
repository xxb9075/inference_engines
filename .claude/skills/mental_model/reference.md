# mental_model — Project Reference
# Workspace: inference_engines (`{workspaceFolder}`)

A mental model of a topic becomes the opening of its note `topics/{topic}/doc/{topic}.md`: the intro, and "Why it exists" of `## Theory`. A mental model of an engine becomes the engine map: `## Architecture`, `## Structure`, and `## Core Modules` of `engines/{engine}/doc/architecture.md`. A mental model of one module becomes the opening of its study note `engines/{engine}/doc/{module}.md`. Engine paths in the table start at `engines/{engine}/{engine}/` and are valid for the pinned commit.

## What to skim per subsystem
| Subsystem | Driver (read fully) | Participants (skim the top) | Owning doc |
|---|---|---|---|
| This repository | `doc/architecture.md` | `CLAUDE.md`, `doc/todo.md` | `doc/architecture.md` |
| vLLM: path of a request | `vllm/v1/engine/core.py` (`EngineCore`) | `vllm/entrypoints/openai/api_server.py`, `vllm/v1/engine/async_llm.py` (`AsyncLLM`), `vllm/v1/core/sched/scheduler.py`, `vllm/v1/worker/gpu/model_runner.py` | `docs/design/arch_overview.md` in the submodule |
| vLLM: KV cache | `vllm/v1/core/kv_cache_manager.py` (`KVCacheManager`) | `vllm/v1/core/block_pool.py` (`BlockPool`), `vllm/v1/kv_cache_interface.py`, `vllm/v1/core/kv_cache_utils.py` | `docs/design/prefix_caching.md`, `docs/design/hybrid_kv_cache_manager.md` |
| vLLM: attention | `vllm/v1/attention/selector.py` | `vllm/v1/attention/backends/registry.py`, `flash_attn.py`, `flashinfer.py`, `linear_attn.py`, `mla/` in `backends/` | `docs/design/attention_backends.md`, `docs/design/paged_attention.md` |
| SGLang: path of a request | `python/sglang/srt/managers/scheduler.py` (`Scheduler`) | `python/sglang/srt/entrypoints/http_server.py`, `python/sglang/srt/managers/tokenizer_manager.py`, `python/sglang/srt/model_executor/model_runner.py` | `docs/docs/` in the submodule |
| SGLang: prefix cache | `python/sglang/srt/mem_cache/radix_cache.py` (`RadixCache`) | `python/sglang/srt/mem_cache/memory_pool.py`, `base_prefix_cache.py` | none found yet |
| llama.cpp: decode of one batch | `src/llama-context.cpp` | `src/llama-graph.cpp`, `src/llama-kv-cache.cpp`, `ggml/src/ggml-backend.cpp` | `docs/` in the submodule |
| DeepInfer: engine loop | `deepinfer/engine/llm_engine.py` | `csrc/engine/scheduler.hpp`, `csrc/engine/block_manager.hpp`, `deepinfer/worker/model_runner.py` | `README.md`, `doc/inference_deployment_qa.md` |

The paths exist at the pinned commits (checked 2026-12-03). The driver of each engine row is a first guess from file and class names. Replace it when the overview note of that engine is written.

## Named patterns already in use
| Name | Where it shows up | One line |
|---|---|---|
| two collections | `doc/architecture.md` | `engines/` explains how an engine is built, `topics/` explains a technique across the engines |
| engine map | `## Architecture` of `engines/{engine}/doc/architecture.md` | the path of one request, and the box that each engine section of a topic note starts from |
| learning cycle | `doc/architecture.md`, root `CLAUDE.md` | Map, Explain, Read, Experiment, Close: one artefact per step |
| pin | `engines/CLAUDE.md` | the submodule commit that makes each `path:line` citation valid |
| ideal against real | topic notes | `## Theory` is the ideal, the engine at its pin in `## Implementation in Inference Engines` is the real |
| one interface | `doc/architecture.md`, decision 14 | our tools reach every engine through the OpenAI-compatible HTTP API |
| run by path | `engines/CLAUDE.md` | call `engines/{engine}/env/.venv/bin/{cli}`, never activate |

## Anchors worth reusing
- An engine exists because a model alone serves one request at a time, and a GPU is paid for by the hour. Most engine design is a way to share one GPU among many requests.
- Decode produces one token per step and reads all earlier tokens. The KV cache trades memory for that repeated work, so memory management of the KV cache is the centre of an engine.
- The cost of attention grows with the length of the context, in compute and in KV memory. Each efficient attention variant bounds one of the two.
- A note is true only at a pin. The engines land many commits each day, so a claim without a commit has no meaning.
- On the study machine one RTX 4090 has 24 GiB. In the vLLM usage runs the server gave 15.16 GiB of it to the KV cache of a model with 4.18 GiB of weights (Qwen3.5-2B).

## Check the shape is real
```bash
git submodule status                                              # the pins
ls engines/vllm/vllm/vllm/v1/attention/backends/                       # the attention backends that exist
grep -n "class Scheduler\|def schedule" engines/vllm/vllm/vllm/v1/core/sched/scheduler.py
grep -n "class KVCacheManager" engines/vllm/vllm/vllm/v1/core/kv_cache_manager.py
grep -n "class RadixCache" engines/sglang/sglang/python/sglang/srt/mem_cache/radix_cache.py
grep -rn "<caller>" engines/{engine}/{engine}/<package>/ --include=*.py | head     # confirm that an arrow exists
```
