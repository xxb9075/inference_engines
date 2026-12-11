# teach_ai_kernel — Project Reference
# Workspace: inference_engines (`{workspaceFolder}`)

## What this project is (one paragraph)
A study repository for LLM inference engines. The kernels of interest are the ones on the token path of a decoder: attention in its variants (full, paged, grouped-query, latent, sliding window, linear), the linear layers, normalization, and sampling. Four engines are pinned as submodules at `engines/{engine}/{engine}`. A kernel belongs to a technique, so an analysis of one kernel becomes part of the topic note `topics/{topic}/doc/{topic}.md`: the code walk in `## Implementation in Inference Engines`, the measurements in `## Experiment`.

## The backend and its source of truth
- Backend: NVIDIA GPU, CUDA, the float or library variant. Use the user-level `references/nvidia_gpu.md` of this skill. The kernels run in `bfloat16` in the vLLM usage runs.
- "Correct" is defined by the baseline of the topic in `topics/{topic}/src/` once it exists, in float32 on the CPU. Until then, it is the plain PyTorch operation at the same precision.
- There is no bit-exact contract. State a tolerance with each comparison (the starting values are in the user-level backend file), and record the check with `evaluate_ai_parity`.
- llama.cpp also has a CPU backend and integer-packed weights (GGUF quantization). That is the mixed variant. Name the variant at the start of an analysis.

## Where kernels live
| Backend | Kernel path pattern | Arithmetic helpers | Support matrix |
|---|---|---|---|
| vLLM, attention | `engines/vllm/vllm/vllm/v1/attention/backends/*.py` select and call the kernel. Compiled FlashAttention is in `engines/vllm/vllm/vllm/vllm_flash_attn/`. FlashInfer is a package of the environment (`engines/vllm/env/.venv`). | `engines/vllm/vllm/vllm/v1/attention/ops/` | `engines/vllm/vllm/docs/design/attention_backends.md`, `engines/vllm/vllm/vllm/v1/attention/backends/registry.py` |
| vLLM, native | `engines/vllm/vllm/csrc/*.cu`, `engines/vllm/vllm/csrc/attention/` | `engines/vllm/vllm/csrc/*.cuh` | none found yet |
| SGLang, attention | `engines/sglang/sglang/python/sglang/srt/layers/attention/*_backend.py` | same directory | `attention_registry.py` in that directory |
| llama.cpp, CUDA | `engines/llama.cpp/llama.cpp/ggml/src/ggml-cuda/*.cu` | `engines/llama.cpp/llama.cpp/ggml/src/ggml-cuda/common.cuh` | `engines/llama.cpp/llama.cpp/docs/ops.md` |
| llama.cpp, CPU | `engines/llama.cpp/llama.cpp/ggml/src/ggml-cpu/` | `engines/llama.cpp/llama.cpp/ggml/src/ggml-quants.c` | `engines/llama.cpp/llama.cpp/docs/ops.md` |
| DeepInfer | `engines/DeepInfer/DeepInfer/deepinfer/model_executor/layers/tilelang_ops/`, and the nested submodules in `engines/DeepInfer/DeepInfer/vendor/` (not initialized) | | `engines/DeepInfer/DeepInfer/README.md` |

The paths exist at the pinned commits (checked 2026-12-03). The precompiled install of vLLM has no build of `csrc/`, so a changed `.cu` file has no effect in `engines/vllm/env` (`doc/architecture.md`, decision 12).

## Reference implementations to append after the public one
None yet. When a topic has a baseline in `topics/{topic}/src/`, show it after the PyTorch reference and before the engine kernel.

## Machine numbers
The platform spec and the machine numbers are in `.claude/skills/teach_ai_system/reference.md`.

| Target | Ridge I* | How to get ops, bytes and time of one operator | Source (path) |
|---|---|---|---|
| RTX 4090 | not measured here. The user-level `teach_ai_system/references/nvidia_gpu.md` gives 82 FLOP/byte for FP32 from memory of the datasheet: an estimate. | Ops and bytes: derive them from the shapes in `.claude/skills/teach_visualize/reference.md`. Time: `profile_ai`, stages 3 and 4. | none yet |

## Measurement
No `profile_ai` record exists yet. Records will be in `topics/{topic}/doc/records/profiles/<run_id>/record.json`.

## Verify by running
- Which attention backend a model uses: start the server as in `engines/vllm/doc/architecture.md` and read the table "Backends selected" in the log.
- Force another backend to compare: `vllm serve <model> --attention-backend <NAME>`. `FLASH_ATTN`, `TRITON_ATTN`, and `FLASHINFER` start for the model of the vLLM usage runs on this machine (`engines/vllm/doc/architecture.md`). The names are in `engines/vllm/vllm/vllm/v1/attention/backends/registry.py`. (the flag is in `vllm serve --help=all`, and `engines/vllm/vllm/docs/getting_started/quickstart.md:323` shows it with `FLASH_ATTN`).
- A reference kernel of our own: `uv run pytest` from the repository root.

## Measured behaviour already written down
| Op | Report | Result to anchor to |
|---|---|---|
| Attention of `Qwen/Qwen3.5-2B` in vLLM | `engines/vllm/doc/architecture.md` | vLLM selected `FLASH_ATTN` (FlashAttention 2) for the 6 full-attention layers and `GDN_ATTN` for the 18 Gated DeltaNet layers. No timing yet. |
