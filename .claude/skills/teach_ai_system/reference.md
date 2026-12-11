# teach_ai_system — Project Reference
# Workspace: inference_engines (`{workspaceFolder}`)

The platform is one workstation, the study machine. The general platform file is the user-level `references/nvidia_gpu.md` of this skill. This file adds the values of this machine. An analysis of where the time and the memory of an engine go goes to `## Usage` of `engines/{engine}/doc/architecture.md` when it is about the whole engine, and to `## Experiment` of a module study note when it is about one module. An analysis that tests one technique goes to `## Experiment` of `topics/{topic}/doc/{topic}.md`.

## Workloads
| Workload | Metric | Target | Duty cycle | State and phases | Accuracy budget |
|---|---|---|---|---|---|
| Chat serving of `Qwen/Qwen3.5-2B` with vLLM on one GPU, thinking off | time to first token, tokens per second per request, total tokens per second | none set: the study compares settings, it has no product target | interactive, set by the load generator | prefill, then decode with the KV cache and the Gated DeltaNet states as state | no change of weights: `bfloat16` as shipped |

Add a row when a run fixes a new workload (a larger model, two GPUs, another engine).

## Platform spec
| Angle | Part | Study workstation | Source |
|---|---|---|---|
| Compute | Processors | 1 x AMD Ryzen 9 9950X (16 cores, 32 threads). 2 x NVIDIA GeForce RTX 4090. | `lscpu`, `nvidia-smi` |
| Compute | Capability | GPU compute capability 8.9. Tensor-core formats: not checked here, see the vendor documentation of the generation. | `nvidia-smi --query-gpu=compute_cap --format=csv` |
| Memory | Levels | Host: L1d 768 KiB, L2 16 MiB, L3 64 MiB in total, DRAM 121 GiB. GPU: 24564 MiB global memory per card. | `lscpu`, `free -g`, `nvidia-smi --query-gpu=memory.total --format=csv` |
| Memory | Limits | 24564 MiB per GPU. GPU 0 also holds the desktop (232 MiB in use at idle, 2026-12-03). No memory is shared between the two GPUs. | `nvidia-smi` |
| Control | Placement | The engine selects a backend per layer. vLLM prints the table at startup (e.g. `FLASH_ATTN` for 28 attention layers). | server log, `engines/vllm/doc/architecture.md` |
| Control | Handoffs | Not measured. vLLM runs an API server process and an `EngineCore` process (seen in the log prefixes). | server log |
| Control | Clocks and power | Power limit 450 W per GPU (the default limit). | `nvidia-smi --query-gpu=power.limit,power.default_limit --format=csv` |
| Control | Software path | Driver 580.159.03 (reports CUDA 13.0). vLLM environment: Python 3.12, PyTorch `2.14.0+cu130`, FlashInfer 0.7.6. System toolkit: `/usr/local/cuda` is CUDA 12.6, and `nvcc` on `PATH` is 12.4. Ubuntu 25.10, kernel 6.17. | `nvidia-smi`, `engines/vllm/env/requirements.frozen.txt`, `nvcc --version`, `readlink -f /usr/local/cuda` |
| Communication | Links | Host to each GPU: PCIe, width 8 of 16, generation 1 of 4 when idle. The value under load was not read. GPU to GPU: through the PCIe host bridge (`PHB`), no direct link. | `nvidia-smi --query-gpu=pcie.link.gen.current,pcie.link.width.current --format=csv`, `nvidia-smi topo -m` |

## Machine numbers
| Device | Processor | P | Memory levels (size, bandwidth) | Fixed costs | Source (path) |
|---|---|---|---|---|---|
| Study workstation | RTX 4090 | not measured here | 24564 MiB global memory. Bandwidth not measured here. | `t_0` not measured | The user-level `references/nvidia_gpu.md` §2 has values for the RTX 4090 from memory of the datasheet (82.6 TFLOPS FP32, 1 008 GB/s). Treat them as estimates until a lab measures them. |
| Study workstation | Ryzen 9 9950X | not measured | DRAM 121 GiB. Bandwidth not measured. | | `lscpu`, `free -g` |

## Where the census comes from
- Model shapes: `config.json` of the model in `~/.cache/huggingface/hub/`. The worked shapes of the running example are in `.claude/skills/teach_visualize/reference.md`.
- Placement and memory budget: the startup log of `vllm serve` (backend per layer, memory of the model, blocks of the KV cache).
- Tokens of a request: the `usage` block of the reply.
- Operation counts: none yet. Derive them in `## Theory` of the topic note, and state the formula.

## Measurement
No `profile_ai` record exists yet. Records will be in `doc/records/profiles/<run_id>/record.json` of the engine or the topic.

## Measured behaviour already written down
| Workload | Device | Report | Result to anchor to |
|---|---|---|---|
| Startup of `vllm serve` with `Qwen/Qwen3.5-2B` | GPU 1 | `engines/vllm/doc/architecture.md` | 26.2 s to a healthy server with the weights and the Triton kernels in their caches, 7.30 s of engine initialization |
| Memory of the same server | GPU 1 | `engines/vllm/doc/architecture.md` | 4.18 GiB for the model, 15.16 GiB for 2300 KV blocks of 576 tokens, 21,649 MiB in use by `nvidia-smi` |

## Lever notes
| Dir | Level | Lever on this project | Gap class it closes | Evidence (path) |
|---|---|---|---|---|
| none measured yet | | | | |
