# profile_ai — Project Reference
# Workspace: inference_engines (`{workspaceFolder}`)

## Targets and the machine that reaches them
The platform spec is in `.claude/skills/teach_ai_system/reference.md`. There is one machine, the study workstation, and it is both the host and the target. Measure on GPU 1 (`CUDA_VISIBLE_DEVICES=1`). GPU 0 drives the desktop.

| Target | Reached by |
|---|---|
| vLLM on one or two RTX 4090 | `engines/vllm/env/.venv/bin/vllm` (`engines/vllm/doc/architecture.md`) |
| Code of a topic on the CPU or a GPU | `uv run python -m topics.{topic}.src.{module}` from the repository root, where `{topic}` is the dotted path of the topic (e.g. `attention.flash_attention`) |
| A script that imports vLLM | `engines/vllm/env/.venv/bin/python engines/vllm/src/{script}.py` |
| SGLang, llama.cpp | no environment yet |
| DeepInfer | not reachable: the hardware is not supported (`doc/architecture.md`, decision 10) |

## Workloads and their fixed input sets
No input set is fixed yet. The first one belongs to the workload "chat serving of `Qwen/Qwen2.5-1.5B-Instruct`" (`teach_ai_system/reference.md`). When a run fixes a set, keep the file in `engines/vllm/doc/records/inputs/` and add a row here with its checksum.

## Tools per stage
Use the user-level `references/nvidia_gpu.md` of this skill for the general CUDA tools. The table gives what exists on this machine. Only `vllm bench serve` was run in this project, one time as a command check (`engines/vllm/doc/architecture.md`, Benchmark of a running server). Check each other command with `--help` before its first run. `vllm bench <type> --help=all` prints every argument.

| Stage | Tool or project skill | Command | What to read |
|---|---|---|---|
| 1 End to end, a running server | `vllm bench serve` | the checked command in `engines/vllm/doc/architecture.md`; `--save-result --result-dir <raw dir>` writes the JSON | time to first token, time per output token, request and token throughput |
| 1 End to end, without a server | `vllm bench latency`, `vllm bench throughput`, `vllm bench startup` | `engines/vllm/env/.venv/bin/vllm bench <type> --help` | latency of one batch, offline throughput, startup time |
| 1 End to end, a sweep of settings | `vllm bench sweep` | `engines/vllm/env/.venv/bin/vllm bench sweep --help` | one result per setting |
| 2 Timeline | Nsight Systems 2024.5.1 | `nsys profile -o <out> <program>` (`/usr/local/bin/nsys`) | kernel launches, copies, synchronization, idle gaps |
| 3 Per layer | PyTorch Profiler, for code of a topic | `torch.profiler.profile(...)` in the script of the topic | time per operator |
| 4 Inside one kernel | Nsight Compute | `/usr/local/cuda/bin/ncu` (not on `PATH`) | fraction-of-peak counters |
| 5 Memory | the server log, `nvidia-smi` | `nvidia-smi --query-gpu=memory.used --format=csv -l 1` | memory of the model, blocks of the KV cache, peak memory in use |
| 6 Power and thermal | `nvidia-smi` | `nvidia-smi --query-gpu=power.draw,temperature.gpu --format=csv -l 1` | average power in the active state |

Nsight Systems and Nsight Compute are from 2024. They were not tried with the CUDA 13.0 runtime of the vLLM environment. Run a small check first and record the result under Pitfalls of the vLLM architecture note.

## From tool output to the record
| Record field | Source |
|---|---|
| `run.commit` | the pin of the engine (`git -C engines/{engine}/{engine} rev-parse HEAD`) for an engine run, the commit of this repository for a run of topic code |
| `platform.sdk_versions` | driver from `nvidia-smi`, PyTorch and FlashInfer from `engines/{engine}/env/requirements.frozen.txt`, the engine version from `vllm --version` |
| `workload.model`, `precision` | the model id, and the data type that the server log prints (`bfloat16` in the vLLM usage runs) |
| `workload.configuration` | the complete `vllm serve` command line and the complete benchmark command line |
| `summary` | the output of `vllm bench`, one entry per quantity, with the file of the output in `source_file` |
| `raw` | paths under the `raw/` directory of the run |

## Device state: how to set it and how to read it
- Before a run: `nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv`. GPU 1 must show about 17 MiB in use and 0 % utilization. A server that still runs holds almost all memory of its GPU.
- `pgrep -af "vllm serve"` must print no server of an earlier run.
- Power limit: 450 W, the default. Do not change it. Record it.
- The PCIe link reads generation 1 at idle. Read it again under load when a transfer matters: `nvidia-smi --query-gpu=pcie.link.gen.current,pcie.link.width.current --format=csv`.
- The first start of a model includes the download and the compile caches (`~/.cache/vllm/torch_compile_cache/`). State in `protocol.state` whether a run was cold or warm.

## Where records are kept
In the directory of the engine or the topic that asked the question. A baseline of an engine goes to `engines/{engine}/doc/records/profiles/<run_id>/record.json`. A run that tests a technique goes to `topics/{topic}/doc/records/profiles/<run_id>/record.json`. The raw tool output is in `raw/` next to `record.json`. Git tracks `record.json` and ignores `raw/` (`engines/.gitignore`, `topics/.gitignore`). `<run_id>` is `YYYYMMDD_{engine}_{subject}` (e.g. `20261203_vllm_serve_baseline`). The note that owns the run links to the record: `## Usage` of the engine architecture note, `## Experiment` of a module study note, or `## Experiment` of the topic note.
