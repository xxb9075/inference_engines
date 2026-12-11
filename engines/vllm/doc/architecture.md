# vLLM - Architecture

**Last Updated**: 2026-12-08
**Commit**: `vllm` at `4cc0dd4cb9` (`v0.35.0`)

vLLM is the first engine of the study, and each topic is read here first. This note is about vLLM as a whole: where its code is, and how we build and run it on the study machine. Paths in this note start at `engines/vllm/` or, for a citation of vLLM code, at `engines/vllm/vllm/`.

## Structure

```
engines/vllm/
├── vllm/                          # the submodule, installed as editable
│   ├── vllm/                      # the Python package: entrypoints/, engine/, v1/, model_executor/, ...
│   ├── csrc/                      # C++ and CUDA sources
│   ├── rust/                      # Rust sources
│   ├── docs/, examples/           # the documentation and the examples of vLLM
│   └── tests/                     # the tests of vLLM itself
├── env/
│   ├── install.sh                 # the build procedure
│   ├── requirements.frozen.txt    # what the resolver installed, without the editable vLLM
│   └── .venv/                     # gitignored
├── doc/
│   ├── architecture.md            # this note
│   └── entrypoints.md             # each way to use vLLM, its parameters, and our script for it
├── src/                           # one script per way to use vLLM (entrypoints.md, Structure)
└── test/
    └── test_openai_server.py      # three checks of a running server through its HTTP API
```

## Usage

All commands run from the repository root.

### Setup

| Item | Value | Source |
|---|---|---|
| Machine | AMD Ryzen 9 9950X (16 cores, 32 threads), 121 GiB RAM, Ubuntu 26.04.1 LTS | `lscpu`, `free -g`, `lsb_release -ds` |
| GPUs | 2 x NVIDIA GeForce RTX 4090, 24564 MiB each, compute capability 8.9 | `nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv` |
| Driver | 580.196.07, reports CUDA 13.0 | header of `nvidia-smi` |
| Engine | vLLM at `4cc0dd4cb9`, the release tag `v0.35.0`, installed as `0.35.0+precompiled` | `git -C engines/vllm/vllm describe --tags`, `vllm --version` |
| PyTorch | `2.14.0+cu130` | `env/requirements.frozen.txt:188` |
| Model | `Qwen/Qwen3.5-2B` at the revision `15852e8c16`, the newest Qwen family with a model that fits one RTX 4090 | `models/catalog.toml` |

```mermaid
flowchart LR
    S[vllm/<br/>Python source, editable] --> V[env/.venv]
    W[wheel of the commit<br/>wheels.vllm.ai] -->|compiled extensions| S
    V -->|vllm serve| A[API server process]
    A --> C[EngineCore process<br/>GPU 1]
    Q[curl] -->|/v1/chat/completions| A
```

### Environment

`env/install.sh` builds the environment. It runs the Python-only install of `vllm/docs/getting_started/installation/gpu.cuda.inc.md:114`, then `vllm download-kernels`. All commands in this note run from the repository root.

```bash
engines/vllm/env/install.sh
```

The script ends with `flashinfer-jit-cache installed successfully`. Builds with a warm uv cache took 28 s to 31 s on 2026-12-03. The first build downloads several GiB and was not timed. `du -sh engines/vllm/env/.venv` reports 19G.

The pin is a release tag. A release tag is on a release branch, not on `main`. Without help, `setup.py` takes the wheel of the commit where the release branch left `main` (`vllm/setup.py:1213`), and that wheel does not have the fixes of the release. So `install.sh` sets `VLLM_PRECOMPILED_WHEEL_COMMIT` to the pinned commit. vLLM published a wheel for that commit, and the install used it without an error.

- Download the model before the first start: `uv run python -m models.src.fetch qwen3_5_2b` (4.3 GB, 49 s on 2026-12-08).
- Run the CLI by its path, `engines/vllm/env/.venv/bin/vllm`. No activation is necessary, and the shell keeps the root environment.
- Select the GPU with `CUDA_VISIBLE_DEVICES=1`. GPU 0 drives the desktop (232 MiB in use when idle), so GPU 1 gives the cleaner measurement.
- Build the environment again after each move of the vLLM pin. The compiled extensions come from the wheel of one commit, and they must match the Python code.

### Online serving

Start the server:

```bash
CUDA_VISIBLE_DEVICES=1 engines/vllm/env/.venv/bin/vllm serve Qwen/Qwen3.5-2B \
  --revision 15852e8c16360a2fea060d615a32b45270f8a8fc --port 8000
```

The server is ready when `curl http://127.0.0.1:8000/health` returns status 200. Then send one request:

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen3.5-2B","messages":[{"role":"user","content":"In one sentence, what is a KV cache in LLM inference?"}],"max_tokens":64,"temperature":0}'
```

The reply is a `chat.completion` object with one choice and a `usage` block. Stop the server with Ctrl-C. The other ways to use vLLM, the clients, and the parameters are in [entrypoints.md](entrypoints.md).

What the server log reported on 2026-12-08, with the weights in the cache and the compiled kernels from an earlier start:

| Quantity | Value | Log source |
|---|---|---|
| Time from start to a healthy server | 26.2 s. The first start of this model took 80.4 s. | wall clock around the start |
| Engine initialization (profile, KV cache, warm-up) | 7.30 s, of which 2 s was the capture of the CUDA graphs (0.56 GiB). The first start took 53.95 s. | `core.py:452`, `model_runner.py:1247` |
| Compilation | none: the compilation mode of this model is `NONE` | `core.py:156` |
| Memory of the model | 4.18 GiB, weights in `bfloat16`, the vision encoder included | `model_runner.py:461` |
| Layers and their backend | 6 full-attention layers with `FLASH_ATTN`, 18 Gated DeltaNet layers with `GDN_ATTN`, and 24 attention blocks of the vision encoder with `FLASH_ATTN` | `utils.py:415` |
| KV cache | 17.37 GiB available, 2300 blocks of 576 tokens (15.16 GiB) | `gpu_worker.py:866`, `interface.py:1208`, `extensible_kv_cache.py:546` |
| Maximum concurrency at 262,144 tokens per request | 4.95x | `kv_cache_utils.py:1218` |
| GPU memory in use while the server ran | 21,649 MiB of 24,564 MiB | `nvidia-smi --query-gpu=memory.used` |
| Tokens of the test request | 26 prompt, 43 completion | `usage` in the reply |

The log file names are the modules of vLLM that printed each line. Line numbers are those of the pinned commit. The first start spent 46 s in the profile run, between the line of the encoder cache and the line of the available memory. The second start did not. The Triton kernels of the Gated DeltaNet layers were then in the cache of Triton (`~/.triton/cache`). That they caused the 46 s is inferred, not measured.

The size of the KV cache follows from the model. Qwen3.5-2B is a hybrid model. In its config, 6 of the 24 layers are full attention (every fourth layer). The other 18 are Gated DeltaNet, a linear attention with a state of fixed size. The two kinds of layer need two kinds of memory:

| Layer kind | Memory of one layer | Arithmetic |
|---|---|---|
| Full attention: a key and a value per token, per key-value head | 2048 bytes per token | `2 x 2 heads x 256 head dim x 2 bytes` (`bfloat16`) |
| Gated DeltaNet: a recurrent state and a convolution state per request | 1,085,440 bytes per request, for any length | state `16 heads x 128 x 128 x 4 bytes` (`float32`, `mamba_ssm_dtype` in the config) plus convolution `3 x 6144 x 2 bytes` |

vLLM puts both kinds into one pool of blocks, so a block must hold either one page of attention or one state. It picks the smallest attention block that is not smaller than the state (`vllm/platforms/interface.py:1196`). `1,085,440 / 2048 = 530` tokens, rounded up to 576. That is a multiple of 64, which suggests an alignment of 64 tokens (inferred). One page is then `576 x 2048 = 1,179,648` bytes. vLLM pads the state by 8.68 % to that size (`interface.py:1229`), and `1,179,648 / 1,085,440 = 1.0868`. The layers form 4 groups of 6: one group of full-attention layers and three groups of Gated DeltaNet layers. One block number covers one page in each of 6 layers, so a block is `6 x 1,179,648 = 7,077,888` bytes. 15.16 GiB then holds 2300 blocks, the value in the log.

A request at the full context of 262,144 tokens holds 456 blocks of attention (`262144 / 576`, rounded up). It also holds 3 blocks in each Gated DeltaNet group, because prefix caching is on (`vllm/v1/core/single_type_kv_cache_manager.py:1892`). That is 465 blocks, and `2300 / 465 = 4.95`. The log line "GPU KV cache size: 1,296,626 tokens" is this concurrency times 262,144 (`vllm/v1/core/kv_cache_utils.py:1199`). It is not the number of tokens in the cache. One token costs `6 x 2048 = 12,288` bytes of KV cache. The previous model, Qwen2.5-1.5B with 28 attention layers, needed 28,672 bytes.

### Checks of a running server

With the server of "Online serving" up, the root pytest runs the tests of `test/`:

```bash
ENGINE_BASE_URL=http://127.0.0.1:8000 uv run pytest -m engine engines/vllm
```

The three tests passed on 2026-12-08. The first test compares two code paths of the server: `usage.prompt_tokens` of a chat completion must equal `count` of the `/tokenize` endpoint for the same messages. The second test sends one request two times at temperature 0 and expects the same text. The third test sends the request as a stream and expects the text of the request without a stream. Without `ENGINE_BASE_URL` the tests skip, and `uv run pytest` without `-m engine` deselects them.

### Offline inference

The `LLM` class (`vllm/entrypoints/llm.py:63`) loads the model in the Python process and needs no server. `src/offline_chat.py` sends four chat prompts as one batch:

```bash
CUDA_VISIBLE_DEVICES=1 engines/vllm/env/.venv/bin/python engines/vllm/src/offline_chat.py
```

One run on 2026-12-08 took 22.4 s of wall time in total, and 0.20 s for the batch of 122 generated tokens. The startup of the engine is almost all of the time. [entrypoints.md](entrypoints.md) has this script, `LLM.generate`, `AsyncLLM`, and `vllm run-batch`.

### Benchmark of a running server

With the server of "Online serving" up, `vllm bench serve` sends generated prompts and prints the latency and throughput table:

```bash
engines/vllm/env/.venv/bin/vllm bench serve --model Qwen/Qwen3.5-2B \
  --base-url http://127.0.0.1:8000 --dataset-name random \
  --random-input-len 256 --random-output-len 64 --num-prompts 40 --max-concurrency 8
```

The command was checked on 2026-12-08 with these small values. 40 of 40 requests succeeded in 1.95 s. The mean time to first token was 49.4 ms, and the mean time per output token was 5.41 ms. The throughput was 1310 output tokens per second. That run is a check of the command, not a baseline. It had no warm-up, one repeat, and no record. A baseline with a fixed protocol is a planned task.

### Attention backend

The attention backend can be forced at the start of the server. Three backends started and answered for this model on the RTX 4090 on 2026-12-08: `FLASH_ATTN` (the default choice), `TRITON_ATTN`, and `FLASHINFER`. The flag changed only the 6 full-attention layers. The vision encoder kept `FLASH_ATTN`, and the 18 Gated DeltaNet layers kept `GDN_ATTN`. The backends were not compared.

```bash
CUDA_VISIBLE_DEVICES=1 engines/vllm/env/.venv/bin/vllm serve Qwen/Qwen3.5-2B \
  --revision 15852e8c16360a2fea060d615a32b45270f8a8fc --port 8000 --attention-backend TRITON_ATTN
```

### Models tried

| Model | Date | What worked | What did not |
|---|---|---|---|
| `Qwen/Qwen2.5-1.5B-Instruct` | 2026-12-03 to 2026-12-08 | serving, tests, offline batch, benchmark, three attention backends | nothing found. Replaced by Qwen3.5-2B, a newer family. |
| `Qwen/Qwen3.5-2B` | 2026-12-08 | every way of [entrypoints.md](entrypoints.md), tests, benchmark, three attention backends, the thinking mode with `--reasoning-parser qwen3` | not tried: images, tool calls, multi-token prediction |

### Pitfalls

- The first `uv venv --python 3.12` selected the interpreter of conda (`~/anaconda3/bin/python3`). The script now passes `--managed-python`, so the environment does not depend on conda.
- The forks have no tags (`git tag` printed 0 lines in each submodule). vLLM derives its version from the tags (`setuptools-scm`, `vllm/pyproject.toml:8`). The tags were fetched from the remote `upstream` before the build. A build without the tags was not tested.
- vLLM takes almost all memory of the GPU for the KV cache by default. The log says "Desired GPU memory utilization is (1.0, 23.52 GiB)" (`gpu_worker.py:1237`). A second process on the same GPU then has no memory. `--gpu-memory-utilization` and `--kv-cache-memory-bytes` limit it. The scripts of `src/` use the first one through the `LLM` class.
- The model repository has no `generation_config.json`, so the server samples with the defaults of the request class: `temperature` 1.0 and no penalty (`vllm/entrypoints/openai/chat_completion/protocol.py:736`). A request that needs a repeatable output must set `temperature` to 0 itself.
- Without `--revision`, vLLM asks the Hugging Face Hub for the newest commit of the repository. A new commit can then change the weights, the tokenizer, or the chat template of a measurement. Pass the revision of `models/catalog.toml`.
- A failed GPU 0 also stops vLLM on GPU 1. vLLM asks NVML for the name of every GPU at startup (`vllm/platforms/cuda.py:1060`), and `CUDA_VISIBLE_DEVICES=1` does not hide GPU 0 from NVML. When GPU 0 failed (`nvidia-smi`: "Unable to determine the device handle for GPU0"), vLLM stopped with `NVMLError_Unknown`. A reboot cleared it.
- On Ctrl-C the log shows `force killing remaining process EngineCore` and a warning about one leaked semaphore. The GPU memory was free after the stop (17 MiB in use), so no action was necessary.

## Core Modules

### Entrypoints (`vllm/entrypoints/`)

The entrypoints turn a call of a user into requests to the engine. The input is a Python call, an HTTP request, or a file of requests. The output is a `RequestOutput` object, a JSON reply, or a stream of chunks. The main files are `vllm/entrypoints/llm.py:63` (the `LLM` class) and `vllm/entrypoints/launchers/api_server/entry.py:164` (the server). The study note is [entrypoints.md](entrypoints.md).
