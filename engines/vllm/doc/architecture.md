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
│   └── architecture.md            # this note
├── src/
│   └── offline_generate.py        # offline batched inference with the `LLM` class
└── test/
    └── test_openai_server.py      # two checks of a running server through its HTTP API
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
| Model | `Qwen/Qwen2.5-1.5B-Instruct`, the model of the vLLM quickstart | `vllm/docs/getting_started/quickstart.md:214` |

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

- Run the CLI by its path, `engines/vllm/env/.venv/bin/vllm`. No activation is necessary, and the shell keeps the root environment.
- Select the GPU with `CUDA_VISIBLE_DEVICES=1`. GPU 0 drives the desktop (232 MiB in use when idle), so GPU 1 gives the cleaner measurement.
- Build the environment again after each move of the vLLM pin. The compiled extensions come from the wheel of one commit, and they must match the Python code.

### Online serving

Start the server:

```bash
CUDA_VISIBLE_DEVICES=1 engines/vllm/env/.venv/bin/vllm serve Qwen/Qwen2.5-1.5B-Instruct --port 8000
```

The server is ready when `curl http://127.0.0.1:8000/health` returns status 200. Then send one request:

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen2.5-1.5B-Instruct","messages":[{"role":"user","content":"In one sentence, what is a KV cache in LLM inference?"}],"max_tokens":64,"temperature":0}'
```

The reply is a `chat.completion` object with one choice and a `usage` block. Stop the server with Ctrl-C.

What the server log reported on 2026-12-08, with the weights already in the cache:

| Quantity | Value | Log source |
|---|---|---|
| Time from start to a healthy server | 34 s. The first run also downloads the weights: 28.2 s of a 72 s start on 2026-12-03, at the previous pin. | wall clock around the start, `weight_utils.py:505` |
| Engine initialization (profile, KV cache, warm-up) | 13.20 s, of which 6.75 s was `torch.compile` | `core.py:445` |
| Memory of the model | 2.97 GiB, weights in `bfloat16` | `model_runner.py:461`, `utils.py:415` |
| Attention backend | `FLASH_ATTN` (FlashAttention 2) for all 28 layers | `utils.py:415`, `flash_attn.py:1201` |
| KV cache | 10400 blocks, 17.77 GiB, 665,600 tokens, so 64 tokens per block (`665600 / 10400`) | `extensible_kv_cache.py:546`, `kv_cache_utils.py:1218` |
| GPU memory in use while the server ran | 22487 MiB of 24564 MiB | `nvidia-smi --query-gpu=memory.used` |
| Tokens of the test request | 43 prompt, 43 completion | `usage` in the reply |

The log file names are the modules of vLLM that printed each line. Line numbers are those of the pinned commit.

The size of the KV cache follows from the model. The configuration of the model gives 28 layers, 2 key-value heads, and a head dimension of 128 (`hidden_size / num_attention_heads = 1536 / 12`). One token then needs `2 x 28 x 2 x 128 x 2 bytes = 28,672 bytes`: a key and a value, per layer, per key-value head, in `bfloat16`. One block of 64 tokens needs 1,835,008 bytes, and 10400 blocks need 17.77 GiB. That is the value in the log.

### Checks of a running server

With the server of "Online serving" up, the root pytest runs the tests of `test/`:

```bash
ENGINE_BASE_URL=http://127.0.0.1:8000 uv run pytest -m engine engines/vllm
```

Both tests passed on 2026-12-08. The first test compares two code paths of the server: `usage.prompt_tokens` of a chat completion must equal `count` of the `/tokenize` endpoint for the same messages. The second test sends one request two times at temperature 0 and expects the same text. Without `ENGINE_BASE_URL` the tests skip, and `uv run pytest` without `-m engine` deselects them.

### Offline inference

The `LLM` class (`vllm/entrypoints/llm.py:187`) loads the model in the Python process and needs no server. `src/offline_generate.py` sends four chat prompts as one batch with `LLM.chat` (`vllm/entrypoints/llm.py:641`). The script imports vLLM, so it runs with the Python of the vLLM environment:

```bash
CUDA_VISIBLE_DEVICES=1 engines/vllm/env/.venv/bin/python engines/vllm/src/offline_generate.py
```

One run on 2026-12-08 took 25 s of wall time in total. The batch itself took 0.13 s for 87 generated tokens, so the startup of the engine is almost all of the time. The script sets `gpu_memory_utilization=0.5` and `max_model_len=4096`. The log then reports 8.04 GiB of available KV cache memory and a cache of 4384 blocks (7.49 GiB, 280,576 tokens). The server with its defaults had 10400 blocks. The gap between 8.04 GiB and 7.49 GiB is not explained yet.

The replies of this small model are fluent, and some are wrong (e.g. it describes a KV cache as a key-value store). Do not use them as facts.

### Benchmark of a running server

With the server of "Online serving" up, `vllm bench serve` sends generated prompts and prints the latency and throughput table:

```bash
engines/vllm/env/.venv/bin/vllm bench serve --model Qwen/Qwen2.5-1.5B-Instruct \
  --base-url http://127.0.0.1:8000 --dataset-name random \
  --random-input-len 256 --random-output-len 64 --num-prompts 40 --max-concurrency 8
```

The command was checked on 2026-12-08 with these small values. 40 of 40 requests succeeded in 1.80 s. The mean time to first token was 40 ms, and the throughput was 1419 output tokens per second. That run is a check of the command, not a baseline. It had no warm-up, one repeat, and no record. A baseline with a fixed protocol is a planned task.

### Attention backend

The attention backend can be forced at the start of the server. Three backends started and reached a healthy server for this model on the RTX 4090 on 2026-12-08: `FLASH_ATTN` (the default choice), `TRITON_ATTN`, and `FLASHINFER`. They were not compared.

```bash
CUDA_VISIBLE_DEVICES=1 engines/vllm/env/.venv/bin/vllm serve Qwen/Qwen2.5-1.5B-Instruct --port 8000 --attention-backend TRITON_ATTN
```

### Pitfalls

- The first `uv venv --python 3.12` selected the interpreter of conda (`~/anaconda3/bin/python3`). The script now passes `--managed-python`, so the environment does not depend on conda.
- The forks have no tags (`git tag` printed 0 lines in each submodule). vLLM derives its version from the tags (`setuptools-scm`, `vllm/pyproject.toml:8`). The tags were fetched from the remote `upstream` before the build. A build without the tags was not tested.
- vLLM takes almost all memory of the GPU for the KV cache by default (the log says "Desired GPU memory utilization is (1.0, 23.52 GiB)"). A second process on the same GPU then has no memory. `--gpu-memory-utilization` and `--kv-cache-memory-bytes` limit it (both are in `vllm serve --help=all`). `src/offline_generate.py` uses the first one through the `LLM` class. The flags of the server were not tried.
- The server applies the `generation_config.json` of the model as default sampling (`temperature` 0.7, `top_p` 0.8, `top_k` 20, `repetition_penalty` 1.1). A request that needs a repeatable output must set `temperature` to 0 itself.
- On Ctrl-C the log shows `force killing remaining process EngineCore` and a warning about one leaked semaphore. The GPU memory was free after the stop (17 MiB in use), so no action was necessary.
