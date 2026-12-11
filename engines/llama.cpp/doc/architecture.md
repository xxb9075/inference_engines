# llama.cpp - Architecture

**Last Updated**: 2026-12-08
**Commit**: `llama.cpp` at `1579b0254` (`v1.1.1`, build `b12977`)

llama.cpp is the engine of the on-device track. It runs a model without Python and without PyTorch. The model is one GGUF file, and the ggml library computes the graph on the CPU or on a GPU backend. This note is about llama.cpp as a whole: where its code is, and how we build and run it on the study machine. Paths in this note start at `engines/llama.cpp/` or, for a citation of llama.cpp code, at `engines/llama.cpp/llama.cpp/`.

## Structure

```
engines/llama.cpp/
├── llama.cpp/                     # the submodule, built with CMake
│   ├── include/llama.h            # the C API of libllama
│   ├── src/                       # libllama: model loading, the context, the KV cache, the sampler
│   ├── ggml/                      # the tensor library: ggml/src/ggml-cpu/, ggml/src/ggml-cuda/, other backends
│   ├── tools/                     # the programs: server/, completion/, cli/, llama-bench/, quantize/, perplexity/
│   ├── common/                    # code that the programs share: arguments, the download from Hugging Face
│   ├── gguf-py/                   # the Python reader and writer of GGUF, installed as editable
│   ├── convert_hf_to_gguf.py      # the conversion of a Hugging Face model to GGUF
│   └── docs/, tests/              # the documentation and the tests of llama.cpp itself
├── env/
│   ├── install.sh                 # the build procedure
│   ├── requirements.frozen.txt    # what the resolver installed, without the editable gguf-py
│   ├── .venv/                     # gitignored: the CUDA toolkit and the Python of the conversion
│   └── build/                     # gitignored: cuda/, cpu/ (from install.sh), vscode/ (the debug build)
├── doc/
│   └── architecture.md            # this note
├── src/
│   └── gguf_info.py               # the model shape, the tensor types, and the KV cache size of one GGUF file
└── test/
    └── test_openai_server.py      # two checks of a running llama-server through its HTTP API
```

## Usage

All commands run from the repository root.

### Setup

| Item | Value | Source |
|---|---|---|
| Machine | AMD Ryzen 9 9950X (16 cores, 32 threads, AVX-512 with VNNI and BF16), Ubuntu 26.04.1 LTS, glibc 2.43 | `lscpu`, `lsb_release -ds`, `ldd --version` |
| GPUs | 2 x NVIDIA GeForce RTX 4090, compute capability 8.9 | `nvidia-smi` |
| Driver | 580.196.07, reports CUDA 13.0 | header of `nvidia-smi` |
| Compilers | gcc 15.2.0 for C and C++, nvcc 13.5.79 for CUDA, CMake 4.2.3, Ninja 1.13.2, ccache 4.12.3 | `--version` of each tool |
| Engine | llama.cpp at `1579b0254`, the release tag `v1.1.1`, version `1.1.1-dev (build 12977, commit 1579b0254)` | `llama-server --version` |
| Model | `Qwen/Qwen2.5-1.5B-Instruct`, the first model of the vLLM note, as the f16 GGUF file of `Qwen/Qwen2.5-1.5B-Instruct-GGUF` | the Hugging Face repository of Qwen |

```mermaid
flowchart LR
    S[llama.cpp/<br/>C, C++, CUDA source] -->|CMake, gcc, nvcc| B[env/build/cuda<br/>env/build/cpu]
    T[env/.venv<br/>CUDA 13.5 from pip] -->|nvcc, cuBLAS| B
    H[Hugging Face cache<br/>GGUF file] -->|-hf| L[llama-server<br/>GPU 1]
    B --> L
    Q[curl] -->|/v1/chat/completions| L
```

### Environment

`env/install.sh` builds the environment. It follows the CPU build and the CUDA section of `docs/build.md:173`. It makes three things:

1. `env/.venv`, with Python 3.12 managed by uv. It holds the CUDA toolkit from the NVIDIA pip packages (nvcc, the runtime, CCCL, cuBLAS). It also holds the Python of the conversion scripts (`requirements/requirements-convert_hf_to_gguf.txt` and `gguf-py`, editable).
2. `env/build/cuda`, a Release build with the CPU and the CUDA backend for compute capability 8.9 only (`CMAKE_CUDA_ARCHITECTURES=89-real`).
3. `env/build/cpu`, a Release build with the CPU backend only. It uses the instructions of this CPU (`-march=native`, from `GGML_NATIVE`, on by default).

```bash
engines/llama.cpp/env/install.sh
```

A clean build took about 3 minutes on 2026-12-07. That run was not timed alone. With the ccache cache warm, a run of the script took 12 s. `du -sh` reports 2.0G for `env/.venv`, 377M for `env/build/cuda`, and 178M for `env/build/cpu` on 2026-12-08, after the build of the second pin.

The toolkit comes from pip, and not from the system, for one reason. CUDA 12.4 (`/usr/bin/nvcc`), CUDA 12.6 (`/usr/local/cuda-12.6`), and CUDA 13.0 do not compile against glibc 2.43. The error is `exception specification is incompatible` for `rsqrtf` between `crt/math_functions.h` and `bits/mathcalls.h`. CUDA 13.5 compiles. A program of the 13.5 toolkit runs on the 13.0 driver, because the build holds the machine code (SASS) for compute capability 8.9. The driver then never compiles PTX of the newer toolkit. The toolkit includes CCCL 3.5.0, so the CUDA backend can use CUB DeviceTopK, which needs CCCL 3.4.3 or newer (`docs/build.md:202`).

- Run a program by its path, e.g. `engines/llama.cpp/env/build/cuda/bin/llama-server`. The binaries find the CUDA libraries in `env/.venv` through their RUNPATH, so no `LD_LIBRARY_PATH` is necessary.
- Select the GPU with `CUDA_VISIBLE_DEVICES=1`.
- Build again after each move of the llama.cpp pin. After a change to the source on a study branch, `cmake --build engines/llama.cpp/env/build/cuda` builds only the changed files.

### Online serving

Start the server:

```bash
CUDA_VISIBLE_DEVICES=1 engines/llama.cpp/env/build/cuda/bin/llama-server -hf Qwen/Qwen2.5-1.5B-Instruct-GGUF:fp16 --port 8080
```

`-hf` downloads the file into the Hugging Face cache, `~/.cache/huggingface/hub` (`common/hf-cache.cpp:45`), the same cache as vLLM. The tag `fp16` selects the file `qwen2.5-1.5b-instruct-fp16.gguf`. The server is ready when `curl http://127.0.0.1:8080/health` returns status 200. Then send the request of the vLLM note:

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"In one sentence, what is a KV cache in LLM inference?"}],"max_tokens":64,"temperature":0}'
```

The reply is a `chat.completion` object with a `usage` block and a `timings` block. Stop the server with Ctrl-C. What the server reported on 2026-12-08, with `-lv 4` for the full log:

| Quantity | Value | Source |
|---|---|---|
| Time from start to a healthy server | 1.1 s with the file in the cache. The first run on 2026-12-07, at the previous pin, took 101 s, almost all for the download of 3.09 GB. | wall clock around the start |
| Weights | 2944.68 MiB on the GPU, and 445.12 MiB on the CPU | log of `load_tensors` |
| Parallel requests | 4 slots, chosen automatically, with one KV cache that the slots share (`kv_unified`) | `tools/server/server.cpp:142`, log of `load_model` |
| Context | 8192 tokens in total, and the limit of one slot is also 8192 | log of `llama_context` |
| KV cache | 224.00 MiB on the GPU, in f16 | log of `llama_kv_cache` |
| Attention | Flash Attention enabled (`flash_attn = auto` resolved to on) | log of `resolve_fused_ops` |
| GPU memory in use while the server ran | 3703 MiB of 24564 MiB | `nvidia-smi --query-gpu=memory.used` |
| Tokens of the test request | 43 prompt, 28 completion, at 1070 tokens/s for the prompt and 231 tokens/s for the completion | `usage` and `timings` in the reply |

The prompt has 43 tokens, the same count as in vLLM. The two engines apply the same chat template and the same tokenizer.

The memory numbers follow from the model. `src/gguf_info.py` gives 28 layers, 2 KV heads, and a head dimension of 128. One token then needs `2 x 28 x 2 x 128 x 2 bytes = 28,672 bytes`, as in vLLM. 8192 tokens need `8192 x 28,672 = 234,881,024 bytes = 224 MiB`, the value in the log. The 445.12 MiB on the CPU is the token embedding table, `151,936 x 1,536 x 2 bytes`. llama.cpp keeps the input layer on the CPU, because "there is very little benefit to offloading the input layer" (`src/llama-model.cpp:1964`).

The two servers use the GPU in opposite ways. vLLM takes almost all memory for its KV cache (17.77 GiB, 665,600 tokens). llama-server allocates only the context that it is asked for (8192 tokens). `-c` and `-np` change the context and the number of slots. They were not tried.

### Checks of a running server

With the server of "Online serving" up, the root pytest runs the tests of `test/`:

```bash
ENGINE_BASE_URL=http://127.0.0.1:8080 uv run pytest -m engine engines/llama.cpp
```

Both tests passed on 2026-12-08. They are the two tests of the vLLM note, adapted to the endpoints of llama-server. llama-server has no tokenize endpoint for messages. So the first test takes the prompt text of `/apply-template` and counts its tokens with `/tokenize`, then compares the count with `usage.prompt_tokens` of a chat completion. The second test sends one request two times at temperature 0 and expects the same text.

### Model file

`src/gguf_info.py` reads a GGUF file with `gguf-py` and prints the model shape, the tensor types, and the KV cache size per token. It imports `gguf-py` of the submodule, so it runs with the Python of the llama.cpp environment. Without arguments, it reads the f16 file of the server from the Hugging Face cache:

```bash
engines/llama.cpp/env/.venv/bin/python engines/llama.cpp/src/gguf_info.py
```

The run on 2026-12-08 printed architecture `qwen2`, 339 tensors, 1776.9 M elements in F16 (3.310 GiB), and 0.1 M elements in F32. The F32 tensors are the norm weights and the biases of the Q, K, and V projections. The F16 count is larger than the 1.54 B parameters of the model card. The reason: the file stores the output projection `output.weight` as its own tensor, next to `token_embd.weight`, with 151,936 x 1,536 = 233.4 M elements each. The Hugging Face model shares one matrix for the two (`"tie_word_embeddings": true` in its `config.json`), and its model card counts that matrix one time.

### Conversion from Hugging Face

`convert_hf_to_gguf.py` writes a GGUF file from a Hugging Face model directory:

```bash
engines/llama.cpp/env/.venv/bin/python engines/llama.cpp/llama.cpp/convert_hf_to_gguf.py \
  ~/.cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B-Instruct/snapshots/<sha> --outtype f16 --outfile <file>.gguf
```

One run on 2026-12-08 wrote a file of 3.09 GB in 6 s. With that file, `llama-completion` gave the same greedy text on `env/build/cuda` and on `env/build/cpu`. The file was not compared with the file of Qwen. The parity of a conversion is a planned task.

### Benchmark

`llama-bench` measures the prompt processing (`pp`) and the token generation (`tg`) of one model without a server:

```bash
CUDA_VISIBLE_DEVICES=1 engines/llama.cpp/env/build/cuda/bin/llama-bench -m <file>.gguf -p 512 -n 128 -r 2
engines/llama.cpp/env/build/cpu/bin/llama-bench -m <file>.gguf -p 512 -n 128 -r 2
```

The command was checked on 2026-12-08 with the f16 file of Qwen and these small values:

| Build | pp512 (tokens/s) | tg128 (tokens/s) |
|---|---|---|
| `env/build/cuda`, RTX 4090 | 36,473 ± 4,127 | 255.91 ± 0.21 |
| `env/build/cpu`, 16 threads | 887 ± 10 | 14.01 ± 0.31 |

That run is a check of the command, not a baseline. It had 2 repeats, no fixed protocol, and no record. A baseline is a planned task.

### Debugging

The VS Code folder `llama.cpp` of the workspace has a third build, `env/build/vscode`, with debug information (`RelWithDebInfo`). CMake Tools configures and builds it on request (CMake: Configure, CMake: Build). The configurations of `launch.json` then start `llama-completion` or `llama-server` under gdb. A breakpoint at `llama_context::decode` stopped with the source line (`src/llama-context.cpp:2152`) on 2026-12-08. gdb stops in host code only, not in a CUDA kernel. IntelliSense reads `env/build/cuda/compile_commands.json`, so it works without the debug build.

### Models tried

| Model | Date | What worked | What did not |
|---|---|---|---|
| `Qwen/Qwen2.5-1.5B-Instruct-GGUF`, f16 | 2026-12-08 | download with `-hf`, serve on GPU 1, both tests, `llama-bench` on GPU and CPU | nothing seen |
| `Qwen/Qwen2.5-1.5B-Instruct`, converted to f16 by us | 2026-12-08 | conversion, `llama-completion` on GPU and CPU | not compared with the file of Qwen |

### Pitfalls

- The CUDA pip packages hold only versioned libraries (`libcudart.so.13`). The linker needs the names without a version, so `install.sh` adds the links `libcudart.so`, `libcublas.so`, and `libcublasLt.so`.
- nvcc puts `env/.venv/.../nvidia/cu13/lib` on its link line (`bin/nvcc.profile`). CMake then takes the directory for an implicit directory of the system and writes no RUNPATH for it. The first build stopped with `undefined reference to cublasGemmEx@libcublas.so.13` at the link of the test programs. `install.sh` now sets `CMAKE_BUILD_RPATH` to that directory.
- The server log has one warning at load: `control-looking token: 128247 '</s>' was not control-type`. The replies were as expected, and the warning was not examined.
- The default log of llama-server shows almost no load details. `-lv 4` shows the model, the context, and the buffer sizes.
