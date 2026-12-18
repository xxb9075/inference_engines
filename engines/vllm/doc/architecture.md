# vLLM - Architecture

**Last Updated**: 2026-12-18
**Commit**: `vllm` at `4cc0dd4cb9` (`v0.35.0`)

vLLM is the first engine of the study, and each topic is read here first. This note is about vLLM as a whole: where its code is, and how we build and run it on the study machine. Paths in this note start at `engines/vllm/` or, for a citation of vLLM code, at `engines/vllm/vllm/`.

The note follows one request from the HTTP call to the token stream. It is one chat request to `Qwen/Qwen3.5-2B`, with the question "In one sentence, what is a KV cache in LLM inference?". The request is a stream with `max_tokens` 64 and `temperature` 0. The prompt has 26 tokens, and the reply has 43.

## Architecture

A server of vLLM has two processes that do the work. The API server turns an HTTP request into token ids, and it turns token ids back into text. `EngineCore` holds the model, and one loop in it computes one token per step for each request. The two processes exchange msgpack messages on ZeroMQ sockets. The request crosses five modules on its way: the frontend, `EngineCore`, the scheduler with its KV cache manager, the model runner, and the model. Each module turns one object into the next. The executor and the worker are two thin layers before the model runner.

Each `file:line` of this section was read at the commit of the header. Each count, time, and thread name comes from the runs of [Trace of one chat request](#trace-of-one-chat-request) on 2026-12-11. An inferred statement says that it is inferred.

```mermaid
flowchart LR
    client([client])
    subgraph api["API server process"]
        route["route, OpenAIServingChat"]
        renderer["renderer: chat template, tokenizer"]
        asyncllm["AsyncLLM: InputProcessor, OutputProcessor"]
    end
    subgraph core["EngineCore process"]
        io["input thread, output thread"]
        loop["busy loop: step_with_batch_queue"]
        sched["Scheduler, KVCacheManager"]
        runner["UniProcExecutor, Worker, GPUModelRunner"]
        model["model on the GPU"]
    end
    client -- "JSON" --> route
    route -- "ChatCompletionRequest" --> renderer
    renderer -- "26 token ids" --> asyncllm
    asyncllm -- "EngineCoreRequest" --> io
    io -- "Request" --> loop
    loop -- "Request, ModelRunnerOutput" --> sched
    sched -- "SchedulerOutput, EngineCoreOutput" --> loop
    loop -- "SchedulerOutput" --> runner
    runner -- "input ids, block tables" --> model
    model -- "hidden states" --> runner
    runner -- "ModelRunnerOutput" --> loop
    loop -- "EngineCoreOutput" --> io
    io -- "EngineCoreOutputs" --> asyncllm
    asyncllm -- "RequestOutput" --> route
    route -- "chunk" --> client
```

The processes of the server, from `ps` and `nvidia-smi` while the server ran:

| Process | Name in `ps` | Threads | Memory | Holds |
|---|---|---|---|---|
| API server | the command that started the server | 102 | 2.4 GiB of host memory, no GPU memory | the route, `OpenAIServingChat`, the renderer with the tokenizer, `AsyncLLM` |
| `EngineCore` | `VLLM::EngineCore` | 125 | 3.9 GiB of host memory, 21,622 MiB of GPU memory | two IO threads, the busy loop, the scheduler, the executor, the worker, the model runner, the model |
| a helper of Python `multiprocessing` | `python -c from multiprocessi…` | 1 | 15 MiB of host memory | not identified. Its role was not read. |

The GPU worker is not a process here. `Executor.get_class` returns `UniProcExecutor` when the backend of the config is `uni` (`vllm/v1/executor/abstract.py:67` to `:90`), and the trace of this server names `UniProcExecutor`. That executor calls its one worker in the thread of the caller (`vllm/v1/executor/uniproc_executor.py:103`). The code that sets the backend to `uni` for one GPU was not read.

The path of the request, in the order of the calls. Paths start at `vllm/` of the package, and `chat_completion/` is `vllm/entrypoints/openai/chat_completion/`.

| # | Process, thread | Call | Object that leaves |
|---|---|---|---|
| 1 | API server, main thread | the route `create_chat_completion` (`chat_completion/api_router.py:59`) calls the handler (`:67`) | `ChatCompletionRequest`, made by FastAPI from the JSON body |
| 2 | API server, main thread | `render_chat_request` (`chat_completion/serving.py:328`) calls the renderer (`serving.py:288`, `renderers/online_renderer.py:250`). The renderer applies the chat template and runs the tokenizer. | the engine inputs with 26 `prompt_token_ids` |
| 3 | API server, main thread | `to_sampling_params` (`serving.py:380`) | `SamplingParams`: `max_tokens` 64, `temperature` 0.0, output kind `DELTA` |
| 4 | API server, main thread | `AsyncLLM.generate` (`serving.py:411`, `v1/engine/async_llm.py:753`) calls `add_request` (`async_llm.py:424`) | the three objects of rows 5 to 7 |
| 5 | API server, main thread | `InputProcessor.process_inputs` (`async_llm.py:510`, `v1/engine/input_processor.py:592`) | `EngineCoreRequest` (`v1/engine/__init__.py:186`): the request id, the 26 token ids, the sampling parameters |
| 6 | API server, main thread | `OutputProcessor.add_request` (`async_llm.py:608`) with a new `RequestOutputCollector` (`async_llm.py:556`) | the state of the request in the output processor: a detokenizer and a queue |
| 7 | API server, main thread | `AsyncMPClient.add_request_async` (`async_llm.py:611`) encodes the request with msgpack and sends it (`v1/engine/core_client.py:1332`, `:1342`) | bytes on the input socket |
| 8 | API server, main thread | the handler returns the stream generator (`serving.py:431`), and the route returns a `StreamingResponse` (`api_router.py:82`) | the HTTP status 200, before a token exists |
| 9 | `EngineCore`, thread `process_input_sockets` | `process_input_sockets` receives (`v1/engine/core.py:2310`), decodes (`:2321`), calls `preprocess_add_request` (`:2323`, `:1295`), and puts the result on the input queue (`:2356`) | `Request` (`v1/request.py:63`) with the status `WAITING` |
| 10 | `EngineCore`, main thread | `run_busy_loop` (`core.py:1860`) reads the input queue (`:1864`) and calls `add_request` (`:2046`), then `Scheduler.add_request` (`v1/core/sched/scheduler.py:3203`) | the `Request` in the waiting queue of the scheduler |
| 11 | `EngineCore`, main thread | the step function (`core.py:1933`, `:772`) calls `Scheduler.schedule` (`core.py:799`) | `SchedulerOutput` (`v1/core/sched/output.py:245`) |
| 12 | `EngineCore`, main thread | `execute_model` (`core.py:801`) and `sample_tokens` (`core.py:825`) go through `UniProcExecutor` and `Worker` to `GPUModelRunner` (`v1/worker/gpu/model_runner.py:1865`, `:2279`) | hidden states `[32, 2048]` in `bfloat16`, then `ModelRunnerOutput` with the token id 32 |
| 13 | `EngineCore`, main thread | `Scheduler.update_from_output` (`core.py:867`, `scheduler.py:2397`). The loop puts the result on the output queue (`core.py:1936`). | `EngineCoreOutput` (`v1/engine/__init__.py:286`) with `new_token_ids` `[32]` |
| 14 | `EngineCore`, output thread | `process_output_sockets` takes the output (`core.py:2393`), encodes it (`:2416`), and sends it | bytes on the output socket |
| 15 | API server, main thread | one task reads the socket (`core_client.py:1256`), and the output handler of `AsyncLLM` gets the outputs (`async_llm.py:907`) | `EngineCoreOutputs` (`v1/engine/__init__.py:354`) |
| 16 | API server, main thread | `OutputProcessor.process_outputs` (`async_llm.py:932`) runs the detokenizer (`v1/engine/output_processor.py:853`, `v1/engine/detokenizer.py:142`) and fills the queue of the request (`output_processor.py:891`) | `RequestOutput` with the text "A" |
| 17 | API server, main thread | `generate` reads its queue (`async_llm.py:822`), and `chat_completion_stream_generator` (`serving.py:485`) writes one line of the stream | the chunk `data: {…"delta":{"content":"A"}…}` |

Rows 11 to 17 repeat for each token. The thread of row 14 was read in the code (`core.py:1479`). The trace did not record its name.

Three facts of this path are easy to get wrong:

- **The text stays in the API server.** `EngineCoreRequest` has no field for the messages. `EngineCore` has no tokenizer, and it sees only token ids.
- **The request has two ids.** The API server knows `chatcmpl-probe-trace`. `EngineCore` gets `chatcmpl-probe-trace-8d2d75ac`: the input processor adds a random suffix (`input_processor.py:392`).
- **The frontend stores the state before it sends the request.** Row 6 comes before row 7. The output processor then knows the request when its first output comes back. That this is the reason for the order is inferred.

The stream of this request ends as follows. The model sampled 44 tokens. The 43rd token is `<|im_end|>` (id 248046), the stop token. `check_stop` finds it (`scheduler.py:3037`), and the scheduler sets the finish reason `stop` and frees the blocks of the request. The usage chunk counts 43 completion tokens. The detokenizer gives no text for the stop token, so 42 chunks hold text. One more step was in flight at that time (see [EngineCore](#enginecore-vllmv1enginecorepy)). Its token, a newline (id 198), never left `EngineCore`. The client got 45 chunks: one with the role, 42 with text, one with the finish reason, and one with the usage.

The time of the request follows the same path. In the run `default`, the first text reached the client after 13.7 ms, and each later token took 4.58 ms:

- `TTFT = t_front + t_first + t_back`: `13.7 = 3.3 + 9.4 + 1.0` ms. `t_front` is rows 1 to 10, `t_first` is the first pass of rows 11 to 13, and `t_back` is rows 14 to 17.
- `TPOT = t_step`: 4.58 ms between two calls of `schedule`. The scheduler has 1.8 % of it. The rows 14 to 17 of one token overlap with the model step of the next token.

The measurements and their spread are in [Trace of one chat request](#trace-of-one-chat-request).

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
│   ├── entrypoints.md             # each way to use vLLM, its parameters, and our script for it
│   ├── engine_core.md             # the busy loop of EngineCore, and how a message becomes a Request
│   └── model_runner.md            # Model Runner V2: from the scheduler output to one token per request
├── src/                           # one script per way to use vLLM (entrypoints.md, Structure), and the probes of this note
│   ├── probe_trace.py             # starts the server with wraps around 18 methods, and writes one line per call
│   ├── probe_client.py            # sends two warm-up requests and the marked request, and writes the time of each chunk
│   ├── trace_summary.py           # reads a trace: the time line, the steps, the functions per directory and per family
│   ├── probe_step_fn.py           # prints the step function, the scheduler, and the executor of the in-process engine
│   ├── probe_kv_groups.py         # prints the KV cache groups and the tokens of the prompt
│   ├── probe_kv_cache.py          # prints the KV cache tensors and the rows that one request wrote, for the KV cache topic
│   ├── probe_lib.py               # the helpers that the probes below share
│   ├── probe_engine_core.py       # starts the server with wraps around 14 methods of the engine loop (engine_core.md)
│   ├── probe_model_runner.py      # starts the server with wraps around 14 methods of the model runner (model_runner.md)
│   ├── probe_loop_client.py       # sends the requests of one scenario: single, two, abort, seed
│   ├── loop_summary.py            # reads an event file of the two probes and prints the tables of the two notes
│   ├── probe_gumbel.py            # calls the sampling kernel on a 4-token vocabulary and compares it with softmax
│   ├── probe_decoder_step.py      # prints the stages of one model call with their shapes, for the inference basics topic
│   ├── probe_linear_kernels.py    # prints the product function of a linear layer and the cuBLAS kernel of each product, for the GEMM topic
│   ├── probe_attention.py         # prints the attention backend of each layer, one attention call, and the time and the kernels of the attention up to 260,000 tokens, for the attention topic
│   ├── probe_swa_blocks.py        # counts the blocks of one request in each KV cache group of a model with sliding window layers, for the codesign topic
│   └── metrics_delta.py           # prints what the latency histograms counted between two copies of /metrics
└── test/
    └── test_openai_server.py      # six checks of a running server through its HTTP API
```

The Python package has 3,993 files with 1,648,276 lines (counted on 2026-12-11, "Trace of one chat request"). The tree below gives the lines of each directory that this note names. One chat request ran functions in 153 of the files.

```
engines/vllm/vllm/vllm/
├── models/                        # 460,880 lines. Model classes by family (e.g. qwen3_5/)
├── model_executor/                # 416,948 lines. Model classes, layers, kernels, the model loader
├── v1/                            # 209,130 lines. The engine
│   ├── engine/                    #  13,215 lines. AsyncLLM, the two processors, the core client, EngineCore
│   ├── core/                      #  15,644 lines. The scheduler and the KV cache manager
│   ├── executor/                  #   3,589 lines. One process or many
│   ├── worker/                    #  50,574 lines. The worker and the model runner
│   └── attention/                 #  83,190 lines. The attention backends and their selector
├── third_party/                   # 112,032 lines. Code of other projects
├── distributed/                   # 107,674 lines. Process groups and the transfer between them
├── entrypoints/                   #  50,939 lines. The LLM class, the CLI, the API server
├── config/                        #  19,317 lines. The dataclasses behind the options
├── compilation/                   #  16,376 lines. torch.compile and the CUDA graphs
└── renderers/                     #  12,557 lines. The chat template and the tokenizer of a request
```

`v1/engine`, `v1/core`, and `v1/executor` have `13,215 + 15,644 + 3,589 = 32,448` lines together. That is 2 % of the package, and it is the part that moves a request. `models` and `model_executor` have 53 % of the lines.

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

### Memory and context settings

Two flags of `vllm serve` set the memory plan: `--gpu-memory-utilization` and `--max-model-len`. `src/serve_settings.py` starts the server once per setting, reads the startup log and `nvidia-smi`, and stops the server. A start that fails keeps its error, because the error is the result.

```bash
engines/vllm/env/.venv/bin/python engines/vllm/src/serve_settings.py \
  --out engines/vllm/doc/records/profiles/20261218_vllm_serve_settings/raw
```

The run of 2026-12-18 on GPU 1 gave this table (raw: `settings.json` and one log per setting, in the directory of the command). "Available" is the line of `vllm/v1/worker/gpu_worker.py:867`, "Blocks" is the line of `vllm/v1/worker/extensible_kv_cache.py:546`, and "Concurrency" is the line of `vllm/v1/core/kv_cache_utils.py:1220`.

| Setting | Flags | Available (GiB) | Blocks (GiB) | KV cache size (tokens) | Concurrency at `max_model_len` | GPU memory in use | Result |
|---|---|---|---|---|---|---|---|
| default | none | 17.37 | 2,300 (15.16) | 1,296,626 | 4.95x at 262,144 | 21,649 MiB | ready in 28 s |
| `len_32k` | `--max-model-len 32768` | 17.37 | 2,302 (15.18) | 1,142,908 | 34.88x at 32,768 | 21,655 MiB | ready |
| `len_4k` | `--max-model-len 4096` | 17.37 | 2,302 (15.18) | 554,646 | 135.41x at 4,096 | 21,655 MiB | ready |
| `util_0.5` | `--gpu-memory-utilization 0.5` | 5.61 | 746 (4.92) | 420,557 | 1.60x at 262,144 | 11,161 MiB | ready |
| `util_0.3` | `--gpu-memory-utilization 0.3` | 0.91 | none | | | | fails: one request of 262,144 tokens needs 3.07 GiB |
| `util_0.3_len_64k` | the same with `--max-model-len 65536` | 0.91 | none | | | | fails: `max_num_seqs` 256 is above the 137 state blocks |
| `util_0.3_len_64k_seqs_64` | the same with `--max-num-seqs 64` | 1.11 | none | | | | fails: 0.81 GiB needed, 0.80 GiB available |
| `util_0.3_len_32k_seqs_64` | `--gpu-memory-utilization 0.3 --max-model-len 32768 --max-num-seqs 64` | 1.11 | 122 (0.81) | 60,571 | 1.85x at 32,768 | 6,149 MiB | ready |

The table gives four results.

- **The default takes the whole GPU.** With the extensible KV cache, the default on CUDA, `gpu_memory_utilization` is 1.0 when the flag is absent (`vllm/config/cache.py:493`). The memory for the KV cache is the requested memory, less the weights, the peak of the activations, and the CUDA graphs (`vllm/v1/worker/gpu_worker.py:847`). After the warm-up the engine commits the blocks that fit in the memory that it measured then (`vllm/v1/worker/extensible_kv_cache.py:546`). So the default plan has 17.37 GiB available and commits 15.16 GiB.
- **`--max-model-len` does not change the pool.** The blocks stay at 2,300 to 2,302, and the GPU memory stays at 21.65 GB. The flag changes the longest request, the check at startup, and the two numbers of the concurrency line. That line prints the concurrency times `max_model_len` as "KV cache size", so the "size" falls from 1,296,626 to 554,646 tokens with the same pool. At 4,096 tokens a request holds 8 attention blocks and up to 9 state blocks: `2,302 / 17 = 135.4`. The state blocks are more than half of a short request.
- **`--gpu-memory-utilization` sets the pool.** At 0.5 the server uses 11,161 MiB, and the pool has 746 blocks. At 0.3 the pool is too small for one request of 262,144 tokens: 465 blocks of 7,077,888 bytes are 3.07 GiB (`vllm/v1/core/kv_cache_planning.py:130`). The error message gives the longest context that fits, 73,152 tokens.
- **The Gated DeltaNet state limits the count of requests.** Each request in a decode CUDA graph needs one state block. With 64K tokens the pool has 137 such blocks, fewer than the 256 requests of the default `max_num_seqs`, so the start fails (`vllm/config/compilation.py:1717`). With `--max-num-seqs 64` it still fails by 0.01 GiB at 64K, and it starts at 32K with 122 blocks and 6,149 MiB.

The settings change only the memory plan. The study of long prompts uses the default plan, with `--max-model-len 262144` on the command line. So each prompt length meets the same pool ([context length](../../../topics/context_length/doc/context_length.md)).

### Checks of a running server

With the server of "Online serving" up, the root pytest runs the tests of `test/`:

```bash
ENGINE_BASE_URL=http://127.0.0.1:8000 uv run pytest -m engine engines/vllm
```

The six tests passed on 2026-12-13. The first four passed on 2026-12-11 also, and the first three on 2026-12-08. The first test compares two code paths of the server: `usage.prompt_tokens` of a chat completion must equal `count` of the `/tokenize` endpoint for the same messages. The second test sends one request two times at temperature 0 and expects the same text. The third test sends the request as a stream and expects the text of the request without a stream. The fourth test reads the chunks of a stream. It expects one chunk with the role, then the chunks with text, then the finish reason, then the usage. The fifth test sends a request with `temperature` 0.8 and a seed two times and expects the same text ([model_runner.md](model_runner.md)). The sixth test closes a stream early and expects a normal reply to the next request ([engine_core.md](engine_core.md)). Without `ENGINE_BASE_URL` the tests skip, and `uv run pytest` without `-m engine` deselects them.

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

The command was checked on 2026-12-08 with these small values. 40 of 40 requests succeeded in 1.95 s. That run was a check of the command, with no warm-up and no record.

The baseline has a fixed protocol, and each later measurement of a server compares with it:

| Item | Value |
|---|---|
| Purpose | the time to the first token (TTFT), the time per output token (TPOT), and the output throughput of a short chat-sized request, for one request and for 32 at a time |
| Environment | 2026-12-18, GPU 1, vLLM `v0.35.0` at `4cc0dd4cb9`, `Qwen/Qwen3.5-2B` at `15852e8c`, server flags `--max-model-len 262144` and the defaults (bfloat16, prefix caching on, CUDA graphs on) |
| Workload | random token prompts of 1,024 tokens (`--random-range-ratio 0`), replies of 256 tokens, `--temperature 0`. The random dataset sets `ignore_eos`, so each reply has 256 tokens. |
| Protocol | 5 warm-up requests, then 20 requests at 1 at a time, or 160 requests at 32 at a time. The statistic is the median, with the 10th and the 90th percentile. |
| Record | `records/profiles/20261218_vllm_serve_baseline/record.json` |

```bash
HF_HUB_OFFLINE=1 engines/vllm/env/.venv/bin/vllm bench serve --backend vllm --model Qwen/Qwen3.5-2B \
  --base-url http://127.0.0.1:8000 --dataset-name random --random-input-len 1024 --random-output-len 256 \
  --random-range-ratio 0 --num-prompts 160 --max-concurrency 32 --num-warmups 5 --temperature 0 --seed 1 \
  --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 10,50,90 --save-result --save-detailed \
  --result-dir engines/vllm/doc/records/profiles/20261218_vllm_serve_baseline/raw --result-filename c32.json
```

The run at 1 at a time is the first length of the context sweep (`engines/vllm/src/context_sweep.py`, see [context length](../../../topics/context_length/doc/context_length.md#experiment)), with `--num-prompts 20 --max-concurrency 1 --seed 1024`.

| Requests at a time | TTFT, median (P10 to P90) | TPOT, median (P10 to P90) | Request latency, median | Output throughput |
|---|---|---|---|---|
| 1 | 30.5 ms (29.5 to 31.4) | 4.58 ms (4.580 to 4.582) | 1.20 s | 213.5 tokens/s |
| 32 | 113.7 ms (101.5 to 398.9) | 9.12 ms (8.18 to 9.21) | 2.45 s | 3,314.9 tokens/s |

- **One request is bound by the weights.** A TPOT of 4.58 ms is 1.16 times the floor of one decode step, 3.94 ms for 3.76 GB of weights at 955 GB/s ([inference basics](../../../topics/inference_basics/doc/inference_basics.md#experiment)). The spread is 2 µs, so one number describes the run.
- **32 requests share each weight read.** The throughput grows 15.5 times, and the TPOT grows only 2 times. The P90 TTFT of 399 ms is the cost of a new request that waits for a step with the prefill of other requests.
- **The decode is greedy.** The protocol sets `--temperature 0`, so a reply does not depend on a sampling seed.

### Attention backend

The attention backend can be forced at the start of the server. Three backends started and answered for this model on the RTX 4090 on 2026-12-08: `FLASH_ATTN` (the default choice), `TRITON_ATTN`, and `FLASHINFER`. The flag changed only the 6 full-attention layers. The vision encoder kept `FLASH_ATTN`, and the 18 Gated DeltaNet layers kept `GDN_ATTN`. The backends were not compared.

```bash
CUDA_VISIBLE_DEVICES=1 engines/vllm/env/.venv/bin/vllm serve Qwen/Qwen3.5-2B \
  --revision 15852e8c16360a2fea060d615a32b45270f8a8fc --port 8000 --attention-backend TRITON_ATTN
```

### Trace of one chat request

This part holds the experiments behind `## Architecture` and `## Core Modules`. Each experiment has its purpose, its command, and its outcome. The environment is the same for all of them:

| Item | Value |
|---|---|
| Date of the runs | 2026-12-11 |
| Machine and device | the machine of "Setup", GPU 1 (`CUDA_VISIBLE_DEVICES=1`), no other process on it |
| vLLM | `v0.35.0` at `4cc0dd4cb9`, Python 3.12.13, torch 2.14.0+cu130 |
| Model | `Qwen/Qwen3.5-2B` at revision `15852e8c16360a2fea060d615a32b45270f8a8fc` |
| Server | `serve Qwen/Qwen3.5-2B --revision <revision> --port 8000`, default flags. One experiment adds `--enforce-eager`. |
| Request | "In one sentence, what is a KV cache in LLM inference?", `max_tokens` 64, `temperature` 0, `stream` true, `stream_options.include_usage` true |
| Protocol | one traced request per server start, after two warm-up requests. No repeats. Read each time as one run. |

The raw output of each run is in `engines/vllm/doc/videos/vllm_structure/artifacts/`, with the commands in `commands.md` of that directory. Git ignores that directory, so the values are in this note.

#### The trace

**Purpose.** Which functions does one chat request call, in which process and thread, in which order, and how long does each take? The table of the path and the two time rules of `## Architecture` need the answer.

**Command.** `src/probe_trace.py` wraps 18 methods of vLLM at class level and then starts the normal CLI. It changes no vLLM code. Each call writes one line to `$PROBE_OUT` with its time (`time.time_ns()`), its process, and its thread. The probe also records each function that starts while the marked request is alive, with `sys.monitoring`. `src/probe_client.py` sends two warm-up requests and then the marked request (header `X-Request-Id: probe-trace`). `src/trace_summary.py` reads the trace.

```bash
mkdir -p archive/trace
CUDA_VISIBLE_DEVICES=1 PROBE_OUT=archive/trace/trace.jsonl engines/vllm/env/.venv/bin/python \
  engines/vllm/src/probe_trace.py serve Qwen/Qwen3.5-2B \
  --revision 15852e8c16360a2fea060d615a32b45270f8a8fc --port 8000
```

When `curl http://127.0.0.1:8000/health` returns status 200, run the client in a second terminal. Then stop the server with Ctrl-C, and make the summary.

```bash
PROBE_OUT=archive/trace/trace.jsonl python3 engines/vllm/src/probe_client.py
python3 engines/vllm/src/trace_summary.py archive/trace/trace.jsonl > archive/trace/trace_summary.md
```

**Outcome.** The time line of the run `default`, in ms after the client sent the request (raw: `trace_default.jsonl`, `trace_summary.md`):

| ms | Process, thread | Event | Duration ms |
|---|---|---|---|
| 0.845 | API server, main | the handler `create_chat_completion` starts | |
| 0.875 | API server, main | `render_chat_request` | 1.105 |
| 2.488 | API server, main | `AsyncLLM.add_request` | 0.392 |
| 2.500 | API server, main | `InputProcessor.process_inputs` | 0.094 |
| 2.556 | client | the HTTP status 200 arrives | |
| 2.693 | API server, main | `AsyncMPClient.add_request_async` | 0.176 |
| 3.042 | `EngineCore`, `Thread-2 (process_input_sockets)` | `preprocess_add_request` | 0.062 |
| 3.185 | `EngineCore`, `MainThread` | `EngineCore.add_request` | 0.110 |
| 3.329 | `EngineCore`, `MainThread` | the first `schedule`: 26 tokens, block ids `[[1], [2], [3], [4]]` | 0.282 |
| 3.679 | `EngineCore`, `MainThread` | `GPUModelRunner.execute_model`: 26 tokens padded to 32, hidden states `[32, 2048]` | 7.440 |
| 11.189 | `EngineCore`, `MainThread` | `GPUModelRunner.sample_tokens` | 0.479 |
| 12.762 | `EngineCore`, `MainThread` | `update_from_output`: token 32 | 0.080 |
| 13.266 | API server, main | the output handler gets the outputs | |
| 13.302 | API server, main | `OutputProcessor.process_outputs` | 0.110 |
| 13.391 | API server, main | `RequestOutputCollector.put`: text "A" | 0.008 |
| 13.699 | client | chunk 0: the role, no text | |
| 13.731 | client | chunk 1: "A" | |
| 200.698 | client | the last chunk with text | |
| 206.282 | client | the stream ends | |

The three parts of the time to the first text follow from this table. `t_front = 3.329` ms (the start of the first `schedule`). `t_first = 12.762 - 3.329 = 9.433` ms. `t_back = 13.731 - 12.762 = 0.969` ms. The request left the API server at `2.693 + 0.176 = 2.869` ms.

The counts of the run `default`:

| Count | Value | How it was counted |
|---|---|---|
| `schedule` calls | 45: 26 tokens, then 1 token 43 times, then 0 | the trace |
| Step function | `step_with_batch_queue` 47 calls, `step` 0 calls | the trace |
| Tokens sampled, counted, with text | 44, 43, 42 | `update_from_output` events, the usage chunk, the chunks with a delta |
| Chunks at the client | 45 = 1 role + 42 text + 1 finish + 1 usage | the client log |
| First six scheduler calls | `schedule {26}`, `schedule {1}`, `update [32]`, `schedule {1}`, `update [81726]`, `schedule {1}` | the trace, by start time |
| Last four scheduler calls | `update [248046]` with `stop`, `schedule {}` with the request in `finished_req_ids`, `update [198]` with no output, `update []` | the trace, by start time |

One decode step of the run `default` (medians of 43 steps, in ms):

| Part | ms | Note |
|---|---|---|
| from one `schedule` to the next | 4.581 | the time of one step |
| `schedule` | 0.051 | |
| `execute_model` call | 0.495 | it returns before the GPU ends |
| `sample_tokens` call | 0.243 | it returns an `AsyncOutput` |
| `update_from_output` | 0.030 | |
| the rest: the loop waits for the GPU | 3.762 | `4.581 - 0.051 - 0.495 - 0.243 - 0.030`. A lower bound of the GPU time. |
| from `update_from_output` to the queue of the request | 0.246 | in the output thread and the API server, at the same time as the next step |
| `OutputProcessor.process_outputs` | 0.022 | the same |

The scheduler has `(0.051 + 0.030) / 4.581 = 1.8 %` of one step. The text chunks arrived 4.560 ms apart (mean of 41 gaps), the same as the steps. This is one request on an idle server. It says nothing about the cost of `schedule` with many requests.

Three starts of the server with the default flags show the spread. The run `check` used the commands above after the probes moved to `src/`.

| Run | First text (ms) | `execute_model` call of the prompt (ms) | One step (ms, median) | Functions of vLLM (API server, `EngineCore`) |
|---|---|---|---|---|
| `default` | 13.731 | 7.440 | 4.581 | 285, 462 |
| `default2` | 18.688 | 11.708 | 4.581 | 285, 462 |
| `check` | 12.234 | 6.988 | 4.585 | 285, 462 |

The time per step repeats. The time to the first text does not: it changed with the first call of `execute_model`. The cause of that spread was not measured. All counts of the table above were the same in the three runs.

#### The run without CUDA graphs

**Purpose.** Does the Python `forward` of each layer run in every step? The section "Model runner" and the debug steps of the model need the answer.

**Command.** The commands of "The trace", with `--enforce-eager` at the end of the server command.

**Outcome.** (raw: `trace_eager.jsonl`)

| Quantity | Default | `--enforce-eager` |
|---|---|---|
| `Qwen3NextAttention.forward`, `Qwen3MoeMLP.forward`, `ColumnParallelLinear.forward` | not started | started |
| `BreakableCUDAGraphWrapper.__call__`, `BreakableCUDAGraphCapture.replay` | started | not started |
| Functions of vLLM in `EngineCore` | 462 in 107 files | 498 in 119 files |
| Batch of the first step | 26 tokens padded to 32, hidden states `[32, 2048]` | 26 tokens, hidden states `[26, 2048]` |
| `execute_model` call of a decode step (ms, median) | 0.495 | 4.837 |
| One step (ms, median) | 4.581 | 5.314 |
| Mean gap of the text chunks (ms) | 4.560 | 5.321 |
| First text (ms) | 13.731 | 22.997 |

The CUDA graph saves `5.321 - 4.560 = 0.761` ms per token, 14 % of the time without it. A breakpoint in the `forward` of a layer stops only with `--enforce-eager`.

#### The processes

**Purpose.** How many processes does the server have, and which one holds the GPU? The table of the processes in `## Architecture` needs the answer.

**Command.** With the server up, from a second terminal:

```bash
ps -o pid,ppid,nlwp,rss,comm,args --forest -C vllm,python | cut -c1-120
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
```

**Outcome.** The server has three processes. The API server has 102 threads and 2,533,420 KiB of host memory. `VLLM::EngineCore` has 125 threads and 4,043,420 KiB. One helper has 1 thread and 15,704 KiB. `nvidia-smi` lists only `VLLM::EngineCore`, with 21,622 MiB (raw: `ps_default.txt`, `gpu_apps_default.csv`).

#### The step function of the in-process engine

**Purpose.** Does the engine of the `LLM` class, without a second process, use the same step function as the server? The section "EngineCore" needs the answer.

**Command.**

```bash
CUDA_VISIBLE_DEVICES=1 VLLM_ENABLE_V1_MULTIPROCESSING=0 engines/vllm/env/.venv/bin/python \
  engines/vllm/src/probe_step_fn.py 2>&1 | grep PROBE
```

**Outcome.** The client is `InprocClient`, the step function is `step_with_batch_queue`, the scheduler is `AsyncScheduler`, and the executor is `UniProcExecutor`. `batch_queue_size` is 2 and `async_scheduling` is `True` (raw: `probe_step_fn.log`). So both forms of the engine use the step function with a batch queue. The script sets `max_model_len` 4096, `gpu_memory_utilization` 0.5, and `language_model_only`.

#### The KV cache groups and the prompt tokens

**Purpose.** Why does a request of 26 tokens get 4 blocks, and which tokens are the 26? The section "Scheduler and KV cache manager" needs the answer.

**Command.**

```bash
CUDA_VISIBLE_DEVICES=1 VLLM_ENABLE_V1_MULTIPROCESSING=0 engines/vllm/env/.venv/bin/python \
  engines/vllm/src/probe_kv_groups.py 2>&1 | grep PROBE
```

**Outcome.** The KV cache config has 4 groups with a block size of 576 tokens each. Groups 0 to 2 are `MambaSpec` with 6 `linear_attn` layers each (layers 0, 4, …, 20, then 1, 5, …, 21, then 2, 6, …, 22). Group 3 is `AttentionSpec` with the 6 full-attention layers 3, 7, …, 23. The prompt has 26 tokens: 3 of the template start, 14 of the question, and 9 of the template end (raw: `probe_kv_groups.log`). The template end holds the empty think block. The in-process engine of this script reported 2298 blocks. The server reported 2300 blocks on the same day ("Online serving"). The cause of the difference of 2 blocks was not read.

#### The size of the package and of one request

**Purpose.** Which share of the package does one request run, and where is that code? The tree of `## Structure` and the family table of "Topic families" need the answer.

**Command.** The line counts, in `engines/vllm/vllm/`:

```bash
find vllm -name '*.py' | wc -l
find vllm -name '*.py' -print0 | xargs -0 cat | wc -l
for d in vllm/*/ vllm/v1/*/; do
  printf "%8s %s\n" $(find $d -name '*.py' -print0 | xargs -0 cat | wc -l) $d
done | sort -rn
```

The functions of one request come from the summary of "The trace": the parts "Functions that started while the marked request was alive" and "Topic family".

**Outcome.** The package has 3,993 Python files with 1,648,276 lines. The counts per directory are in `## Structure`. The marked request started 285 functions of vLLM in 56 files in the API server and 462 functions in 107 files in `EngineCore`. That is 742 functions in 153 files (`285 + 462 - 5`, and 5 functions started in both processes), or `153 / 3993 = 3.8 %` of the files. Six directories hold 505 of the 747 starts: `entrypoints` 54, `renderers` 85, `v1/engine` 88, `v1/core` 129, `v1/executor` 5, `v1/worker` 144. The counts per topic family are in [Topic families](#topic-families).

### Models tried

| Model | Date | What worked | What did not |
|---|---|---|---|
| `Qwen/Qwen2.5-1.5B-Instruct` | 2026-12-03 to 2026-12-08 | serving, tests, offline batch, benchmark, three attention backends | nothing found. Replaced by Qwen3.5-2B, a newer family. |
| `Qwen/Qwen3.5-2B` | 2026-12-08 to 2026-12-11 | every way of [entrypoints.md](entrypoints.md), tests, benchmark, three attention backends, the thinking mode with `--reasoning-parser qwen3`, the trace of one request with and without `--enforce-eager` | not tried: images, tool calls, multi-token prediction |
| `openai/gpt-oss-20b` | 2026-12-13 | the load of the MXFP4 weights on one RTX 4090 (13.8 GiB), requests up to 65,536 tokens through the `LLM` class, with and without the hybrid KV cache manager ([codesign](../../../topics/codesign/doc/codesign.md#experiment)) | not tried: the server, the chat template, tool calls. Start with `HF_HUB_OFFLINE=1`. The repository has two other weight files (27.5 GB) that the catalog leaves out, and vLLM may download them without it (not tried). |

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

### Frontend (`vllm/renderers/`, `vllm/v1/engine/`)

The frontend turns a chat request into an `EngineCoreRequest`, and it turns each `EngineCoreOutput` back into text. The input is the `ChatCompletionRequest` of the route. The output is a `RequestOutput` on the queue of the request, one per step. The main files are `vllm/renderers/online_renderer.py:250` (`render_chat`), `vllm/v1/engine/async_llm.py:424` (`AsyncLLM.add_request`), `vllm/v1/engine/input_processor.py:394`, `vllm/v1/engine/output_processor.py:587`, and `vllm/v1/engine/core_client.py:1191` (`AsyncMPClient`).

- **`AsyncLLM.add_request` does three things in a fixed order.** The input processor builds the `EngineCoreRequest` (`async_llm.py:510`). The output processor stores a detokenizer and a queue for the request (`:608`). The client sends the request (`:611`).
- **One output handler serves all requests.** It is one asyncio task (`async_llm.py:903`). It reads `EngineCoreOutputs` from the client (`:907`) and gives them to the output processor (`:932`).
- **The detokenizer is incremental.** It keeps the earlier tokens of the request, so it can give the right text for a new token (`vllm/v1/engine/detokenizer.py:142`). In the run, token 32 gave "A" and token 81726 gave " KV" with its space.
- **A stream sends only the new text.** With the output kind `DELTA`, each `RequestOutput` holds the text of one step. The stream generator writes it as one chunk (`chat_completion/serving.py:485`).

The ways to call the frontend are in [entrypoints.md](entrypoints.md).

### EngineCore (`vllm/v1/engine/core.py`)

`EngineCore` owns the scheduler and the executor, and its loop moves each request one step at a time. The input is an `EngineCoreRequest` on the input socket. The output is an `EngineCoreOutputs` message on the output socket. The main file is `vllm/v1/engine/core.py`: `EngineCore` (`:132`) holds the step functions, and `EngineCoreProc` (`:1372`) adds the sockets, the threads, and the busy loop.

The constructor builds its parts in the order of the startup log. The executor with the model comes first (`core.py:167`), then the KV cache config (`:181`), then the scheduler (`:192`).

- **Two IO threads.** `EngineCoreProc` starts one thread for the input socket (`core.py:1467`) and one for the output socket (`:1479`). The comment at `core.py:1462` gives the reason: socket IO releases the GIL, so it can overlap with the GPU work of the main thread. The GIL is the lock that lets only one thread run Python code at a time.
- **Two queues.** The input thread decodes each message and puts it on `input_queue`. The main thread puts each result on `output_queue` (`core.py:1391`, `:1392`). In the run, `preprocess_add_request` ran in `Thread-2 (process_input_sockets)`, and `add_request` ran in `MainThread`.
- **The busy loop.** The main thread runs `run_busy_loop` (`core.py:1860`). Each turn has two calls: `_process_input_queue` (`:1864`) and `_process_engine_step` (`:1868`). The second one calls `self.step_fn()` (`:1933`).

`EngineCore` has two step functions. `step` (`core.py:710`) calls `schedule`, `execute_model`, and `update_from_output` in this order, and it waits for each result. `step_with_batch_queue` (`core.py:772`) keeps more than one step in flight. The constructor selects one of them (`core.py:274` to `:276`). Async scheduling is on by default (`vllm/config/vllm.py:1840`), so the engine holds a queue of 2 batches (`vllm.py:655` to `:661`), and the constructor selects `step_with_batch_queue`. In the run, `step_with_batch_queue` had 47 calls and `step` had 0. A breakpoint in `step` never stops.

`step_with_batch_queue` has two halves:

1. It calls `schedule` (`core.py:799`), then `execute_model` without a wait (`:801`), then `sample_tokens` without a wait (`:825`). It puts the future of the result on the batch queue (`:835`) and returns when the queue has room.
2. It takes the oldest entry from the queue (`core.py:854`), waits for its output (`:856`), and calls `update_from_output` (`:867`).

So two steps are in flight. While the GPU computes step N, the scheduler prepares step N + 1. The first six scheduler calls of the run show it: `schedule {26}`, `schedule {1}`, `update [32]`, `schedule {1}`, `update [81726]`, `schedule {1}`. The engine schedules the second step before it has the first token. `AsyncScheduler` makes this possible with a placeholder: it counts one output token for the request before the token exists (`vllm/v1/core/sched/async_scheduler.py:45`). The real token stays on the GPU, and the model runner writes it into the input of the next step there (`vllm/v1/worker/gpu/input_batch.py:458`).

This has a cost at the end of a request. When the stop token arrives, one more step is in flight. The last four scheduler calls of the run are: `update [248046]` with the finish reason `stop`, `schedule {}` that reports the finished request, `update [198]` that gives no output, and `update []`. The scheduler drops the token of a finished request (`vllm/v1/core/sched/scheduler.py:2484`). So the model sampled 44 tokens, and the reply has 43.

The study note [engine_core.md](engine_core.md) holds the details: the fields of a `Request`, each call of the step function for this request, a second request that joins, an abort, and the time that the batch queue saves.

### Scheduler and KV cache manager (`vllm/v1/core/`)

The scheduler decides which tokens of which requests run in the next step, and the KV cache manager gives each request its blocks. The input is a `Request` (`vllm/v1/request.py:63`), and after each step a `ModelRunnerOutput`. The output is a `SchedulerOutput` (`vllm/v1/core/sched/output.py:245`) for the model runner and an `EngineCoreOutput` for the frontend. The main files are `vllm/v1/core/sched/scheduler.py:103` (`Scheduler`, in a file of 4,127 lines), `vllm/v1/core/sched/async_scheduler.py:10` (`AsyncScheduler`, the class of this run), `vllm/v1/core/kv_cache_manager.py:132`, and `vllm/v1/core/block_pool.py:107`.

- **No prefill phase and no decode phase.** Each request has a count of computed tokens and a count of all its tokens. In each step, `schedule` gives tokens to requests so that the first count can reach the second (the comment at `scheduler.py:737`).
- **A token budget, running requests first.** `schedule` starts with a token budget (`scheduler.py:761`). It serves the running requests (`:813`), then the waiting requests (`:1072`).
- **Blocks come with the first step.** For a waiting request, `schedule` calls `allocate_slots` of the KV cache manager (`scheduler.py:1521`, `kv_cache_manager.py:428`). It then moves the request to the running list.

In the run, the request got the block ids `[[1], [2], [3], [4]]` in its first step: one block in each of the 4 KV cache groups. Three groups hold the 18 Gated DeltaNet layers, and one group holds the 6 full-attention layers. One block holds 576 tokens, and the prompt has 26. Block 0 is the null block of the pool (`block_pool.py:164`), so the first id is 1.

A `SchedulerOutput` holds only what changed:

| Step | `num_scheduled_tokens` | New request | Cached request |
|---|---|---|---|
| first | 26 | one `NewRequestData` (`output.py:43`) with the 26 token ids, the block ids, and the sampling parameters | none |
| second and later | 1 | none | `CachedRequestData` (`output.py:141`) with the request id and `num_computed_tokens` 26, then 27, and so on |
| last (call 45) | 0 | none | none. `finished_req_ids` holds the request. |

`update_from_output` (`scheduler.py:2397`) closes a step. It adds the new token to the `Request` (`:3033`), checks for a stop (`:3037`), and makes the `EngineCoreOutput` (`:2692`). The first `schedule` took 0.282 ms, and a later one took 0.051 ms (median of 43).

### Executor and worker (`vllm/v1/executor/`, `vllm/v1/worker/gpu_worker.py`)

The executor carries a call of `EngineCore` to each worker, and the worker owns one device. The input is the `SchedulerOutput` of one step. The output is the future of a `ModelRunnerOutput`. The main files are `vllm/v1/executor/abstract.py:67` (`Executor.get_class`), `vllm/v1/executor/uniproc_executor.py:51` (`UniProcExecutor`), `vllm/v1/executor/multiproc_executor.py:150` (`MultiprocExecutor`), and `vllm/v1/worker/gpu_worker.py:243` (`Worker`).

With one GPU, both are thin. `UniProcExecutor.execute_model` (`uniproc_executor.py:119`) calls the method of its one worker in the same thread (`:103`). In the run, `Worker.execute_model` ran in `MainThread` of `EngineCore`. The `Worker` loads the model (`gpu_worker.py:657`) and measures the free memory (`:744`) at startup. In a step, it only passes the call to the model runner (`:1558`). For the backend `mp`, `get_class` returns `MultiprocExecutor` (`abstract.py:83`). That path was not run.

### Model runner (`vllm/v1/worker/gpu/model_runner.py`)

The model runner turns a `SchedulerOutput` into GPU tensors, runs the model, and samples the next token. The input is the `SchedulerOutput`. The output is a `ModelRunnerOutput` with the request ids and the sampled token ids. The main file is `vllm/v1/worker/gpu/model_runner.py:209` (`GPUModelRunner`). Comments of the package call it Model Runner V2 (e.g. `vllm/v1/worker/gpu/lora_utils.py:3`). The runners of the other devices are subclasses of it (`vllm/v1/worker/xpu_model_runner.py:13`, `vllm/v1/worker/cpu/model_runner.py:10`).

One step makes two calls. `execute_model` (`model_runner.py:1865`) runs the forward pass and returns `None`. `sample_tokens` (`:2279`) samples and returns an `AsyncOutput` (`:2377`), which the engine waits for as a future.

| Stage of one step | Code | In the first step of the run |
|---|---|---|
| update the table of requests: remove the finished ones, add the new ones | `model_runner.py:1880`, `:1882` | one new request. A cached request then needs only its id. |
| build the batch | `prepare_inputs`, `:1963` | `input_ids` of 26 tokens, padded to 32 |
| build the block tables, which tell each layer where the keys and values of a request are | `prepare_attn`, `:1966` | 4 block ids, one per group |
| the forward pass | `:2180`, `:2214`, or `:2219` | hidden states `[32, 2048]` in `bfloat16` |
| sample from the hidden state of the last token | `self.sample`, `:2330` | token 32, the text "A". `temperature` 0 selects the largest logit. |
| return the result | `ModelRunnerOutput`, `:2362` | `sampled_token_ids` `[[32]]` |

A later step has 1 token and hidden states `[1, 2048]`. The size 32 of the first step comes from `cudagraph_capture_sizes` of the startup log (1, 2, 4, 8, 16, 24, 32, 40, …). It is the next entry after 26.

The forward pass has three branches. A full CUDA graph replays without a call of the model (`model_runner.py:2180`). A piecewise graph runs through `run_pw_graph` (`:2214`). The eager branch calls the Python `forward` of the model (`:2219`). A CUDA graph is a recorded list of GPU kernels, and a replay starts them without Python. In the default run, the functions of both graph branches started (`ModelCudaGraphManager.run_fullgraph`, `CudaGraphManager.run_pw_graph`, `BreakableCUDAGraphWrapper.__call__`). The `forward` of the attention layer, of the MLP, and of the linear layers did not start. The probe of the KV cache topic shows the branch of each step: the first step of a request ran the piecewise graph, and the decode steps gave no Python call ([kv_cache.md](../../../topics/kv_cache/doc/kv_cache.md), "One step: write, then read").

Some layer code still ran in Python in the default run: `unified_attention_with_output` and `qwen_gdn_attention_core`. The graph has breaks at these calls (inferred from the function list and from the name `BreakableCUDAGraphWrapper`). A breakpoint in the `forward` of a layer (e.g. `vllm/model_executor/models/qwen3_next.py:471`) stops only with `--enforce-eager`. The debug config "vLLM: serve, eager" sets that flag.

The model class of the run is `Qwen3_5ForConditionalGeneration` (`vllm/models/qwen3_5/nvidia/model.py:841`). Its 24 language layers and their backends are in "Online serving".

The study note [model_runner.md](model_runner.md) follows the first two steps of this request through each stage, with the shape and the values of each tensor, the graph mode of each step, and the sampling kernel.

### Topic families

The study plan has eight families of techniques. A family is not one directory. It is a chain: a config field, a hook in the engine, a layer, and a kernel. The table gives the main places of each family. It also gives the number of its functions that the plain request of this note started in `EngineCore`. The count is from the run `default`, by path prefix (`src/trace_summary.py`, `FAMILIES`).

| Family | Main files | Config | Functions on the path of the plain request | Topic |
|---|---|---|---|---|
| KV cache | scheduler side: `vllm/v1/core/kv_cache_manager.py:132`, `block_pool.py:107`, `kv_cache_planning.py:1339`. Worker side: `vllm/v1/worker/gpu/block_table.py:34`, `vllm/v1/worker/extensible_kv_cache.py:77` | `vllm/config/cache.py` | 95, on the path | [kv_cache.md](../../../topics/kv_cache/doc/kv_cache.md) |
| Attention | the layer `vllm/model_executor/layers/attention/attention.py:256`, the selector `vllm/v1/attention/selector.py:111`, the backends in `vllm/v1/attention/backends/` (`flash_attn.py:396`, `gdn_attn.py:131`, `registry.py:34`) | `--attention-backend` | 60, on the path | [attention.md](../../../topics/attention/doc/attention.md) |
| Scheduling | `vllm/v1/core/sched/scheduler.py:103`, `async_scheduler.py:10`, `request_queue.py:76` | `vllm/config/scheduler.py:24` | 43, on the path | `topics/continuous_batching/` |
| Compilation | `vllm/compilation/backends.py:787` (the `torch.compile` backend), `cuda_graph.py:144`, `vllm/v1/worker/gpu/cudagraph_utils.py:660` | `vllm/config/compilation.py:508` | 10, on the path (the CUDA graph) | `topics/compilation/` |
| Parallelism | `vllm/distributed/parallel_state.py:427`, `vllm/model_executor/layers/linear.py:447`, `vllm/v1/executor/multiproc_executor.py:150`, `vllm/v1/engine/core.py:2650` | `parallel_config` of `VllmConfig` | 6, hooks only (e.g. `get_pp_group`) | `topics/parallelism/` |
| MoE | `vllm/model_executor/layers/fused_moe/layer.py:95`, `runner/moe_runner.py:240`, `vllm/distributed/eplb/eplb_state.py:357` | none read | 3, hooks only (`EPLBController.step`) | `topics/moe/` |
| Speculative decoding | `vllm/v1/worker/gpu/spec_decode/speculator.py:74`, `rejection_sampler.py:152`, the hook `vllm/v1/worker/gpu/model_runner.py:322` | `vllm/config/speculative.py:441` | 2, hooks only (`DraftTokensHandler.begin_step`) | `topics/speculative_decoding/` |
| Quantization | `vllm/model_executor/layers/quantization/__init__.py:116`, `fp8.py:92` | the data type of the KV cache: `vllm/config/cache.py:249` | 0 | `topics/quantization/` |

Four families are on the path of every request: KV cache, attention, scheduling, and compilation. The other four wait behind a flag. Their small counts are hooks: the model runner asks the family in every step, and the family has nothing to do. The request used no quantization, no draft model, one GPU, and no MoE layer.

An attention layer gets its backend when the model is built, not in a step. The constructor of `Attention` calls `get_attn_backend` (`attention.py:384`, `selector.py:111`). The model runner does not call it.

To find a family from a flag, start at its config class in `vllm/config/`. Then search the package for the field, and the hits name the hook.
