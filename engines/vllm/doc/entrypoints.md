# vLLM entrypoints - How a program or a person drives vLLM, and which parameters it sets

**Last Updated**: 2026-12-08
**Commit**: `vllm` at `4cc0dd4cb9` (`v0.35.0`)

The entrypoints module is the part of vLLM between a user and the engine. It gives five ways to use vLLM, and the table in `## Architecture` lists them. All five end in the same engine core, so they share one set of engine parameters. They differ in three points:

- which object holds the engine,
- whether the caller waits for a whole batch or receives a stream,
- whether HTTP sits between the caller and the engine.

This note follows one model through each way: `Qwen/Qwen3.5-2B` at the revision that `models/catalog.toml` pins (`15852e8c16`). For each way it gives the entry in the code, our script in `src/`, the command, and what the run printed on the study machine. Three tables then list the parameters that matter: those of the engine, those of the server, and those of one request. Paths of vLLM code start at `engines/vllm/vllm/`. How we build the environment and what the server reports at startup are in [architecture.md](architecture.md).

## Architecture

```mermaid
flowchart LR
    subgraph P[one Python process]
        L[LLM class<br/>offline_generate.py<br/>offline_chat.py] --> LE[LLMEngine]
        A[async_engine.py] --> AL[AsyncLLM]
    end
    subgraph S[vllm serve]
        F[FastAPI app] --> AL2[AsyncLLM]
    end
    B[vllm run-batch<br/>batch_requests.jsonl] --> AL3[AsyncLLM]
    C[curl, OpenAI SDK<br/>online_client.py<br/>vllm chat, vllm complete<br/>vllm bench serve] -->|HTTP| F
    LE --> E[EngineCore process<br/>scheduler, KV cache, GPU worker]
    AL --> E
    AL2 --> E
    AL3 --> E
```

| Way | Entry in the code | Engine object | Our script | Use it when |
|---|---|---|---|---|
| `LLM` class, synchronous | `vllm/entrypoints/llm.py:63`, engine made at `:362` | `LLMEngine` | `src/offline_generate.py`, `src/offline_chat.py` | a script has all prompts at the start and wants all results at the end |
| `AsyncLLM`, asynchronous | `vllm/v1/engine/async_llm.py:104`, `generate` at `:753` | `AsyncLLM` | `src/async_engine.py` | a Python program receives requests over time and streams each one, without HTTP |
| `vllm serve`, OpenAI-compatible server | `vllm/entrypoints/cli/serve.py:52`, `run_server` at `vllm/entrypoints/launchers/api_server/entry.py:164` | one `AsyncLLM` (`entry.py:94`) | `src/online_client.py`, `test/test_openai_server.py` | other programs send requests over HTTP |
| `vllm run-batch`, a file of requests | `vllm/entrypoints/cli/run_batch.py:24`, `run_batch` at `vllm/entrypoints/launchers/run_batch.py:1110` | the engine client of the server (`run_batch.py:1161`) | `src/batch_requests.jsonl` | requests in the OpenAI batch format, run once without a server |
| Command-line clients | `vllm chat` and `vllm complete` (`vllm/entrypoints/cli/openai.py:172`, `:254`), `vllm bench` (`vllm/entrypoints/cli/benchmark/main.py:53`) | none: they call a running server | none | a quick question to a server, or a load test |

`AsyncLLMEngine` is only another name for `AsyncLLM` (`vllm/engine/async_llm_engine.py`). The `LLM` class also starts EngineCore in a second process by default. The variable `VLLM_ENABLE_V1_MULTIPROCESSING` is `1` unless it is set (`vllm/envs.py:1554`). With `0`, EngineCore runs in the process of the script, and the debugger stops in the scheduler (`.vscode/launch.json`).

## Structure

```
engines/vllm/vllm/vllm/
├── entrypoints/
│   ├── llm.py                       # the LLM class: generate, chat, beam_search, encode, ...
│   ├── cli/                         # the vllm command: serve.py, run_batch.py, openai.py (chat, complete), benchmark/
│   ├── launchers/api_server/        # entry.py: run_server, the AsyncLLM of the server
│   ├── launchers/run_batch.py       # the batch runner
│   ├── openai/chat_completion/      # protocol.py: the fields of a chat request and their defaults
│   └── common/cli_args.py           # FrontendArgs: the options of the server only
├── engine/arg_utils.py              # EngineArgs: every engine option of every entrypoint
├── config/                          # the dataclasses behind EngineArgs: model.py, cache.py, scheduler.py, ...
├── sampling_params.py               # SamplingParams: the options of one request
└── v1/engine/async_llm.py           # AsyncLLM

engines/vllm/src/                    # ours
├── catalog.py                       # reads the repository and the revision of the model from models/catalog.toml
├── offline_generate.py              # LLM.generate: raw text, n samples per prompt
├── offline_chat.py                  # LLM.chat: the chat template, with --thinking
├── async_engine.py                  # AsyncLLM: three requests at the same time, streamed
├── online_client.py                 # the OpenAI SDK against vllm serve: chat, stream, completion, json, thinking
└── batch_requests.jsonl             # three chat requests in the OpenAI batch format
```

## Parameters

A parameter lives at one of three levels. An engine parameter is fixed when the engine starts and is the same for every way of use. A server parameter exists only for `vllm serve`. A request parameter belongs to one request and can change from request to request.

### Engine parameters

`EngineArgs` (`vllm/engine/arg_utils.py:465`) holds the engine parameters. The `LLM` class takes them as keyword arguments, and the CLI takes them as flags with dashes (`max_model_len` is `--max-model-len`). Most defaults come from the config dataclasses in `vllm/config/`.

| Parameter | Default at the pin | What it changes | Seen with Qwen3.5-2B on the RTX 4090 |
|---|---|---|---|
| `model`, `revision` | none, `None` (`config/model.py:260`) | the Hugging Face repository and its commit | our scripts and commands pass the revision of the catalog |
| `max_model_len` | `None`: the length of the model config (`config/model.py:271`) | the longest prompt plus reply. It also sets the number of KV blocks that one request can hold. | 262,144 by default (log `model.py:2434`). Our scripts set 4096. |
| `dtype` | `"auto"` (`config/model.py:218`) | the data type of the weights and the activations | `bfloat16`, from the model config |
| `gpu_memory_utilization` | `None` (`config/cache.py:220`): 1.0 with the extensible KV cache, else 0.92 | the share of the GPU that vLLM can take. The KV cache gets what the weights and the activations leave. | the server took 21,649 MiB of 24,564 MiB. Our scripts set 0.5. |
| `kv_cache_memory_bytes` | `None` (`config/cache.py:382`) | a fixed size of the KV cache. It replaces `gpu_memory_utilization`. | not tried |
| `block_size` | `None` (`config/cache.py:188`) | the tokens per KV block | 576. vLLM chose it to match the state of a Gated DeltaNet layer (`platforms/interface.py:1196`), see [architecture.md](architecture.md) |
| `enable_prefix_caching` | `True` (`config/cache.py:271`) | reuse of the KV blocks of a prompt prefix that an earlier request computed | on. With it, each Gated DeltaNet layer group holds 3 blocks per request (`v1/core/single_type_kv_cache_manager.py:1892`). |
| `kv_cache_dtype` | `"auto"` (`config/cache.py:249`) | the data type of the KV cache, e.g. `fp8` | `auto`, so `bfloat16` |
| `max_num_seqs` | 256 on a GPU below 70 GiB (`engine/arg_utils.py:3070`) | the most requests in one engine step | 256 |
| `max_num_batched_tokens` | 8192 for the `LLM` class, 2048 for the server, on a GPU below 70 GiB (`engine/arg_utils.py:3066`, `:3067`) | the most tokens in one engine step. A longer prompt is split into chunks. | not changed |
| `enable_chunked_prefill` | `True` (`config/scheduler.py:165`) | prefill of a long prompt in chunks, mixed with the decode of other requests | on |
| `tensor_parallel_size` | 1 (`config/parallel.py:254`) | the number of GPUs that split each layer | 1 |
| `enforce_eager` | `False` (`config/model.py:298`) | `True` turns off CUDA graphs and `torch.compile` | `False`. The debug configuration of `launch.json` sets it. |
| `language_model_only` | `False` (`config/multimodal.py:330`) | skips the vision encoder of a multimodal model | the model weights fall from 4.18 GiB to 3.56 GiB (see Experiment). Our scripts set it. |
| `attention_backend` | `None`: vLLM chooses (`config/attention.py:43`) | the kernel of the full-attention layers | `FLASH_ATTN`. `TRITON_ATTN` and `FLASHINFER` also served. The flag changed only the 6 full-attention layers of the language model. The vision encoder kept `FLASH_ATTN`, and the 18 other layers kept `GDN_ATTN`. |
| `reasoning_parser` | `""` (`config/structured_outputs.py:31`) | splits the reasoning of a thinking model from its answer | `qwen3` puts the text between `<think>` and `</think>` into the field `reasoning` |
| `generation_config` | `"auto"` (`config/model.py:377`) | default sampling from `generation_config.json` of the model | the pinned revision has no such file, so the defaults of the request class apply |
| `seed` | 0 (`config/model.py:228`) | the seed of the engine | 0 |

### Server parameters

`FrontendArgs` (`vllm/entrypoints/common/cli_args.py:300`) holds the options that only `vllm serve` has.

| Flag | Default at the pin | What it changes |
|---|---|---|
| `--host`, `--port` | `None` (all interfaces), 8000 (`common/cli_args.py:303`, `:305`) | the address of the HTTP server |
| `--api-key` | `None` (`common/cli_args.py:350`) | a key that each request must send |
| `--served-model-name` | `None`: the repository name (`config/model.py:348`) | the name in `/v1/models` and in the field `model` of a request |
| `--chat-template` | `None`: the template of the tokenizer (`common/cli_args.py:87`) | the template that turns messages into one prompt |
| `--enable-auto-tool-choice`, `--tool-call-parser` | `False`, `None` (`common/cli_args.py:124`, `:130`) | tool calls in a chat reply. The model card of Qwen3.5 names the parser `qwen3_coder`. |

The server at the pin answered on 24 paths (`/openapi.json`). The paths that this note uses are `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/tokenize`, `/health`, and `/metrics`.

### Request parameters

`SamplingParams` (`vllm/sampling_params.py`) holds the options of one request for the `LLM` class and `AsyncLLM`. The server takes the fields of the OpenAI request and makes a `SamplingParams` from them (`vllm/entrypoints/openai/chat_completion/protocol.py:779`). The defaults of the two paths differ.

| Parameter | `SamplingParams` default | Server default | What it changes |
|---|---|---|---|
| `max_tokens` | 16 (`sampling_params.py:337`) | `None`: up to the end of the context (`protocol.py:271`) | the most generated tokens. A script that forgets it gets 16 tokens. |
| `temperature` | 1.0 (`:308`) | 1.0 when the model has no generation config (`protocol.py:740`) | 0 picks the most probable token. Our scripts set 0 where a run must repeat. |
| `top_p`, `top_k`, `min_p` | 1.0, 0 (off), 0.0 (`:315`, `:318`, `:321`) | the same (`protocol.py:736`) | cut the tail of the distribution before the sampling. `top_k` and `min_p` are vLLM extras on the server. |
| `presence_penalty`, `frequency_penalty`, `repetition_penalty` | 0.0, 0.0, 1.0 (`:296`, `:300`, `:304`) | the same (`protocol.py:736`) | lower the probability of tokens that already appeared. The model card of Qwen3.5 asks for `presence_penalty` 1.5 to 2.0. |
| `n` | 1 (`:285`) | 1 (`protocol.py:277`) | the number of samples of one prompt |
| `seed` | `None` (`:325`) | `None` (`protocol.py:280`) | a seed for this request only, so that a sample repeats |
| `stop`, `stop_token_ids` | `None` (`:327`, `:330`) | `[]` (`protocol.py:281`) | strings or tokens that end the reply |
| `logprobs` | `None` (`:342`) | `False` (`protocol.py:269`) | returns the log probability of each generated token |
| `structured_outputs` | `None` (`:412`) | `response_format` (`protocol.py:279`) or `structured_outputs` (`protocol.py:424`) | a JSON schema, a regular expression, or a grammar that the reply must follow |
| `chat_template_kwargs` | an argument of `LLM.chat` | a field of the request (`protocol.py:406`) | variables of the chat template. For Qwen3.5, `enable_thinking`. |
| `output_kind` | `CUMULATIVE` | not a field | `DELTA` returns only the new tokens of each step (`async_engine.py`) |
| `stream`, `stream_options` | not fields | `False` (`protocol.py:283`) | server-sent events, one chunk per engine step |

## The LLM class

`LLM.generate` (`vllm/entrypoints/llm.py:442`) sends each prompt to the model as it is. `LLM.chat` (`vllm/entrypoints/llm.py:641`) applies the chat template first. Both take a list of prompts and return when the whole batch is done.

```bash
CUDA_VISIBLE_DEVICES=1 engines/vllm/env/.venv/bin/python engines/vllm/src/offline_generate.py
CUDA_VISIBLE_DEVICES=1 engines/vllm/env/.venv/bin/python engines/vllm/src/offline_chat.py
```

| Script | What it sends | Result on 2026-12-08 |
|---|---|---|
| `offline_generate.py` | 2 raw prompts, `n=2`, `temperature` 0.8, `seed` 0, `logprobs` 1 | 128 generated tokens (4 samples of 32) in 1.10 s. 29.6 s wall time in total. |
| `offline_chat.py` | 4 questions as chat messages, `temperature` 0 | 122 generated tokens in 0.20 s. 22.4 s wall time in total. |

The startup of the engine is almost all of the wall time. Both scripts set `max_model_len` 4096, `gpu_memory_utilization` 0.5, and `language_model_only`. The log then reported 6.74 GiB of available KV cache memory and 919 blocks (6.06 GiB). It also reported "54.06x" as the maximum concurrency for 4096 tokens per request. One request of 4096 tokens holds 17 blocks. The full-attention layers take 8 blocks (`4096 / 576`, rounded up). Each of the 3 groups of Gated DeltaNet layers takes 3 blocks. `919 / 17 = 54.06`.

The replies are fluent, and some are wrong (e.g. "continuous batching" as a process of a factory). Do not use them as facts.

## AsyncLLM

`AsyncLLM.generate` (`vllm/v1/engine/async_llm.py:753`) is an async generator. It yields one `RequestOutput` per engine step until the request finishes. The server calls the same method for each HTTP request. `src/async_engine.py` starts three requests together with `asyncio.gather` and records the arrival of each chunk.

```bash
CUDA_VISIBLE_DEVICES=1 engines/vllm/env/.venv/bin/python engines/vllm/src/async_engine.py
```

The run on 2026-12-08 printed the chunk order `0 1 0 1 2 0 1 2 0 1 2 ...`: one token for each request in each step. The three requests got their first chunk at 522 ms and 523 ms, and the 72 chunks (3 × 24 tokens) came in 0.64 s. So the engine steps the three requests as one batch. Requests 0 and 1 started one step before request 2. The first step of a new engine takes longer than the later steps, which explains the 522 ms (inferred, not measured apart).

The docstring of `generate` calls a raw prompt string deprecated (`async_llm.py:787`). The script passes a `TextPrompt` dictionary, `{"prompt": ...}`, which takes the same path without the warning (`async_llm.py:525`).

## The server

`vllm serve` builds one `AsyncLLM` and a FastAPI application around it (`vllm/entrypoints/launchers/api_server/entry.py:94`). Start it, wait for `/health`, and run the client:

```bash
CUDA_VISIBLE_DEVICES=1 engines/vllm/env/.venv/bin/vllm serve Qwen/Qwen3.5-2B \
  --revision 15852e8c16360a2fea060d615a32b45270f8a8fc --port 8000
engines/vllm/env/.venv/bin/python engines/vllm/src/online_client.py --mode chat
```

| Mode of `online_client.py` | Request | Result on 2026-12-08 |
|---|---|---|
| `chat` | `/v1/chat/completions`, `temperature` 0 | 26 prompt tokens, 43 completion tokens, `finish_reason` `stop` |
| `stream` | the same request with `stream=True` | the same text in 42 chunks. The first chunk came after 19.0 ms, then one chunk every 4.54 ms on average. |
| `completion` | `/v1/completions` on the raw text "The KV cache of a transformer decoder stores" | 8 prompt tokens. The reply repeated one sentence until it reached 128 tokens (`finish_reason` `length`). Greedy decoding without a penalty can loop. |
| `json` | `response_format` with a JSON schema of two fields | a valid object with `term` and `definition` |
| `thinking` | `chat_template_kwargs` `{"enable_thinking": true}` | 894 completion tokens instead of 43, for an answer of the same length |

The thinking mode is off by default for Qwen3.5-2B (model card). The template with thinking off writes an empty `<think>` block. That gives 26 prompt tokens against 24. Without a reasoning parser, the reasoning stays in `content`. With `--reasoning-parser qwen3`, the server put it into the field `reasoning`, and `usage` reported 862 reasoning tokens of the 894.

The three tests of `test/test_openai_server.py` passed against this server. They compare the prompt length with `/tokenize`, two greedy replies with each other, and a stream with the same reply without a stream.

## The batch runner

`vllm run-batch` reads a file in the OpenAI batch format: one JSON request per line, each with a `custom_id`. It writes one response per line. It starts its own engine and needs no server.

```bash
CUDA_VISIBLE_DEVICES=1 engines/vllm/env/.venv/bin/vllm run-batch \
  -i engines/vllm/src/batch_requests.jsonl -o archive/batch_out.jsonl \
  --model Qwen/Qwen3.5-2B --revision 15852e8c16360a2fea060d615a32b45270f8a8fc \
  --language-model-only --max-model-len 4096
```

The run on 2026-12-08 took 22.6 s and returned status 200 for the three requests. Two replies were the same text as the replies of `offline_chat.py` to the same questions. The third reply was different (34 tokens against 28), also at temperature 0. The batch had 3 requests here and 4 in `offline_chat.py`. A different batch can change the order of the floating-point sums in a kernel. That can change a greedy choice between two close tokens (inferred, not traced).

## Command-line clients

The CLI clients send requests to a running server. They take the model name from `/v1/models`.

```bash
engines/vllm/env/.venv/bin/vllm chat --url http://127.0.0.1:8000/v1 --quick "What is a KV cache? One sentence."
engines/vllm/env/.venv/bin/vllm complete --url http://127.0.0.1:8000/v1 --quick "The KV cache stores" --max-tokens 16
```

Without `--quick` (`vllm/entrypoints/cli/openai.py:188`), `vllm chat` keeps a conversation in the terminal. Both commands answered on 2026-12-08. `vllm bench serve` is the load test of a running server, and [architecture.md](architecture.md) gives its command.

## Experiment

### Does `--language-model-only` give the KV cache more memory?

Prediction: the vision encoder has 24 blocks (the backend table of the log). Without it, the weights shrink, and the profile run needs no image. So the KV cache should grow by at least the memory of the encoder weights.

Procedure: start the server two times, with the default flags and with `--language-model-only --reasoning-parser qwen3`. The reasoning parser does not change the memory.

| Quantity (log source) | Default | `--language-model-only` | Change |
|---|---|---|---|
| Memory of the model (`model_runner.py:461`) | 4.18 GiB | 3.56 GiB | −0.62 GiB |
| Available KV cache memory (`gpu_worker.py:866`) | 17.37 GiB | 18.53 GiB | +1.16 GiB |
| KV blocks (`extensible_kv_cache.py:546`) | 2300 (15.16 GiB) | 2480 (16.35 GiB) | +180 blocks, +7.8 % |
| Maximum concurrency at 262,144 tokens (`kv_cache_utils.py:1218`) | 4.95x | 5.33x | `2300 / 465` and `2480 / 465` |
| Time to a healthy server | 26.2 s | 22.7 s | −3.5 s |
| GPU memory in use (`nvidia-smi`) | 21,649 MiB | 22,193 MiB | +544 MiB |

Result: the prediction holds. The KV cache gained 1.16 GiB, almost two times the 0.62 GiB of the encoder weights. The rest is the memory of the image profile run and of the encoder cache (0.06 GiB, `encoder_runner.py:176`). The text-only engine does not reserve them (inferred from the log lines). The GPU shows more memory in use, because the extensible KV cache grows into the memory that the encoder left free.

## Takeaways

- The log value "GPU KV cache size: N tokens" is the maximum concurrency times `max_model_len` (`v1/core/kv_cache_utils.py:1199`). It is not the number of tokens that the cache holds. For a hybrid model the two differ, and the topic note `kv_cache` must use the block count.
- A request of a hybrid model holds blocks of two kinds. The blocks of the full-attention layers grow with its length. The blocks of each Gated DeltaNet group hold a state of fixed size. The `linear_attention` topic starts from here.
- `SamplingParams` defaults to 16 tokens and the server to the rest of the context. A comparison of the `LLM` class with the server must set `max_tokens` in both.
- A greedy reply can change with the composition of the batch. A test that compares two runs must use the same batch, or allow that difference.
- The thinking mode cost 20 times the tokens of the reply here (894 against 43). A benchmark must state which mode it uses.
- Next: the baseline of `vllm bench serve` under a fixed protocol, and the path of one request from `AsyncLLM.generate` through EngineCore (`doc/todo.md`).
