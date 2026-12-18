# Context length - How the speed, the memory, and the replies of a model change when the prompt grows to the maximum context

**Last Updated**: 2026-12-18
**Status**: theory, read in vLLM, experiment
**Commits**: `vllm` at `4cc0dd4cb9`

A benchmark of a server usually sends short prompts of a few hundred tokens. A model of today accepts much more: Qwen3.5-2B accepts 262,144 tokens. A team that selects a model and a runner for long documents needs two answers. How does the runner behave when the prompt is near the maximum context: the time to the first token, the time per token, the memory, the count of requests that fit, and the failures? And does the model still use the whole prompt: does it find a fact in it, and does it give a normal reply?

This note answers both questions for Qwen3.5-2B on vLLM and one RTX 4090. The prompt length is the only axis. Each point is a fraction of the maximum context of the model, so a second model can use the same points. The theory predicts each runner number from the costs that earlier notes derived. The second part reads what vLLM does with a long prompt, from the length check to the KV blocks. The third part measures 10 prompt lengths from 1,024 to 260,096 tokens. It adds 6 long prompts at the same time, the prompts at the limit, a retrieval check of the model at each length, and the GPU time by kind of kernel. llama.cpp is not part of the note today. The note builds on [inference basics](../../inference_basics/doc/inference_basics.md) (the work of the weight matrices), [KV cache](../../kv_cache/doc/kv_cache.md) (the bytes per token), and [attention](../../attention/doc/attention.md) (the cost of the scores in prefill and decode).

## Theory

### Why it exists

A short-prompt benchmark measures the weights, not the context. At 1,024 tokens a decode step of Qwen3.5-2B reads 3.76 GB of weights and 13 MB of keys and values, so TPOT is the read of the weights. A prefill of 1,024 tokens spends 0.9 % of its work on the attention scores. So the short benchmark shows almost no cost that depends on the context, and its numbers do not transfer to a long prompt.

Three costs grow with the prompt length `P`, and the short benchmark hides each one:

| Cost | Grows as | What it changes for a user |
|---|---|---|
| The attention work of the prefill | `P^2` | the time to the first token |
| The read of the keys and the values in each decode step | `P` | the time per output token |
| The KV cache of one request | `P` | the count of requests that the server holds at one time |

The model can also change its behavior. A model can accept a long prompt and still not use all of it. The fact that the reply needs can be at the start, in the middle, or at the end of the prompt. Liu et al. found that several models answer worse when the fact is in the middle of a long prompt ([Lost in the Middle](https://arxiv.org/abs/2307.03172), Figure 1). A simple test hides one fact, the needle, in a long text, and asks for it ([passkey retrieval](https://arxiv.org/abs/2305.16300), Section 4.2). The test does not prove that a model understands a long text. It shows when a model fails to read one part of it.

### Mechanism

One request has a prompt of `P` tokens and a reply of `N` tokens. The study keeps everything fixed except `P`.

| Symbol | Meaning | Value for Qwen3.5-2B | Source |
|---|---|---|---|
| `L_max` | the maximum context of the model: prompt and reply together | 262,144 tokens | `max_position_embeddings` of the config |
| `P` | the prompt tokens of one request | 1,024 to 260,096 | the sweep |
| `P_0` | the prompt of the short reference point | 1,024 | the sweep |
| `N` | the reply tokens of one request | 256 | the sweep |
| `T` | the context of one decode step: the tokens before the new token | `P` to `P + N - 1` | |
| `F_tok` | the matrix work of one token in all layers | 2,746,318,848 FLOP | [inference basics](../../inference_basics/doc/inference_basics.md#cost) |
| `F_att(P)` | the attention work of a prefill of `P` tokens | `49,152 x P (P + 1) / 2` FLOP | [attention](../../attention/doc/attention.md#cost) |
| `M_token` | the keys and the values of one token in the 6 full-attention layers | 12,288 bytes | [KV cache](../../kv_cache/doc/kv_cache.md#cost) |
| `R` | the measured `bfloat16` product rate of the GPU | 168.4 TFLOPS | [GEMM](../../gemm/doc/gemm.md#where-is-the-ridge-of-the-rtx-4090) |
| `BW` | the measured read bandwidth of the GPU | 955 GB/s | [GEMM](../../gemm/doc/gemm.md#where-is-the-ridge-of-the-rtx-4090) |
| `b` | the positions of one KV block | 576 | the engine, see "Implementation" |
| `S` | the state blocks of one request, at most | 9 | the engine, see "Implementation" |
| `K` | the blocks of the KV pool of one server | 2,300 | the engine, see "Implementation" |

Each runner number starts at its measured value at `P_0` and adds what the longer prompt adds.

**Time to the first token.** The prefill of `P` tokens does `P` times the matrix work and all attention pairs of the prompt. A long prefill is bound by the arithmetic ([attention](../../attention/doc/attention.md#cost), the intensity). So each added FLOP adds `1 / R` seconds at best:

$$\text{TTFT}(P) \approx \text{TTFT}(P_0) + \frac{(P - P_0)\,F_{tok} + F_{att}(P) - F_{att}(P_0)}{R}$$

The first term grows with `P`, and the second with `P^2`. They are equal at `P` = 111,748 tokens ([attention](../../attention/doc/attention.md#cost)). Above that length the attention is the larger part of the prefill.

**Time per output token.** A decode step reads the weights one time and the keys and the values of all `T` positions. The read of the weights does not change with `P`. So each added prompt token adds `M_token / BW` seconds to each step:

$$\text{TPOT}(P) \approx \text{TPOT}(P_0) + \frac{(P - P_0)\,M_{token}}{BW}$$

At `P` = 260,096 the added read is 3.18 GB, close to the 3.76 GB of the weights. So TPOT can almost double, and it cannot grow more than that.

**The memory of one request.** The engine stores the keys and the values in blocks of `b` positions. One request also holds a few blocks for the fixed state of the 18 Gated DeltaNet layers, at most `S`. The server has `K` blocks in total, and one of them is a null block. So:

$$\text{blocks}(P) = \left\lceil \frac{P + N}{b} \right\rceil + S, \qquad \text{fit}(P) = \left\lfloor \frac{K - 1}{\text{blocks}(P)} \right\rfloor$$

`fit` is the count of requests of this length that the pool holds at one time. It falls as `1 / P`. The memory of the GPU does not change with `P`: the server reserves the whole pool when it starts. So a tool that reads the GPU memory sees the same value for each prompt. The share of the pool that the requests hold is the number that changes.

**The model.** Each full-attention layer can read each position of the prompt. So the 6 full-attention layers can reach a fact at any depth, and the ideal score is 100 % at each length up to `L_max`. Two parts of the model can still lose a fact. A softmax over `T` keys gives each key a smaller weight when `T` grows, so the key of the fact must score much higher than the others. The 18 Gated DeltaNet layers keep a fixed state of 16 x 128 x 128 numbers per layer for any `T`, so they cannot hold each fact of a long prompt. The study measures, and it does not predict a score below 100 %.

### Cost

The prediction for each point of the sweep, from `../src/predict.py` with the measured values at `P_0`: TTFT 30.51 ms and TPOT 4.58 ms. "Attention" is `F_att` as a part of the whole work of the prefill. "KV read" is the keys and the values that one decode step reads at the middle of the reply.

| `P` | Fraction of `L_max` | TTFT | Attention | TPOT | KV read | Blocks | Pool held | Requests that fit |
|---|---|---|---|---|---|---|---|---|
| 1,024 | 0.4 % | 0.031 s | 0.9 % | 4.58 ms | 14 MB | 12 | 0.5 % | 191 |
| 2,048 | 0.8 % | 0.048 s | 1.8 % | 4.59 ms | 27 MB | 13 | 0.6 % | 176 |
| 4,096 | 1.6 % | 0.083 s | 3.5 % | 4.62 ms | 52 MB | 17 | 0.7 % | 135 |
| 8,192 | 3.1 % | 0.157 s | 6.8 % | 4.67 ms | 102 MB | 24 | 1.0 % | 95 |
| 16,384 | 6.2 % | 0.320 s | 12.8 % | 4.78 ms | 203 MB | 38 | 1.7 % | 60 |
| 32,768 | 12.5 % | 0.705 s | 22.7 % | 4.99 ms | 404 MB | 67 | 2.9 % | 34 |
| 65,536 | 25.0 % | 1.709 s | 37.0 % | 5.41 ms | 807 MB | 124 | 5.4 % | 18 |
| 131,072 | 50.0 % | 4.658 s | 54.0 % | 6.25 ms | 1,612 MB | 237 | 10.3 % | 9 |
| 196,608 | 75.0 % | 8.861 s | 63.8 % | 7.10 ms | 2,417 MB | 351 | 15.3 % | 6 |
| 260,096 | 99.2 % | 14.128 s | 69.9 % | 7.91 ms | 3,198 MB | 461 | 20.1 % | 4 |

Three predictions follow for the point near the maximum. The TTFT is about 460 times the TTFT of the short point, and the attention is 70 % of the prefill. The TPOT is about 1.7 times the short TPOT. The pool holds 4 such requests, against 191 short ones.

The TTFT of the table is a floor more than an estimate. It charges each FLOP at the roof `R`. The kernels of a real prefill reach about 0.84 of `R` at a long prompt ([attention](../../attention/doc/attention.md#where-does-the-time-of-a-long-prompt-go-in-vllm)), and the Gated DeltaNet layers add work that the formula leaves out.

### Variants and trade-offs

Each lever lowers one term of the cost above. None of them was measured in this note.

| Lever | What it changes | What it costs | Where |
|---|---|---|---|
| A KV cache in 8 bits (`--kv-cache-dtype fp8` in vLLM, `-ctk q8_0 -ctv q8_0` in llama.cpp) | `M_token` falls by half. The TPOT growth falls by half, and about twice as many long requests fit. | a parity check of the replies | the [KV cache](../../kv_cache/doc/kv_cache.md) topic |
| Prefix caching (on in vLLM by default, `--cache-reuse` in `llama-server`) | A request that repeats a long prefix skips its prefill. Its TTFT falls to the part that is new. | only for a shared prefix. The cached blocks are free blocks that a new request can take back. | the planned prefix caching topic |
| The budget of a prefill step (`--max-num-batched-tokens`) | A larger budget cuts a long prompt into fewer steps. Other requests wait longer for each step. | the TPOT of the other requests | the planned scheduling topic |
| Fewer full-attention layers (a hybrid model, a sliding window) | `F_att` and `M_token` scale with the count of full-attention layers. Qwen3.5-2B has 6 of 24. | a model choice, and a retrieval check | the [codesign](../../codesign/doc/codesign.md) note, the planned linear attention topic |
| A KV cache in host memory (offload) | More context than the GPU holds | the copy over PCIe in each step | the planned KV offload topic |

## Implementation in Inference Engines

### vLLM

The paths below start from the submodule root, `engines/vllm/vllm/`. The commit is in the header.

#### Architecture

A long prompt meets four modules of the [engine map](../../../engines/vllm/doc/architecture.md#architecture), in this order. The renderer of the API server checks the length. The scheduler of `EngineCore` admits the request when its blocks fit, and it cuts the prompt into prefill steps. The KV cache manager gives the blocks. The model runner computes each step.

```mermaid
flowchart LR
    C[client: prompt of P tokens] --> R[API server: renderer<br/>length check]
    R -->|P > max_model_len| E[HTTP 400]
    R --> S[EngineCore: scheduler<br/>admit when the blocks fit]
    S --> K[KV cache manager<br/>blocks of 576 positions]
    S -->|steps of at most 2,048 tokens| M[model runner<br/>prefill, then decode]
    K --> M
    M --> O[reply of N tokens]
```

#### Structure

```text
vllm/vllm/
├── renderers/params.py                     # the length check of a prompt: max_model_len
├── entrypoints/serve/utils/api_utils.py    # get_max_tokens: the reply budget, max_model_len - P
├── config/cache.py                         # gpu_memory_utilization: 1.0 by default with the extensible KV cache
├── engine/arg_utils.py                     # the budget of a step: 2,048 tokens for the API server on this GPU
├── platforms/interface.py                  # the block size of a hybrid model: 576 positions
├── v1/worker/gpu_worker.py                 # the memory that the KV cache can take
├── v1/worker/extensible_kv_cache.py        # the blocks that the server commits after its warm-up
├── v1/core/kv_cache_utils.py               # the maximum concurrency at max_model_len
├── v1/core/single_type_kv_cache_manager.py # the state blocks of a Gated DeltaNet group
├── v1/core/block_pool.py                   # the KV cache use that /metrics publishes
└── v1/core/sched/scheduler.py              # admission, the cut into steps, preemption
```

#### The memory plan at startup

The server sizes its KV pool one time, at startup, from the free memory of the GPU. It does not depend on the prompts that arrive later. The [architecture note](../../../engines/vllm/doc/architecture.md#memory-and-context-settings) has the measured plan for six settings of `--gpu-memory-utilization` and `--max-model-len`. Two results matter here. The pool has 2,300 blocks of 576 positions for any `--max-model-len`, so the setting of the study, `--max-model-len 262144`, costs no memory. And the server refuses to start when one request of `max_model_len` tokens does not fit in the pool (`vllm/v1/core/kv_cache_planning.py:130`).

#### The length check

The renderer counts the tokens of a prompt. It rejects a prompt above `max_model_len` with HTTP 400 and the message "This model's maximum context length is ..." (`vllm/renderers/params.py:579`). A prompt and its reply share the context. So `get_max_tokens` limits the reply to `max_model_len - P` tokens (`vllm/entrypoints/serve/utils/api_utils.py:234`). A prompt that leaves less room than the `max_tokens` of the request does not fail: its reply stops early, with the finish reason `length`.

#### Admission and the blocks of one request

The scheduler admits a waiting request only when the blocks of its whole prompt fit in the free blocks of the pool. The flag `scheduler_reserve_full_isl` is on by default (`vllm/config/scheduler.py:231`), and the scheduler passes it to `allocate_slots` (`vllm/v1/core/sched/scheduler.py:1535`). A request that does not fit stays in the waiting queue. So a burst of long prompts waits, and it is not preempted.

One request holds two kinds of blocks. The attention group gets one block per 576 positions of the prompt and the reply. Each of the 3 Gated DeltaNet groups holds the blocks of its state: at most `2 + 1` blocks with prefix caching, the current state, the state of the step before, and one checkpoint of the prefill (`vllm/v1/core/single_type_kv_cache_manager.py:1883`). The manager frees the older state block when the next one exists (`:2144`). So the planner counts `S` = 9, and the startup line "Maximum concurrency for 262,144 tokens per request: 4.95x" uses that count (`vllm/v1/core/kv_cache_utils.py:1190`). The measured peak is up to 6 blocks below it for short prompts and up to 3 blocks above it for long prompts (see the experiment). The note has not traced the cause.

`/metrics` publishes the use of the pool as `vllm:kv_cache_usage_perc`. It is `1 - free / (K - 1)` (`vllm/v1/core/block_pool.py:937`). A block that a finished request left in the prefix cache counts as free, because a new request can take it back.

#### The prefill in steps, and the decode

The API server gives each step a budget of 2,048 tokens on this GPU (`vllm/engine/arg_utils.py:3067`). For this model the scheduler also ends each prefill step at a block boundary of 576 positions, so a step has 1,728 tokens (`3 x 576`). The [attention note](../../attention/doc/attention.md#a-long-prompt-is-cut-into-steps) has the details. A prompt of 260,096 tokens then takes about 151 steps before the first token. Each step reads the keys of all earlier steps, so the attention work of all steps is the `F_att(P)` of one prefill.

A decode step reads the keys and the values of all `T` positions with the split-KV kernel of FlashAttention. The [attention note](../../attention/doc/attention.md#where-does-the-time-of-a-long-prompt-go-in-vllm) measured that kernel at 1.10 times the floor `M_att / BW` for a context of 260,003 tokens.

### Ideal against real

| The theory | vLLM | Consequence |
|---|---|---|
| A prefill of `P` tokens is one call. | It is about `P / 1,728` steps of 1,728 tokens. | The work is the same. Each step adds its fixed cost, and the experiment measures the sum. |
| TTFT grows with the work at the rate `R`. | The kernels reach about 0.84 of `R`, and the Gated DeltaNet layers add work that the count leaves out. | The prediction of TTFT is low. The experiment measures by how much. |
| One request holds `blocks(P)` blocks. | It holds the attention blocks, and state blocks whose count changes during the prefill. | The measured peak is 3 to 6 blocks below the prediction at 1K and 2K, and 0 to 3 blocks above it from 4K on. That is at most 0.26 % of the pool, and the count of requests that fit does not change. |
| The memory of the GPU grows with `P`. | The server reserves the pool at startup. | `nvidia-smi` shows one value for each `P`. The KV cache use of `/metrics` is the number to read. |
| A prompt above `L_max` fails. | A prompt above `max_model_len` gets HTTP 400. A prompt that leaves too little room gets a shorter reply. | A client must count the prompt and the reply together. |
| A request that fits in the pool runs at once. | The scheduler admits a new prompt only when the budget of the step has room for one block of 576 tokens. A prefill step of 1,728 tokens leaves 320 (`2,048 - 1,728`). | Long prompts that arrive together start their prefills one after the other. The experiment measures the wait. |

## Experiment

### Setup

Every run of this part used one environment:

| Item | Value |
|---|---|
| Date | 2026-12-18 |
| Machine and device | Ryzen 9 9950X, RTX 4090 (GPU 1 of 2, 24,564 MiB, 450 W limit), driver 580.196.07 (CUDA 13.0), no other process on GPU 1 |
| Engine | vLLM `v0.35.0` at `4cc0dd4cb9`, torch 2.14.0+cu130, the environment of `engines/vllm/env/` |
| Model | `Qwen/Qwen3.5-2B` at revision `15852e8c16360a2fea060d615a32b45270f8a8fc`, bfloat16 weights and KV cache |
| Server | `vllm serve` with `--max-model-len 262144` and the defaults: prefix caching on, CUDA graphs on, a step budget of 2,048 tokens, 2,300 blocks of 576 positions |
| Request | a reply of 256 tokens, `--temperature 0`, one request at a time unless a section says otherwise |

The code of the experiments:

| Module | What it does | The claim that it checks |
|---|---|---|
| `engines/vllm/src/context_sweep.py` | starts one server, runs `vllm bench serve` at each of the 10 lengths, then the load step, and samples `/metrics` 4 times per second and `nvidia-smi` 1 time per second | the growth of TTFT, TPOT, and the pool held |
| `engines/vllm/src/context_limit.py` | sends 4 prompts at the edge of `max_model_len` to `/v1/completions` | the length check |
| `src/needle.py`, `src/retrieval.py` | build a log of our own synthetic sentences with one hidden access code, and ask the server for the code | that the model reads the whole prompt |
| `engines/vllm/src/context_profile.py`, `engines/vllm/src/kernel_split.py` | record one Nsight Systems timeline per length, and sum the GPU time per kind of kernel | where the time goes |
| `src/predict.py` | the prediction of "Cost" | |
| `src/results.py`, `src/figures.py`, `src/records.py` | turn the raw output into `results.json`, the figures, and one profile record per length | |
| `src/report.py`, `src/system_analysis.py` | write the team report (abstract, methods, results, discussion) and the analysis of three operating points (decode at 1K and 254K, prefill at 254K) in [doc/progress/context_length/](../../../doc/progress/context_length/) | |

```bash
R=topics/context_length/doc/records/profiles/20261218_vllm_context_sweep/raw
engines/vllm/env/.venv/bin/python engines/vllm/src/context_sweep.py --out $R
uv run python -m topics.context_length.src.results --raw $R
uv run pytest topics/context_length
```

The sweep runs about 32 minutes. Each length has 5 warm-up requests and 20 measured requests. `vllm bench serve` gives the warm-up requests and its first test request a unique `cache_salt`, so they do not fill the prefix cache for the measured requests (`vllm/benchmarks/serve.py:76`). Each length has its own seed, so no prompt starts with the tokens of another. The counter `vllm:prompt_tokens_cached_total` stayed at 0 for the whole sweep: no request skipped a part of its prefill.

The script runs `vllm bench serve` with `HF_HUB_OFFLINE=1`, so the tokenizer comes from the local cache of the pinned revision.

### What happens at the limit?

The prediction from "The length check": a prompt above 262,144 tokens gets HTTP 400, and a prompt that leaves less room than `max_tokens` gets a shorter reply. The probe needs a running server with `--max-model-len 262144`, the server of "Setup".

```bash
engines/vllm/env/.venv/bin/python engines/vllm/src/context_limit.py --out $R/limit.json
```

| Prompt tokens | `max_tokens` | HTTP status | Result |
|---|---|---|---|
| 260,096 | 256 | 200 | 256 tokens, finish reason `length` |
| 262,000 | 256 | 200 | 144 tokens (`262,144 - 262,000`), finish reason `length` |
| 262,144 | 256 | 400 | "max_tokens must be at least 1, got 0." |
| 262,145 | 256 | 400 | "This model's maximum context length is 262144 tokens. However, your prompt contains at least 262145 input tokens, ..." |

- **The server shortens the reply, and it does not warn.** The prompt of 262,000 tokens got 144 tokens and the finish reason `length`. A reply that used all 256 tokens has the same reason. A client must compare `completion_tokens` with `max_tokens`.
- **A prompt of exactly `max_model_len` tokens fails with a misleading message.** `get_max_tokens` gives a budget of 0 tokens, and the check of the sampling settings rejects it (`vllm/sampling_params.py:728`). The message names `max_tokens`, not the prompt.

### How do TTFT and TPOT grow with the prompt?

The prediction is the table of "Cost". The TTFT grows with the work of the prefill, and the TPOT with the bytes of the keys and the values. The record of each length is `records/profiles/20261218_vllm_context_<length>/record.json`.

| `P` | Fraction of `L_max` | TTFT, median (P10 to P90) | TTFT predicted | Measured / predicted | Prefill tokens/s | TPOT, median | TPOT predicted | Measured / predicted |
|---|---|---|---|---|---|---|---|---|
| 1,024 | 0.4 % | 0.031 s (0.030 to 0.031) | 0.031 s | 1.00 | 33,561 | 4.58 ms | 4.58 ms | 1.00 |
| 2,048 | 0.8 % | 0.055 s (0.053 to 0.057) | 0.048 s | 1.16 | 37,171 | 4.60 ms | 4.59 ms | 1.00 |
| 4,096 | 1.6 % | 0.111 s (0.108 to 0.115) | 0.083 s | 1.34 | 36,817 | 4.72 ms | 4.62 ms | 1.02 |
| 8,192 | 3.1 % | 0.219 s (0.214 to 0.222) | 0.157 s | 1.39 | 37,441 | 4.81 ms | 4.67 ms | 1.03 |
| 16,384 | 6.2 % | 0.458 s (0.451 to 0.469) | 0.320 s | 1.43 | 35,783 | 4.87 ms | 4.78 ms | 1.02 |
| 32,768 | 12.5 % | 1.013 s (1.002 to 1.029) | 0.705 s | 1.44 | 32,341 | 5.10 ms | 4.99 ms | 1.02 |
| 65,536 | 25.0 % | 2.446 s (2.426 to 2.467) | 1.709 s | 1.43 | 26,790 | 5.54 ms | 5.41 ms | 1.02 |
| 131,072 | 50.0 % | 6.610 s (6.557 to 6.708) | 4.658 s | 1.42 | 19,828 | 6.49 ms | 6.25 ms | 1.04 |
| 196,608 | 75.0 % | 12.485 s (12.465 to 12.536) | 8.861 s | 1.41 | 15,747 | 7.35 ms | 7.10 ms | 1.04 |
| 260,096 | 99.2 % | 19.798 s (19.758 to 19.878) | 14.128 s | 1.40 | 13,138 | 8.17 ms | 7.91 ms | 1.03 |

![TTFT and TPOT against the prompt length, measured and predicted](figures/context_length_latency.png)

- **The shape of TTFT is the predicted shape.** From 4,096 tokens on, the measured TTFT is 1.34 to 1.44 times the prediction, and the ratio stays almost constant. So the formula has the right terms, and the GPU runs the prefill at about 1 / 1.4 = 0.71 of the roof `R`. At 260,096 tokens the TTFT is 19.8 s, 649 times the TTFT of 1,024 tokens. The prefill rate falls from 37,000 to 13,000 tokens per second, because the attention work of each token grows with its position.
- **The TPOT is the predicted TPOT within 4 %.** It grows from 4.58 ms to 8.17 ms, 1.78 times. The slope is 13.85 µs per 1,000 tokens of context. For 12,288 bytes per token that is a read rate of 887 GB/s, 0.93 of the measured `BW`.
- **The spread is small.** At each length the P10 and the P90 of TTFT are within 1.5 % of the median, and the TPOT within 0.1 %. 20 requests are enough for each point.
- **The GPU memory does not change.** `nvidia-smi` shows 21,827 MiB at each length from 2,048 tokens on. The median board power grows from 286 W to 378 to 393 W above 128K, and the SM clock stays at 2,685 to 2,715 MHz.

### How much of the KV pool does one request hold?

The prediction is `blocks(P)` and `fit(P)` of "Mechanism". The measured value is the peak of `vllm:kv_cache_usage_perc` during the 20 requests of a length, times the 2,299 usable blocks.

| `P` | Blocks predicted | Blocks measured (peak) | Pool held, measured | Requests that fit, predicted |
|---|---|---|---|---|
| 1,024 | 12 | 9 | 0.39 % | 191 |
| 2,048 | 13 | 7 | 0.30 % | 176 |
| 4,096 | 17 | 20 | 0.87 % | 135 |
| 8,192 | 24 | 27 | 1.17 % | 95 |
| 16,384 | 38 | 38 | 1.65 % | 60 |
| 32,768 | 67 | 69 | 3.00 % | 34 |
| 65,536 | 124 | 126 | 5.48 % | 18 |
| 131,072 | 237 | 240 | 10.44 % | 9 |
| 196,608 | 351 | 354 | 15.40 % | 6 |
| 260,096 | 461 | 464 | 20.18 % | 4 |

![The KV pool that one request holds, and the requests that fit](figures/context_length_capacity.png)

- **One request near the maximum holds a fifth of the pool.** The peak is 464 blocks, 20.18 % of the pool. The pool holds 4 such requests, against 191 requests of 1,024 tokens.
- **The prediction is within 6 blocks.** At 1,024 and 2,048 tokens the peak is 3 to 6 blocks below the prediction. From 4,096 tokens on it is 0 to 3 blocks above it. So the count of state blocks at the peak is not always 9. The difference is at most 0.26 % of the pool, and it does not change the count of requests that fit.

### What happens when several long prompts arrive together?

The load step of the sweep sends 6 prompts of 260,096 tokens at the same time, with no warm-up. The prediction from the pool: 4 requests run together, and 2 wait. The record is `records/profiles/20261218_vllm_context_load_260096/record.json`.

![Six long prompts at once: the time line of each request, the requests that run and wait, and the pool in use](figures/context_length_load.png)

| Request, by first token | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| TTFT | 20.2 s | 46.1 s | 72.0 s | 98.1 s | 124.0 s | 150.0 s |
| Request latency | 62.8 s | 88.6 s | 114.6 s | 140.7 s | 151.2 s | 152.4 s |

- **The prefills run one after the other.** At most 3 requests ran at one time. From the time line, that is 1 in prefill and up to 2 in decode. 5 requests waited at the start. The first tokens arrive 26 s apart. The pool was never full: its peak was 53.7 %, and no request was preempted.
- **The step budget is the limit, not the pool.** A prefill step of 1,728 tokens leaves 320 tokens of the budget of 2,048, and 319 when a decode shares the step. The first chunk of a new prompt must end at a block boundary of 576 tokens. So `_mamba_block_aligned_split` gives 0 tokens, and the scheduler stops (`vllm/v1/core/sched/scheduler.py:1431`). This cause is read in the code and agrees with the run. It was not traced with a breakpoint.
- **A prefill slows each decode that shares its step.** The median TPOT of the 6 requests was 166.9 ms, 20 times the TPOT of one request alone. Each decode step of a running request also carries a prefill chunk of 1,728 tokens of the next request, at a context of up to 260,000 tokens.
- **The batch gives no gain.** The 6 requests took 152.4 s in total. One request at a time takes 21.9 s each, 131 s for 6. A server that receives long documents needs a queue in front, a larger step budget, or several GPUs, not a larger pool.

### Does the model find a fact at each depth?

The runner numbers say nothing about the replies. This check asks whether the model still uses a prompt near the maximum. `src/needle.py` writes a log of synthetic sentences of our own ("On day 12, the station at Pryce received 872 crates of glass."). It puts one sentence with a 7-digit access code at 10 %, 50 %, or 90 % of the log. The prompt ends with the question "What is the access code of the amber vault? Answer with the number only." `build_prompt` fits the log to the target length with the `/tokenize` endpoint of the server. So each prompt, with the chat template, has at most the target length. The request is a chat request at temperature 0 with thinking off (`chat_template_kwargs: {"enable_thinking": false}`) and `max_tokens` 64. A reply is correct when it holds the code as one number. The prediction from "Mechanism": each full-attention layer can read each position, so the ideal score is 9 of 9 at each length.

```bash
# with the server of the sweep up
uv run python -m topics.context_length.src.retrieval --url http://127.0.0.1:8000 --out $R/retrieval.jsonl
```

![Correct replies for each length and depth of the fact](figures/context_length_retrieval.png)

- **The model found the fact in 89 of 90 prompts.** Each prompt from 2,048 to 260,096 tokens got the code, at each depth. Near the maximum, the prompts had 260,072 to 260,095 tokens, and each reply was the 7-digit code alone, 8 tokens.
- **The one miss is a short prompt.** At 1,024 tokens and 90 % depth, one reply started a list of the log lines ("To find the access code of the amber vault, we need to locate ..."). It reached the limit of 64 tokens before the code. That is a reply format, not a lost fact.
- **No reply was empty or a loop.** The fraction of repeated 4-word groups was 0 in each reply.
- **The check is easy.** The fact is the one sentence of its kind in a log of similar sentences, and the question names it. A score of 9 of 9 shows that the prompt reaches the model. It does not show that the model can reason over the whole prompt, or find a fact that is like its neighbours.

The prompts of one seed have the same log before the fact. So the prompt at 50 % depth starts with the same tokens as the prompt at 10 % depth up to the fact. The prefix cache can take a part of the prefill, and the time of these requests is not a measurement of TTFT. The sweep gives the TTFT.

### Where does the GPU time go?

The sweep gives the times of a request, not their parts. `engines/vllm/src/context_profile.py` starts the server of the sweep under Nsight Systems, with the CUDA profiler of vLLM (`--profiler-config '{"profiler": "cuda"}'`). For each of 5 lengths, `vllm bench serve --profile` sends 1 warm-up request, then starts the capture, sends 1 request, and stops the capture. `engines/vllm/src/kernel_split.py` reads the kernels of each report from its SQLite export and sums their time by kind. The prediction from "Cost": the attention takes 70 % of the prefill work at 260,096 tokens. A decode step adds the KV read of 3.2 GB to the read of the weights.

```bash
P=topics/context_length/doc/records/profiles/20261218_vllm_context_profile/raw
engines/vllm/env/.venv/bin/python engines/vllm/src/context_profile.py --out $P
engines/vllm/env/.venv/bin/python engines/vllm/src/kernel_split.py --reports $P --out $R/kernels.json
```

The split uses two facts of the run. A prefill step has more than 512 tokens, so it runs without a CUDA graph. A decode step runs as one CUDA graph, and the unembed matrix and the sampler of each step run after it, without a graph. So the prefill is each kernel before the first kernel of a graph, and the decode is each kernel after it. The profiled requests had a TTFT within 3 % and a TPOT within 0.8 % of the medians of the sweep, so the profiler changed the timing little.

| `P` | Prefill kernels | Weight matrices | Attention | Attention share, measured | Attention share, predicted | Gated DeltaNet | One decode step | Weight matrices | Unembed matrix | Attention | Attention / read floor |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1,024 | 0.021 s | 0.018 s | 0.000 s | 1.8 % | 0.9 % | 0.002 s | 4.71 ms | 3.23 ms | 1.06 ms | 0.14 ms | |
| 8,192 | 0.190 s | 0.146 s | 0.017 s | 8.7 % | 6.8 % | 0.013 s | 4.94 ms | 3.29 ms | 1.07 ms | 0.27 ms | 2.48 |
| 32,768 | 0.920 s | 0.586 s | 0.222 s | 24.2 % | 22.7 % | 0.054 s | 5.22 ms | 3.27 ms | 1.06 ms | 0.57 ms | 1.34 |
| 131,072 | 6.259 s | 2.349 s | 3.462 s | 55.3 % | 54.0 % | 0.215 s | 6.62 ms | 3.23 ms | 1.06 ms | 2.01 ms | 1.19 |
| 260,096 | 19.099 s | 4.674 s | 13.536 s | 70.9 % | 69.9 % | 0.427 s | 8.31 ms | 3.23 ms | 1.06 ms | 3.71 ms | 1.11 |

"Read floor" is the KV read of 6 layers at the middle of the reply, `12,288 x (P + 128)` bytes, at `BW`. The decode columns are the kernel time of the decode phase divided by its 255 steps. They add up to 1.2 % more than the wall time of a step, so a few kernels overlap (inferred).

![GPU kernel time by kind: the prefill, and one decode step](figures/context_length_breakdown.png)

- **The attention share of the prefill is the predicted share.** At 260,096 tokens the attention kernels take 70.9 % of the prefill time, and the count of "Cost" gives 69.9 %. The two shares agree within 2 points at each length.
- **The attention kernels cause most of the gap to the prediction.** The weight matrices of the prefill run at 0.91 of `R`. The attention kernels do `1.66e15` FLOP in 13.54 s at 260,096 tokens: 123 TFLOPS, 0.73 of `R`. A prefill step of 1,728 queries against up to 260,000 keys is less efficient than one large call. The [attention](../../attention/doc/attention.md#where-does-the-time-of-a-long-prompt-go-in-vllm) note measured one call without steps at 0.84 of `R`.
- **A decode step near the maximum has two equal parts.** The weight matrices and the unembed matrix take 4.29 ms at each length. The attention grows from 0.14 ms to 3.71 ms, 1.11 times its read floor. The Gated DeltaNet kernels take 0.09 to 0.12 ms at each length, because their state does not grow.
- **The unembed matrix is a fixed cost of 1.06 ms per token.** It reads `248,320 x 2,048 x 2` bytes = 1.02 GB per step, at the memory rate. It is 23 % of a decode step at 1,024 tokens.

### Check yourself

1. Predict the TTFT of a prompt of 98,304 tokens from the table of "How do TTFT and TPOT grow with the prompt?". Then run `uv run python -m topics.context_length.src.predict --ttft-ms 30.511 --tpot-ms 4.581` and multiply its TTFT by 1.42.
2. How many requests of 65,536 tokens fit in the pool? Derive it with `blocks(P)`, then compare with the startup line of a server with `--max-model-len 65536` (`engines/vllm/doc/architecture.md`, "Memory and context settings").
3. Two prompts of 131,072 tokens arrive at the same time. When does the second one get its first token? Use the prefill time of the table and "What happens when several long prompts arrive together?".
4. A client sends a prompt of 262,100 tokens with `max_tokens` 256. What does it get back? Check with `context_limit.py` after you add the case to `CASES`.
5. With an 8-bit KV cache, what TPOT do you expect at 260,096 tokens? Use the decode columns of "Where does the GPU time go?" and halve the attention part.
