# Inference basics - What one generated token costs, and where the three numbers of a server come from

**Last Updated**: 2026-12-13
**Status**: theory, read in vLLM, experiment
**Commits**: `vllm` at `4cc0dd4cb9`

A language model does not write text. One call of the model turns a list of tokens into scores for the next token. Text needs a loop around the model, and an inference engine is that loop for many requests at the same time. Three numbers say how well the loop serves a user. They are the time to the first token (TTFT), the time per output token (TPOT), and the throughput. This note derives the three numbers from what one call of the model computes and reads.

The note has three parts. The theory follows one request through the loop, counts the weights of Qwen3.5-2B, and gives the work and the bytes of one call. The second part finds each step of the loop in vLLM and links to the engine notes that hold the details. The third part measures TTFT, TPOT, and the throughput on one vLLM server, compares them with the counts, and finds where each difference comes from. llama.cpp is not part of the note today. Each later topic of the study lowers one term of the cost that this note derives, and "Variants and trade-offs" has that map.

## Theory

### Why it exists

A decoder-only transformer maps `T` tokens to `T` rows of scores. Row `t` scores each token of the vocabulary as the token `t + 1`. So one call of the model gives at most one new token of a reply, and a reply of `N` tokens needs `N` calls. The code that makes these calls is the generation loop.

The baseline of this note is the plain loop for one request. Its first call computes the whole prompt. Each later call computes one token, because the model keeps a state of the earlier tokens between two calls. The [KV cache note](../../kv_cache/doc/kv_cache.md) derives that state. Without it, each call computes the whole sequence again.

This baseline works, and it wastes the device. A call for one token reads each weight of the language model one time. For Qwen3.5-2B that is 3.76 GB. An RTX 4090 moves at most 1,008 GB per second from its memory (a datasheet value, not measured here). So one request gets at most 268 tokens per second. During such a call, the arithmetic units of the GPU do about 1/82 of the work that they can do. "Cost" derives both numbers. Each technique of the study attacks one term of this cost.

### Mechanism

| Symbol | Meaning | Type, shape, or value for Qwen3.5-2B |
|---|---|---|
| `P`, `N` | tokens of the prompt, new tokens of the reply | integers |
| `T_new` | tokens that one call computes for one request | integer: `P` in prefill, 1 in decode |
| `B` | requests that one call serves | integer |
| `V` | size of the vocabulary | 248,320 |
| `d`, `d_ff` | width of the hidden state, inner width of the MLP | 2,048 and 6,144 |
| `L` | layers | 24: 6 with full attention, 18 with Gated DeltaNet |
| `ids` | token ids of one call | integer, `[T_new]` |
| `h` | hidden states | float, `[T_new, d]` |
| `E` | token table: one row per token of the vocabulary | float, `[V, d]` |
| `logits` | scores of the next token | float, `[1, V]` |
| `F_tok`, `F_head` | work to move one token through all layers, work of one row of logits | FLOP |
| `W_step` | bytes of the weights that one call reads | bytes |
| `S` | bytes of state that one decode step reads and writes for one request | bytes |
| `R`, `BW` | arithmetic rate and memory bandwidth of the device | FLOP per second, bytes per second |
| `t_mem`, `T*` | time to read `W_step` one time, token count at which the work takes as long as the read | seconds, tokens |
| `X` | throughput of the server | tokens per second |

**The loop.** A request goes through seven steps. Steps 4 to 6 repeat for each new token.

1. **Template.** A chat request is a list of messages. The chat template of the model turns it into one string with the role markers.
2. **Tokenize.** The tokenizer turns the string into `P` token ids.
3. **Prefill.** One call of the model computes all `P` tokens. Its last row of logits scores the first new token.
4. **Sample.** A rule selects one token id from the logits (e.g. the largest score at temperature 0).
5. **Stop check.** The loop ends when the new token is the end token of the model, or when the reply has `max_tokens` tokens.
6. **Decode.** One call of the model computes the new token alone, `T_new = 1`. Its logits score the next token.
7. **Detokenize.** The tokenizer turns each new id into text, and the server sends it.

```mermaid
flowchart LR
    msg["messages"] --> tmpl["1 template"] --> tok["2 tokenize"]
    tok -- "P ids" --> pre["3 prefill: T_new = P"]
    pre -- "logits [1, V]" --> smp["4 sample"]
    smp -- "1 id" --> stop{"5 stop?"}
    stop -- "no" --> dec["6 decode: T_new = 1"]
    dec -- "logits [1, V]" --> smp
    smp -- "1 id" --> detok["7 detokenize"] --> text["text"]
```

The example of this note is the request of the [vLLM architecture note](../../../engines/vllm/doc/architecture.md). It is the question "In one sentence, what is a KV cache in LLM inference?" to Qwen3.5-2B at temperature 0. The template adds 12 tokens to the 14 tokens of the question, so `P = 26`. The reply has `N = 43` tokens, and its last token is the end token `<|im_end|>`. The loop makes 1 prefill call and 42 decode calls: `N` calls for `N` tokens. The smallest loop of this repository is `generate` of the KV cache topic (`../../kv_cache/src/cached_decoder.py:81`). It makes one call for the prompt, then one call for each new token after the first.

**One call of the model.** The table follows the tokens of the example through one call. The shapes come from `config.json` of the model. Each row consumes the row above it.

| Operator | Weights | Prefill (`T_new = 26`) | Decode (`T_new = 1`) | Arithmetic |
|---|---|---|---|---|
| embed: `h = E[ids]` | `E [248320, 2048]` | `[26]` to `[26, 2048]` | `[1]` to `[1, 2048]` | copies `T_new` rows of `E`, no product |
| in each of 24 layers: norm, mixer, add to `h` | full attention: `[4096, 2048]`, `[512, 2048]` two times, `[2048, 2048]`. Gated DeltaNet: `[6144, 2048]`, `[2048, 2048]` two times, `[16, 2048]` two times | `[26, 2048]` to `[26, 2048]` | `[1, 2048]` to `[1, 2048]` | the mixer is the only operator that reads other positions, through the state |
| in each of 24 layers: norm, MLP, add to `h` | `W_gate`, `W_up` `[6144, 2048]`, `W_down` `[2048, 6144]` | `[26, 2048]` to `[26, 6144]` to `[26, 2048]` | `[1, 2048]` to `[1, 6144]` to `[1, 2048]` | `W_down (silu(W_gate x) * (W_up x))`, each row alone |
| norm after the last layer | `[2048]` | `[26, 2048]` | `[1, 2048]` | each row alone |
| select the last row | none | `[26, 2048]` to `[1, 2048]` | `[1, 2048]` | only the last position predicts a new token |
| unembed: `logits = h E^T` | the same `E` (`tie_word_embeddings`) | `[1, 2048]` to `[1, 248320]` | `[1, 2048]` to `[1, 248320]` | one score per token of the vocabulary |
| sample | none | `[1, 248320]` to 1 id | `[1, 248320]` to 1 id | the argmax at temperature 0 |

The mixer is the operator that makes a token depend on the tokens before it. Qwen3.5-2B has two kinds. A full-attention layer keeps a key and a value for each token, 12,288 bytes per token over its 6 layers ([KV cache note](../../kv_cache/doc/kv_cache.md)). A Gated DeltaNet layer keeps a state of fixed size, 1,085,440 bytes per request and layer. Its own topic is planned (`topics/attention/linear_attention/`). For this note, both are a set of matrices that each new token meets one time.

The weight file of the model holds 2,274,069,824 parameters. The formulas below use only the numbers of `config.json`, and they give the counts of the file exactly (`test_config_formulas_give_the_counts_of_the_weight_file`).

| Part | Parameters | Formula |
|---|---|---|
| token table `E` | 508,559,360 | `248320 x 2048` |
| MLP, 24 layers | 905,969,664 | `24 x 3 x 2048 x 6144` |
| full attention, 6 layers | 88,083,456 | `6 x (2048 x (4096 + 512 + 512) + 2048 x 2048 + 512)` |
| Gated DeltaNet, 18 layers | 379,112,256 | `18 x (2048 x (6144 + 2048 + 32) + 6144 x 4 + 2048 x 2048 + 160)` |
| norms | 100,352 | `(2 x 24 + 1) x 2048` |
| language model | 1,881,825,088 | the sum of the rows above |
| not read by a text request: vision encoder, multi-token prediction head | 331,416,576 and 60,828,160 | counted in the file |

The MLP has 48 % of the language model, and the token table has 27 %. The two mixers together have 25 %.

**Prefill and decode.** The model has one function for both. Only `T_new` differs. Each matrix `W` of the table is used as a product `y = x W^T`, where `x` has one row per token of the call. In decode, `x` is one row, and the product is a vector times a matrix (GEMV). In prefill, `x` has `P` rows, and the product is a matrix times a matrix (GEMM). The device reads `W` one time in both cases. So the work of a call grows with `T_new`, and the bytes that it reads do not. This one fact separates TTFT from TPOT.

### Cost

**Work.** A product does one multiplication and one addition for each weight and each row of `x`: 2 FLOP. The matrices of the 24 layers have 1,373,159,424 weights (`905,969,664 + 6 x 14,680,064 + 18 x 21,061,632`).

$$F_{tok} = 2 \times 1{,}373{,}159{,}424 = 2{,}746{,}318{,}848 \ \text{FLOP}, \qquad F_{head} = 2 \times 508{,}559{,}360 = 1{,}017{,}118{,}720 \ \text{FLOP}$$

$$F(T_{new}) = T_{new} \cdot F_{tok} + F_{head}$$

The formula counts the matrix products only. It leaves out the attention scores, the state update of the Gated DeltaNet layers, and the activation functions. The scores of a prefill add 0.9 % at 1,024 tokens and 7.3 % at 8,192 tokens (`attention_score_flops` in `../src/cost.py`).

**Bytes.** A call reads each weight of the language model one time, for any `T_new`. The embed operator reads only `T_new` rows of `E`, but the unembed operator reads all of `E`. The weights are `bfloat16`, 2 bytes each.

$$W_{step} = 2 \times 1{,}881{,}825{,}088 = 3{,}763{,}650{,}176 \ \text{bytes} = 3.76 \ \text{GB}$$

A decode call does `2,746,318,848 + 1,017,118,720 = 3,763,437,568` FLOP for these bytes. That is 1.000 FLOP per byte: 2 FLOP per weight, and 2 bytes per weight. A prefill call does about `0.73 x T_new + 0.27` FLOP per byte.

**Two floors.** A call cannot end before the device has read `W_step`, and it cannot end before the device has done `F`:

$$t \ge \max\left(\frac{W_{step}}{BW}, \frac{F}{R}\right)$$

The numbers of the RTX 4090 are datasheet values. They are estimates, not measurements of this machine: `BW` = 1,008 GB/s, and `R` = 82.6 TFLOPS in FP32 without the tensor cores. A tensor core is a unit of the GPU that only multiplies matrices, in formats such as `bfloat16`. So a `bfloat16` product can be faster than `R`, and the second floor is then too high. The experiment "Where does the time of a step go?" measures both values on this GPU: 955 GB/s and 157 TFLOPS.

| Quantity | Value | Arithmetic |
|---|---|---|
| `t_mem`, the read of `W_step` | 3.734 ms | `3,763,650,176 / 1,008e9` |
| largest rate of one request | 268 tokens per second | `1 / t_mem` |
| balance of the device | 81.9 FLOP per byte | `82.6e12 / 1,008e9` |
| share of `R` that a decode call uses at `t_mem` | 1 / 82 | 1.000 FLOP per byte against 81.9 |
| estimate for one more prompt token | 33.25 µs | `F_tok / R` |
| `T*`, where the work takes as long as the read | 112 tokens | `(t_mem - F_head / R) / (F_tok / R)` |

A call with fewer than `T*` tokens is bound by the read of the weights. Each of its tokens is almost free. A call with more tokens is bound by the work, and its time grows with each token.

**The three numbers.** They follow from the loop and from the time of a call:

$$\text{TTFT} = t_{wait} + t_{in} + t_{prefill}(P) + t_{out}, \qquad \text{TPOT} = t_{decode}$$

$$t_{request} = \text{TTFT} + (N - 1) \cdot \text{TPOT}, \qquad X = \frac{B}{t_{step}(B)}$$

`t_wait` is the time before the first call starts. `t_in` is the time of steps 1 and 2, and `t_out` is the time of steps 4, 5, and 7 for the first token. A step is one call of the model for `B` requests, and it gives one token to each of them. For the example, the floor of each of the 43 calls is `t_mem`, because 26 is less than `T*`. So the reply cannot take less than `43 x 3.734 = 160.6` ms.

The last formula shows why a server puts requests into one call. A step with `B` requests reads `W_step` one time and does `B x 3,763,437,568` FLOP. With the weights alone, its floor would stay `t_mem` up to 81 requests.

**The state of a request.** A step also moves bytes that belong to each request. Each of the 18 Gated DeltaNet layers reads its state and writes it back. The state has 1,085,440 bytes per request: the recurrent state `16 x 128 x 128` in `float32` (the config sets `mamba_ssm_dtype`), and the last 3 inputs of the convolution, `6144 x 3` in `bfloat16`. Each full-attention layer reads the keys and the values of the context, 12,288 bytes per token. For a context of `c` tokens:

$$S(c) = 2 \times 18 \times 1{,}085{,}440 + 12{,}288 \cdot c \ \text{bytes}, \qquad t_{step}(B) \ge \max\left(\frac{W_{step} + B \cdot S}{BW}, \frac{B \cdot F(1)}{R}\right)$$

For 32 tokens of context, `S` is 39,469,056 bytes, 1.0 % of `W_step`. So the state does not change the floor of one request. It changes the floor of a step with many requests: each request adds `S / BW` = 39.2 µs. The floor is 3.773 ms for 1 request and 8.746 ms for 128 requests. The read stays the larger floor up to about 580 requests. So the throughput can grow to 14,636 tokens per second at 128 requests, not to `128 x 268`. The state of a hybrid model is small, but each request of a step pays for it (`step_floor_s` in `../src/cost.py`).

### Variants and trade-offs

Each row names one term of the cost, the technique that lowers it, and its topic.

| Term | Technique | What it costs | Topic |
|---|---|---|---|
| a call computes the whole sequence again | the KV cache: a state per request, so `T_new = 1` in decode | memory that grows with each token | [`kv_cache`](../../kv_cache/doc/kv_cache.md) |
| the memory of that state | blocks, a shared prefix, a move to host memory | bookkeeping, and a transfer | `kv_cache/paged_attention`, `kv_cache/prefix_caching`, `kv_cache/kv_offload` |
| one read of `W_step` gives one token | batching: `B` requests in one step | each request waits for the others | `continuous_batching` |
| `W_step` | quantization: fewer bytes per weight | precision of the weights | `quantization` |
| `B x S`, the state of each request in a step | a state in fewer bytes: `bfloat16` in place of `float32`, a quantized KV cache | precision of the state | `quantization`, `attention/linear_attention` |
| `F / R`, the rate of the products | GEMM and GEMV kernels | none for the user | `gemm` |
| the mixer: its work and its read of the state | attention kernels, linear attention | a different model for linear attention | `attention` and its sub-topics |
| the fixed time of a call outside the two floors | CUDA graphs, fused operators | fixed shapes, compile time | `compilation` |
| `N` calls for `N` tokens | speculative decoding: more than one token per call | a draft that can be wrong | `speculative_decoding` |
| one device | parallelism over devices | the transfer between them | `parallelism` |

## Implementation in Inference Engines

### vLLM

Paths start at `engines/vllm/vllm/`. The request is the example of the theory. Each statement below has one of three sources. A `file:line` marks code that was read. "The run" marks an output of the probes of [Experiment](#experiment). An inferred statement says that it is inferred.

#### Architecture

The loop of the theory is not one function in vLLM. It is spread over all boxes of the [engine map](../../../engines/vllm/doc/architecture.md#architecture). The API server process holds the steps with text. The `EngineCore` process holds the steps with tensors.

```mermaid
flowchart LR
    subgraph api["API server process"]
        tmpl["1, 2: renderer"]
        detok["7: detokenizer"]
    end
    subgraph core["EngineCore process"]
        sched["3, 6: schedule: tokens of the step"]
        model["3, 6: one call of the model"]
        sample["4: sampler"]
        stop["5: stop check"]
    end
    tmpl -- "26 token ids" --> sched
    sched --> model --> sample --> stop
    stop -- "not finished" --> sched
    stop -- "new token id" --> detok
```

| Step of the theory | In vLLM | Code | Details |
|---|---|---|---|
| 1, 2: template, tokenize | the renderer of the API server | `vllm/renderers/online_renderer.py:250` | [architecture.md](../../../engines/vllm/doc/architecture.md#architecture), row 2 of the path |
| the loop | `run_busy_loop` of `EngineCore`: one turn is one step for all requests | `vllm/v1/engine/core.py:1860`, `:772` | [engine_core.md](../../../engines/vllm/doc/engine_core.md) |
| 3, 6: prefill or decode | `Scheduler.schedule` gives each request a count of tokens for the step | `vllm/v1/core/sched/scheduler.py:737` | [architecture.md](../../../engines/vllm/doc/architecture.md#scheduler-and-kv-cache-manager-vllmv1core) |
| 3, 6: one call of the model | `GPUModelRunner.execute_model` | `vllm/v1/worker/gpu/model_runner.py:1865`, `vllm/models/qwen3_5/nvidia/model.py:926` | [model_runner.md](../../../engines/vllm/doc/model_runner.md), and "One call of the model" below |
| 4: sample | `GPUModelRunner.sample_tokens` | `model_runner.py:2279`, `:1790` | [model_runner.md](../../../engines/vllm/doc/model_runner.md#from-the-hidden-states-to-one-token) |
| 5: stop check | `check_stop`, called from `Scheduler.update_from_output` | `vllm/v1/core/sched/utils.py:98`, `scheduler.py:3037` | below |
| 7: detokenize | the output processor of the API server | `vllm/v1/engine/detokenizer.py:142` | [architecture.md](../../../engines/vllm/doc/architecture.md#frontend-vllmrenderers-vllmv1engine) |
| TTFT, TPOT | `IterationStats` of the API server | `vllm/v1/metrics/stats.py:550`, `:584` | "The three numbers" below |

#### Structure

```
vllm/
├── renderers/online_renderer.py          # steps 1 and 2: the chat template and the tokenizer
├── v1/engine/core.py                     # the loop: run_busy_loop, step_with_batch_queue
├── v1/core/sched/scheduler.py            # steps 3 and 6: the tokens of each request in a step
├── v1/core/sched/utils.py                # step 5: check_stop
├── config/scheduler.py                   # max_num_batched_tokens: the tokens of one step
├── v1/worker/gpu/model_runner.py         # one call: execute_model, sample_tokens
├── models/qwen3_5/nvidia/model.py        # Qwen3_5Model: embed, 24 layers, norm. compute_logits
├── model_executor/models/qwen3_next.py   # Qwen3NextAttention: the full-attention mixer
├── model_executor/models/qwen3_moe.py    # Qwen3MoeMLP: the MLP
├── model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py   # QwenGatedDeltaNetAttention: the other mixer
├── third_party/flash_linear_attention/ops/fused_recurrent.py  # the decode kernel that loads and stores the Gated DeltaNet state
├── model_executor/layers/utils.py        # the product of a linear layer: torch.nn.functional.linear on this GPU
├── v1/worker/gpu/sample/sampler.py       # step 4: Sampler
├── v1/engine/detokenizer.py              # step 7
└── v1/metrics/stats.py, loggers.py       # TTFT and the time between two tokens, as histograms
```

#### The loop

The theory has one loop per request. vLLM has one loop for all requests. `run_busy_loop` (`v1/engine/core.py:1860`) calls the step function in each turn, and a step computes tokens for each running request. A request is one row of that step. The four calls of a step are `schedule`, `execute_model`, `sample_tokens`, and `update_from_output` ([engine_core.md](../../../engines/vllm/doc/engine_core.md)).

Steps 4 and 6 of the theory have no CPU between them. The sampled token stays on the GPU, and a kernel writes it into the input of the next step (`v1/worker/gpu/input_batch.py:458`, [model_runner.md](../../../engines/vllm/doc/model_runner.md#the-input-tensors)). The CPU gets the token later, for the stop check and for the text.

`check_stop` is step 5 (`v1/core/sched/utils.py:98`). It ends a request in three cases. The last token is the end token (`:105`), it is a stop token of the request (`:109`), or the reply has `max_tokens` tokens (`:116`). The experiments of this note set `ignore_eos`, so each reply has exactly `max_tokens` tokens.

#### One call of the model

The model runner makes the call in two parts. `execute_model` computes the hidden states, and `sample_tokens` computes the logits of the last row and the token. The probe wrapped these methods and ran the example without CUDA graphs. The table gives what it printed for the first two steps.

| Stage | Code, in `vllm/models/qwen3_5/nvidia/model.py` if no file is named | Step 1 | Step 2 |
|---|---|---|---|
| embed | `Qwen3_5Model.embed_input_ids`, `:554`, called from `v1/worker/gpu/model_states/default.py:148` | `[26]` `int32` to `[26, 2048]` `bfloat16` | `[1]` to `[1, 2048]` |
| the 24 layers | the loop in `Qwen3_5Model.forward`, `:610` to `:618` | `[26, 2048]` to `[26, 2048]` in each layer | `[1, 2048]` to `[1, 2048]` |
| layer 0: norm, Gated DeltaNet | `Qwen3_5DecoderLayer.forward`, `:435`, `:442` | `[26, 2048]` to `[26, 2048]` | `[1, 2048]` to `[1, 2048]` |
| layer 3: norm, full attention | `:435`, `:446` | `[26, 2048]` to `[26, 2048]` | `[1, 2048]` to `[1, 2048]` |
| each layer: norm, MLP | `:463`, `:468`, `model_executor/models/qwen3_moe.py:129` | `[26, 2048]` to `[26, 2048]` | `[1, 2048]` to `[1, 2048]` |
| norm after the last layer | `:639` | `[26, 2048]` | `[1, 2048]` |
| select the last row | `model_runner.py:1765` | `[26, 2048]` to `[1, 2048]` | `[1, 2048]` |
| unembed | `compute_logits`, `:794` | `[1, 2048]` to `[1, 248320]` | `[1, 2048]` to `[1, 248320]` |
| sample | `Sampler.__call__`, `v1/worker/gpu/sample/sampler.py:131` | token 32, the text "A" | token 81726, the text " KV" |

The shapes are the shapes of the theory. vLLM has no second model function for decode. The output head is the token table: `lm_head` is `embed_tokens` when the config ties them (`:711`, `:712`), and the probe printed that both names are one object.

vLLM holds the matrices in a different cut than the weight file. It stacks the matrices that read the same input, so one product takes the place of two or three. The run printed these shapes:

| In the weight file | In vLLM | Arithmetic |
|---|---|---|
| `q_proj [4096, 2048]`, `k_proj [512, 2048]`, `v_proj [512, 2048]` | `qkv_proj [5120, 2048]` (`model_executor/models/qwen3_next.py:331`) | `4096 + 512 + 512` |
| `gate_proj [6144, 2048]`, `up_proj [6144, 2048]` | `gate_up_proj [12288, 2048]` (`qwen3_moe.py:105`) | `2 x 6144` |
| `in_proj_qkv [6144, 2048]`, `in_proj_z [2048, 2048]` | `in_proj_qkvz [8192, 2048]` | `6144 + 2048` |
| `in_proj_a [16, 2048]`, `in_proj_b [16, 2048]` | `in_proj_ba [32, 2048]` | `2 x 16` |

The parameters of the language model have 3,763,650,752 bytes in vLLM (the run). That is `W_step` plus 576 bytes. The whole model has 4,426,483,904 bytes, and the other 662,833,152 bytes are the vision encoder. vLLM does not load the multi-token prediction head (`:692`).

The probe ran with `enforce_eager`. With the default settings, a decode step replays one CUDA graph and makes none of these Python calls ([model_runner.md](../../../engines/vllm/doc/model_runner.md#the-forward-pass)).

Two choices inside these stages set the time of a decode step. Both are read in the code, not traced in the server:

- **The products are cuBLAS calls.** A linear layer of vLLM calls `torch.nn.functional.linear` on CUDA (`model_executor/layers/utils.py:708`). vLLM has its own kernels for products with few rows, but only for the compute capabilities 10.0, 10.3, and 12.1 (`model_executor/kernels/linear/cute_dsl/skinny_gemm_plans.py:482`). The RTX 4090 has 8.9. So cuBLAS selects the kernel for each product, by its shape and its count of rows.
- **The Gated DeltaNet state is read and written in each step.** A decode step without a prefill takes the packed path (`model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py:1999`). That path calls `fused_recurrent_gated_delta_rule_packed_decode` (`:2692`). The kernel loads the state of each request (`third_party/flash_linear_attention/ops/fused_recurrent.py:308`), updates it, and stores it back (`:341`). vLLM takes the `float32` of the state from the config (`model_executor/models/config.py:1559`).

#### Prefill and decode in one step

The scheduler has no prefill phase and no decode phase (the comment at `scheduler.py:737`). It gives each request a count of tokens, and the model runner computes them in one call. Two limits change the picture of the theory:

- **A step has a token budget.** `max_num_batched_tokens` is 2,048 by default (`vllm/config/scheduler.py:40`). The startup log of the run has `enable_chunked_prefill=True`. So a prompt of 8,192 tokens needs 4 steps. This is inferred from the budget. The client of the experiment does not see the steps.
- **The size of the step selects how the call runs.** A decode step replays one full graph. A step with a prefill of up to 512 tokens runs a graph in pieces. A larger step runs plain PyTorch calls ([model_runner.md](../../../engines/vllm/doc/model_runner.md#the-batch-of-one-step), where the last case is read and not run).

#### The three numbers

vLLM counts TTFT and TPOT itself, in the API server. `IterationStats.update_from_output` runs for each output of the engine (`v1/metrics/stats.py:534`). For the first output of a request, it takes the time since the request arrived as the time to the first token (`:550`). For each later output, it takes the time since the output before it (`:584`). The server publishes both as histograms at `/metrics`: `vllm:time_to_first_token_seconds` (`v1/metrics/loggers.py:945`) and `vllm:inter_token_latency_seconds` (`:955`). The experiment compares them with the clock of the client.

### Ideal against real

| The theory says | vLLM does | Consequence |
|---|---|---|
| One loop per request: one prefill call, then `N - 1` decode calls. | One loop for all requests. A step computes tokens for each running request. | The TPOT of a request is the time of a step with all its neighbours: 4.59 ms alone, and 11.47 ms with 127 others. |
| A reply of `N` tokens needs `N` calls: 43 for the example. | The example made 44 calls. The next step is on the GPU before the CPU sees the stop token ([engine_core.md](../../../engines/vllm/doc/engine_core.md#the-step-function)). | One call per request is lost. A reply that ends at `max_tokens` loses none: the probe made 4 calls for 4 tokens. |
| A decode step has the floor `t_mem` = 3.734 ms at 1,008 GB/s. | A decode step for one request takes 4.58 ms, 1.23 times `t_mem`. | The GPU reads at 955 GB/s, and the GEMV kernels of cuBLAS read the weights at 900 GB/s: 4.18 ms. The state takes 0.04 ms. The other 0.37 ms are the other kernels of the step, not split. |
| The step floor grows by `S / BW` = 39 µs for each request. | The step grows by 0.42 ms from 1 to 2 requests, then by about 50 µs for each request. | With 2 rows, cuBLAS changes from a GEMV kernel to a GEMM kernel that reads at 803 GB/s: 0.51 ms more. The state at 955 GB/s gives 42 µs per request. Both together give each step within 4.3 %. |
| `R` is 82.6 TFLOPS, so one more prompt token costs 33.25 µs. | One more prompt token costs 19.7 to 25.5 µs above 512 tokens. | The `bfloat16` products run on the tensor cores at 157 TFLOPS. The matrices of a prompt take 15.7 to 17.4 µs per token, and the other kernels about 4 µs. With the measured roofs, `T*` is 225 tokens. The GEMM topic studies the kernels. |
| The prompt is one call. | A step computes at most 2,048 tokens. | The TTFT of a long prompt is a sum of steps, about 51 ms for each 2,048 tokens. The other requests of the server share these steps. That is a subject of the scheduling topic. |
| `t_prefill` of a short prompt is `t_mem`, 3.73 ms. | The TTFT of a prompt of 16 tokens is 8.43 ms. | At least 4.7 ms of a short TTFT is not the read of the weights. The trace of the [architecture note](../../../engines/vllm/doc/architecture.md#trace-of-one-chat-request) has the parts: the frontend, and a first step that runs a graph in pieces. |
| The matrices are those of the weight file. | Stacked matrices: `qkv_proj`, `gate_up_proj`, `in_proj_qkvz`. | The bytes and the FLOP are the same. The count of products is lower. A study of the kernels must use the names of vLLM. |
| A decode call reads `W_step` and `S`, and `S` grows by 12,288 bytes per token of context. | TPOT grows from 4.58 ms to 4.80 ms when the context grows to 8,192 tokens. | The keys and the values explain 0.10 ms of the 0.22 ms. The attention topic must explain the other 0.12 ms. |
| Step 7 is a part of the loop. | The detokenizer runs in the other process, at the same time as the next step. | The detokenizer does not hold the next step. The client sees one chunk per step: 64 chunks for 64 tokens in the sweep. |

## Experiment

### Setup

| Code | Claim that it checks | Command, from the repository root |
|---|---|---|
| `../src/cost.py` | the formulas of "Cost": the parameters from the config, `F_tok`, `F_head`, `W_step`, the two floors, `T*` | `uv run python -m topics.inference_basics.src.cost` |
| `../src/census.py` | the parameters and the bytes of each part, from the header of the weight file | `uv run python -m topics.inference_basics.src.census` |
| `../src/latency.py` | TTFT, TPOT, and the tokens per second of a running server, through its HTTP API | below |
| `../src/compare.py` | the measured times next to the floors. With `--roofs`, the split of each time into matrices, state, and the rest | below |
| `../src/roofs.py` | the bandwidth and the product rate of the GPU, the matrix products of one call, and the cuBLAS kernel of each | below |
| `../test/` | 22 tests. They check the formulas against the weight file and hand counts, and the state against the bytes that vLLM holds. They also check the matrices of `roofs.py`, the header reader, and the times of a stream. | `uv run pytest topics/inference_basics` |
| `../../../engines/vllm/src/probe_decoder_step.py` | the stages of one model call in vLLM, with their shapes | below |
| `../../../engines/vllm/src/metrics_delta.py` | what the latency histograms of vLLM counted between two reads of `/metrics` | below |

The environment of all runs:

| Item | Value |
|---|---|
| Date of the runs | 2026-12-13 |
| Machine | AMD Ryzen 9 9950X (16 cores), 2 x NVIDIA GeForce RTX 4090 |
| Our code | the root environment: Python 3.12.13, torch 2.15.0+cu132. The client runs on the same machine as the server. |
| vLLM | `v0.35.0` at `4cc0dd4cb9`, torch 2.14.0+cu130, GPU 1 (`CUDA_VISIBLE_DEVICES=1`), no other process on it |
| Model | `Qwen/Qwen3.5-2B` at revision `15852e8c16360a2fea060d615a32b45270f8a8fc`, `bfloat16` |
| Server | `vllm serve Qwen/Qwen3.5-2B --revision <revision> --port 8000`, default flags, one start for all sweeps |
| Requests | `/v1/completions` as a stream, `temperature` 0, `ignore_eos` true. A prompt is a list of common English words in a random order, and each word is one token. |
| Raw output | `videos/inference_basics/artifacts/` next to this note, written by `capture.sh` of that directory. Git ignores it, so the values are in this note. |

The sweeps are experiments of a note, not a baseline. They have one server start, few repeats, and no profile record. Read each time as the median of the stated count of requests.

### Which weights does one call read?

**Purpose.** "Cost" needs `W_step` and `F_tok`. The formulas use `config.json`. Do they give the tensors of the weight file?

**Command.**

```bash
uv run python -m topics.inference_basics.src.census
```

**Outcome.** The file has 632 tensors with 2,274,069,824 parameters and 4,548,144,832 bytes (raw: `census.txt`). The count of each of the five parts of the language model equals its formula. The table of "Mechanism" holds the counts.

| Quantity | Value |
|---|---|
| language model in the file | 3,763,655,360 bytes |
| `W_step`, 2 bytes for each parameter | 3,763,650,176 bytes. The file has 5,184 bytes more, because 2,592 parameters of the Gated DeltaNet layers are `float32`. |
| `F_tok`, `F_head` | 2,746,318,848 and 1,017,118,720 FLOP |
| `t_mem` at 1,008 GB/s | 3.734 ms, at most 268 tokens per second for one request |
| estimate for one more prompt token at 82.6 TFLOPS | 33.25 µs |
| `T*` | 111.9 tokens |

### Does vLLM run the stages of the theory?

**Purpose.** The table "One call of the model" of the theory gives the shape of each stage for 26 tokens and for 1 token. The vLLM part names the code of each stage. Do these methods run, in this order, with these shapes?

**Command.** The probe starts the engine in its own process with `enforce_eager`, so each stage is a Python call. It wraps 9 methods from outside and changes no vLLM code. It prints the stages of the first two steps, for layer 0 (Gated DeltaNet) and layer 3 (full attention).

```bash
CUDA_VISIBLE_DEVICES=1 VLLM_ENABLE_V1_MULTIPROCESSING=0 engines/vllm/env/.venv/bin/python \
  engines/vllm/src/probe_decoder_step.py 2>&1 | grep PROBE
```

**Outcome.** Raw: `probe_decoder_step.log`. Some lines of step 1 and of step 2:

```
PROBE step 1 model Qwen3_5Model.embed_input_ids: [26] int32 -> [26, 2048] bfloat16
PROBE step 1 model.layers.0.linear_attn QwenGatedDeltaNetAttention.forward_cuda: [26, 2048] bfloat16 -> [26, 2048] bfloat16
PROBE step 1 model.layers.3.self_attn Qwen3NextAttention.forward: [26, 2048] bfloat16 -> [26, 2048] bfloat16
PROBE step 1 model.layers.3.mlp Qwen3MoeMLP.forward: [26, 2048] bfloat16 -> [26, 2048] bfloat16
PROBE step 1 model Qwen3_5ForCausalLMBase.compute_logits: [1, 2048] bfloat16 -> [1, 248320] bfloat16
PROBE step 1 sampler Sampler.__call__: [1, 248320] bfloat16 -> token ids [[32]]
PROBE step 2 model Qwen3_5Model.embed_input_ids: [1] int32 -> [1, 2048] bfloat16
PROBE step 2 model Qwen3_5ForCausalLMBase.compute_logits: [1, 2048] bfloat16 -> [1, 248320] bfloat16
PROBE step 2 sampler Sampler.__call__: [1, 248320] bfloat16 -> token ids [[81726]]
PROBE model calls 4
PROBE prompt tokens 26, new token ids [32, 81726, 6297, 303]
```

Each stage of the theory ran, with its shape. The request had `max_tokens` 4 and made 4 model calls: one for 26 tokens and three for 1 token. The logits have 1 row in step 1, not 26. The tables of "One call of the model" hold the other lines.

### How does TTFT grow with the prompt length?

**Purpose.** The theory predicts a flat part and then a line. TTFT must not grow up to about `T*` = 112 tokens, because the read of the weights is the floor there. Above `T*`, each prompt token must add a constant time. The estimate from the FP32 rate is 33.25 µs. A lower value means that the rate of a `bfloat16` product is higher than that estimate.

**Command.** Start the server of "Setup". The sweep sends one request at a time. For each length it sends 2 warm-up requests and then 5 requests, each with 64 new tokens.

```bash
uv run python -m topics.inference_basics.src.latency prompt \
  --lengths 16 64 128 256 512 1024 2048 4096 8192 --new-tokens 64 --out archive/inference_basics/prompt.json
uv run python -m topics.inference_basics.src.compare --prompt archive/inference_basics/prompt.json
```

Each prompt of the sweep is different from all others. A first sweep used the same word order for each length, so a long prompt started with the shorter one. vLLM then took a part of the long prompt from its prefix cache and did not compute it. The run shows the size of the error. A prompt of 4,096 tokens whose first 2,048 tokens the server had seen got a TTFT of 62.10 ms, not 99.68 ms. The counter `vllm:prompt_tokens_cached_total` rose by 1,728 tokens, 3 blocks of 576 (raw: `prefix_pitfall.txt`). Read that counter before and after a sweep. It must not move. In the sweep below it rose by 0 for 114,352 prompt tokens (raw: `metrics_prompt_sweep.txt`).

**Outcome.** Raw: `prompt.txt`, `prompt.json`, `compare.txt`. Each `P` in the table is the prompt token count of the server.

| `P` | TTFT, median of 5 (ms) | Range (ms) | Estimate `max(t_mem, F / R)` (ms) | Added time per added token (µs) | Rate that this gives (TFLOPS) |
|---|---|---|---|---|---|
| 16 | 8.43 | 8.28 to 8.71 | 3.73 | | |
| 64 | 8.68 | 8.58 to 8.92 | 3.73 | 5.09 | |
| 128 | 8.93 | 8.83 to 9.25 | 4.27 | 3.89 | |
| 256 | 10.79 | 10.75 to 11.16 | 8.52 | 14.56 | 189 |
| 512 | 15.39 | 15.25 to 16.02 | 17.04 | 17.97 | 153 |
| 1,024 | 25.47 | 25.44 to 26.00 | 34.06 | 19.69 | 139 |
| 2,048 | 47.53 | 47.21 to 47.84 | 68.11 | 21.54 | 127 |
| 4,096 | 99.68 | 99.50 to 100.05 | 136.20 | 25.46 | 108 |
| 8,192 | 200.57 | 200.40 to 200.72 | 272.38 | 24.63 | 112 |

Four results follow.

- **The flat part exists.** From 16 to 128 tokens, 112 more tokens add 0.50 ms. Then the time grows. The bend is between 128 and 256 tokens, near the predicted `T*` of 112.
- **The line exists, and it is lower than the estimate.** Above 512 tokens, one more token adds 19.7 to 25.5 µs, not 33.25 µs. From 512 tokens on, the whole TTFT is below the estimate of the model call alone. So the FP32 rate of the datasheet is not a floor here. The slopes give a rate of 108 to 139 TFLOPS for the matrix work. The experiment "Where does the time of a step go?" finds the reason.
- **A step of 2,048 tokens costs about 51 ms.** The TTFT grows by 52.15 ms from 2,048 to 4,096 tokens. It grows by 100.89 ms from 4,096 to 8,192 tokens. With the budget of 2,048 tokens per step, these are 1 and 2 more steps. The count of steps is inferred. The sweep does not show the square term of the attention scores. The slope does not grow from 4,096 to 8,192 tokens.
- **The fixed part is 8.4 ms.** A prompt of 16 tokens needs 8.43 ms, and `t_mem` is 3.73 ms of it at most. The server of the trial run gave 9.67 ms for the same prompt length. The engine note saw the same spread between two server starts, and its cause is not measured.

### How close is TPOT to the read of the weights?

**Purpose.** The theory says that a decode call cannot be faster than `t_mem` = 3.734 ms, and that it does only 1 FLOP per byte. So TPOT must be above 3.734 ms, and it must not depend on the prompt length. The state of the attention layers adds a small read: 12,288 bytes per token of the context.

**Command.** The sweep of the experiment above. TPOT is the time from the first text to the last text of a stream, divided by the 63 tokens after the first one.

**Outcome.** Raw: `prompt.txt`, `compare.txt`.

| `P` | TPOT, median of 5 (ms) | TPOT / `t_mem` |
|---|---|---|
| 16 to 1,024 | 4.58 | 1.23 |
| 2,048 | 4.60 | 1.23 |
| 4,096 | 4.72 | 1.26 |
| 8,192 | 4.80 | 1.29 |

The prediction holds. TPOT is 4.58 ms for each prompt up to 1,024 tokens, and the range of the 5 requests is below 0.01 ms. That is 218 tokens per second, against the limit of 268. In 4.58 ms the server reads `W_step` at 823 GB/s, 82 % of the datasheet bandwidth. So a decode step of this model is bound by the memory of the GPU. A faster arithmetic unit cannot make it more than 23 % faster. Fewer bytes per weight can.

TPOT grows by 0.22 ms from 16 to 8,192 prompt tokens. The keys and the values of 8,192 tokens have `8,192 x 12,288 = 101` MB, and their read takes 0.10 ms at the datasheet bandwidth. The other 0.12 ms is not explained. The experiment "Where does the time of a step go?" splits the 0.85 ms between `t_mem` and TPOT.

### Does a step with `B` requests cost `B` times one step?

**Purpose.** The theory says no. A step reads `W_step` one time for all its requests. Only the state of each request adds to the read: 39.9 µs per request at the mean context of this sweep, 96 tokens. So the time of a step must grow slowly, and the tokens per second must grow almost with `B`.

**Command.** The server of "Setup". For each `B`, the client starts `B` requests at the same moment, each with a different prompt of 32 tokens and 128 new tokens. It sends 1 warm-up batch and then 3 batches. The time of a step is the median TPOT of the requests of a batch, and the throughput is `B` divided by that time.

```bash
uv run python -m topics.inference_basics.src.latency batch \
  --batches 1 2 4 8 16 32 64 128 --words 32 --new-tokens 128 --warm-up 1 --repeats 3 --out archive/inference_basics/batch.json
uv run python -m topics.inference_basics.src.compare --batch archive/inference_basics/batch.json
```

**Outcome.** Raw: `batch.txt`, `batch.json`, `compare.txt`. Each request got 128 chunks for its 128 tokens, so one chunk is one step.

| `B` | Step, median of 3 (ms) | Floor with the state (ms) | Step / step of `B = 1` | Tokens per second | Against `B = 1` | Added time per added request (µs) | TTFT, median (ms) |
|---|---|---|---|---|---|---|---|
| 1 | 4.59 | 3.77 | 1.00 | 218 | 1.0 | | 9.24 |
| 2 | 5.01 | 3.81 | 1.09 | 399 | 1.8 | 423.7 | 15.43 |
| 4 | 5.14 | 3.89 | 1.12 | 778 | 3.6 | 63.8 | 16.59 |
| 8 | 5.35 | 4.05 | 1.16 | 1,496 | 6.9 | 51.4 | 18.92 |
| 16 | 5.78 | 4.37 | 1.26 | 2,767 | 12.7 | 54.4 | 25.86 |
| 32 | 6.53 | 5.01 | 1.42 | 4,897 | 22.5 | 47.1 | 41.07 |
| 64 | 8.07 | 6.29 | 1.76 | 7,927 | 36.4 | 48.1 | 61.45 |
| 128 | 11.47 | 8.85 | 2.50 | 11,162 | 51.2 | 53.0 | 121.14 |

Three results follow.

- **A step with 128 requests costs 2.5 steps, not 128.** The throughput grows from 218 to 11,162 tokens per second, 51 times. This is the reason for batching, on the numbers of this machine.
- **The step grows as the state predicts, with one jump.** Above 8 requests, each request adds 47 to 54 µs. The floor predicts 39.9 µs. With the weights alone, the step would be flat up to 81 requests. But the step from 1 to 2 requests adds 0.42 ms. The state does not explain that jump. The experiment "Where does the time of a step go?" finds both causes.
- **Each request pays for the others.** With 128 requests, the TPOT of each one is 11.47 ms, not 4.59 ms. The median TTFT is 121 ms, not 9 ms, and it has a range of 45.9 to 152.5 ms. The 128 prompts have 4,096 tokens together, more than the budget of one step.

The measurement of throughput and latency under load, with a record, is a task of the scheduling topic.

### Where does the time of a step go?

**Purpose.** Three results of the server differ from the floors. One more prompt token costs less than the FP32 estimate. TPOT is 1.23 times `t_mem`. The step jumps by 0.42 ms from 1 to 2 requests. Are these errors of the theory, or of the numbers that it uses? The experiment measures the two roofs of the GPU. It times all matrix products of one call in the cut of vLLM, and it names the kernel of each product. Then it splits each time of the server into the matrices, the state, and the rest.

**Command.** No server runs. `roofs.py` times the replays of a CUDA graph of plain torch products. The weights are random, with the real shapes: 115 matrices and 3,762,552,832 bytes, much more than the cache of the GPU. The second command runs the same script with the Python of the vLLM environment, so cuBLAS is the library of the server. `compare.py` reads the sweeps of the experiments above.

```bash
CUDA_VISIBLE_DEVICES=1 uv run python -m topics.inference_basics.src.roofs --out archive/inference_basics/roofs.json
CUDA_VISIBLE_DEVICES=1 engines/vllm/env/.venv/bin/python -m topics.inference_basics.src.roofs \
  --out archive/inference_basics/roofs_vllm_torch.json
uv run python -m topics.inference_basics.src.compare --prompt archive/inference_basics/prompt.json \
  --batch archive/inference_basics/batch.json --roofs archive/inference_basics/roofs_vllm_torch.json
```

The profiler that names the kernels prints lines that start with `USDT`. They are not errors.

**Outcome.** Raw: `roofs.txt`, `roofs_vllm_torch.txt`, `compare_roofs.txt`. The two environments give the same roofs within 0.2 %, and the same kernels. The tables give the values of the vLLM environment (torch 2.14.0+cu130).

| Quantity | Datasheet | Measured |
|---|---|---|
| bandwidth | 1,008 GB/s | 955 GB/s for a sum (a read), 920 GB/s for a copy (a read and a write) |
| rate of a `bfloat16` product | 82.6 TFLOPS is FP32 without the tensor cores | 157.0 TFLOPS for `[2048, 2048] x [12288, 2048]^T` |
| `t_mem` | 3.734 ms | 3.939 ms |
| `T*` | 112 tokens | 225 tokens |

All matrix products of one call (median of 20 replays):

| Rows `B` of a decode step | Matrices (ms) | Read rate of the weights (GB/s) | Kernel |
|---|---|---|---|
| 1 | 4.176 | 901 | `internal::gemvx::kernel` (cuBLAS GEMV) |
| 2 | 4.686 | 803 | `cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_128x2_tn` (a GEMM on the tensor cores) |
| 4 | 4.697 | 801 | |
| 8 | 4.719 | 797 | |
| 16 | 4.748 | 792 | |
| 32 | 4.633 | 812 | |
| 64 | 4.731 | 795 | |
| 128 | 5.232 | 719 | |

| Rows `P` of a prefill, 1 row of logits | Matrices (ms) | Rate (TFLOPS) | Added time per added token (µs) | TTFT of the server (ms) | TTFT minus matrices (ms) |
|---|---|---|---|---|---|
| 16 | 4.710 | 9.5 | | 8.43 | 3.72 |
| 128 | 5.048 | 69.8 | 3.02 | 8.93 | 3.88 |
| 256 | 6.125 | 114.9 | 8.41 | 10.79 | 4.67 |
| 512 | 10.118 | 139.0 | 15.60 | 15.39 | 5.27 |
| 1,024 | 18.180 | 154.7 | 15.75 | 25.47 | 7.29 |
| 2,048 | 35.927 | 156.5 | 17.33 | 47.53 | 11.61 |

The split of the decode steps of the server. `S` is 40,255,488 bytes at the mean context of the batch sweep, 96 tokens, so the state takes 42.1 µs per request. The rest is fitted at `B = 1` and then held fixed:

| `B` | Step of the server (ms) | Matrices (ms) | State `B x S / 955 GB/s` (ms) | Rest (ms) | Sum (ms) | Step / sum |
|---|---|---|---|---|---|---|
| 1 | 4.59 | 4.176 | 0.042 | 0.372 | 4.59 | 1.000 |
| 2 | 5.01 | 4.686 | 0.084 | 0.372 | 5.14 | 0.975 |
| 8 | 5.35 | 4.719 | 0.337 | 0.372 | 5.43 | 0.985 |
| 32 | 6.53 | 4.633 | 1.348 | 0.372 | 6.35 | 1.029 |
| 128 | 11.47 | 5.232 | 5.393 | 0.372 | 11.00 | 1.043 |

Four results follow.

- **One more prompt token: the tensor cores.** The GPU computes `bfloat16` products at 157 TFLOPS, not at 82.6. So the estimate used the wrong roof, and the formula was right. Above 512 tokens, the matrices of a prompt add 15.6 to 17.3 µs per token. The TTFT adds 19.7 to 21.5 µs. The TTFT minus the matrices grows from 3.72 ms to 11.61 ms. That is a fixed part of about 3.7 ms, and about 3.9 µs for each token. The fixed part holds the frontend and the first step of the [trace](../../../engines/vllm/doc/architecture.md#trace-of-one-chat-request). The part per token is probably the attention, the Gated DeltaNet prefill, and the norms. This is inferred, because no kernel of them was timed.
- **TPOT: the real bandwidth and the GEMV kernels.** The GPU reads at 955 GB/s. So a read of the weights takes 3.94 ms, not 3.73 ms. The GEMV kernels of cuBLAS read at 901 GB/s, so the matrices of a decode step take 4.176 ms. The state adds 0.042 ms. That leaves 0.366 ms of the 4.583 ms for the other kernels. They are the norms, the convolution, the mixers apart from their state, the sampler over 248,320 scores, and the gaps between kernels. This rest is not split.
- **The jump from 1 to 2 requests: a change of kernel.** With 1 row of input, cuBLAS runs a GEMV kernel for each matrix. With 2 rows, it runs a GEMM kernel on the tensor cores, and that kernel reads the weights at 803 GB/s. So the matrices take 0.51 ms more, and the server step takes 0.42 ms more. From 2 to 64 rows, the matrices stay near 4.7 ms. The name of the kernel has tiles of 16 rows. That the tile keeps the time flat up to 16 rows and more is inferred.
- **The slope: the state of each request.** Add the matrices, the state at 955 GB/s, and a fixed rest. The sum gives each step of the server within 4.3 %. At 128 requests, the state takes 5.39 ms, more than the matrices with 5.23 ms. So a step of a large batch moves more bytes of state than bytes of weights.

None of the three differences is an error of the measurement. The first two come from the datasheet values, and the third comes from the library. The weights alone do not explain the slope of the batch sweep: the state term of "Cost" does. Three parts stay open. They are the rest of 0.37 ms, the 3.9 µs per prompt token outside the matrices, and 0.12 ms of the growth of TPOT. A profile of the server kernels can split them. That is a task of the GEMM topic and of the compilation topic.

### Does vLLM count the same TTFT and TPOT?

**Purpose.** "The three numbers" names the two histograms of vLLM. Their means must agree with the clock of the client, and the three times must fit `t_request = TTFT + (N - 1) x TPOT`.

**Command.** The server of "Setup". The client sends 7 requests of 1,024 prompt tokens and 64 new tokens, one at a time, with no warm-up.

```bash
curl -s http://127.0.0.1:8000/metrics > archive/inference_basics/metrics_before.txt
uv run python -m topics.inference_basics.src.latency prompt --lengths 1024 --new-tokens 64 \
  --warm-up 0 --repeats 7 --seed 100 --out archive/inference_basics/counted.json
curl -s http://127.0.0.1:8000/metrics > archive/inference_basics/metrics_after.txt
python3 engines/vllm/src/metrics_delta.py archive/inference_basics/metrics_before.txt archive/inference_basics/metrics_after.txt
```

**Outcome.** Raw: `counted.txt`, `metrics_counted.txt`.

| Quantity | Client, mean of 7 | vLLM histogram | Count in the histogram |
|---|---|---|---|
| TTFT | 25.692 ms | `time_to_first_token_seconds`: 25.265 ms | 7 |
| TPOT | 4.583 ms | `inter_token_latency_seconds`: 4.585 ms | 441 = `7 x 63` |
| whole request | 314.398 ms | `e2e_request_latency_seconds`: 313.956 ms | 7 |
| wait in the queue | | `request_queue_time_seconds`: 0.005 ms | 7 |
| prefill | | `request_prefill_time_seconds`: 23.379 ms | 7 |

Both clocks agree. The time between two tokens differs by 0.002 ms. The TTFT of the client is 0.43 ms longer. vLLM measures from the arrival time that it stores for the request (`stats.py:550`). The clock of the client starts before the client sends the HTTP request. Which part of the path the 0.43 ms covers was not read. The formula holds for both: `25.265 + 63 x 4.585 = 314.1` ms against 313.956 ms, and `25.692 + 63 x 4.583 = 314.4` ms against 314.398 ms. With one request on the server, `t_wait` is 0.005 ms.

### Check yourself

Write each answer first. Then run the command.

1. A reply has 100 tokens. How many calls of the model does the loop make, and how many of them are decode calls? Check with `probe_decoder_step.py --max-tokens 100` and its line `PROBE model calls`.
2. The recurrent state of Qwen3.5-2B is `float32`. With `bfloat16`, how many bytes of state does one request add to a decode step? What is then the floor of a step with 128 requests? Check with `cost.TextConfig(bytes_per_state_number=2)`, `cost.decode_state_bytes`, and `cost.step_floor_s`.
3. The weights of Qwen3.5-2B have 1 byte each in place of 2. What is the new limit of tokens per second for one request? Which number of this note does not change? Check with `cost.TextConfig(bytes_per_weight=1)`.
4. A prompt has 3,000 tokens. Estimate its TTFT from the table of the prompt sweep, then measure it with `latency prompt --lengths 3000`.
5. You send the same prompt of 2,048 tokens two times. What is the TTFT of the second request, and which counter of `/metrics` shows the reason? Check with `latency prompt --lengths 2048 --warm-up 0 --repeats 1`, run two times with the same `--seed`, and `metrics_delta.py`.
