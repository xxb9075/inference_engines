# vLLM model runner - How one scheduler output becomes one token per request

**Last Updated**: 2026-12-13
**Commit**: `vllm` at `4cc0dd4cb9` (`v0.35.0`)

The model runner is the code between the scheduler and the GPU. The scheduler says which requests run in a step and how many tokens each one gets. The model runner turns this list into tensors, runs the model one time for all requests, and samples one token per request. It is called Model Runner V2 in the code and in the design document (`docs/design/model_runner_v2.md`).

The runner has one design rule that explains most of its code: the CPU never waits for the GPU inside a step. Each stage only puts work on the GPU queue and returns. This is what lets the engine loop prepare step N+1 while the GPU computes step N ([engine_core.md](engine_core.md), The step function). This note follows the request of the [architecture note](architecture.md) through each stage of its first two steps. Step 1 computes the 26 prompt tokens, and step 2 computes one token. The attention layers and the KV cache tensors are in the [KV cache note](../../../topics/kv_cache/doc/kv_cache.md). Paths of vLLM code start at `engines/vllm/vllm/`.

## Architecture

The model runner is the last box of the request path in [architecture.md](architecture.md) (Core Modules, Model runner). The engine calls it two times per step. `execute_model` builds the inputs and starts the forward pass. `sample_tokens` starts the sampling and returns an object that will hold the tokens.

```mermaid
flowchart TB
    SO([SchedulerOutput]) --> EM
    subgraph EM[execute_model]
        direction LR
        A[update the<br/>request table] --> B[gather_batch_req_state<br/>order and rows] --> C[dispatch<br/>select the graph] --> D[prepare_inputs<br/>prepare_attn] --> E[forward pass]
    end
    EM -->|ExecuteModelState<br/>hidden states| ST
    subgraph ST[sample_tokens]
        direction LR
        F[logits of the<br/>last positions] --> G[Sampler] --> H[AsyncOutput<br/>copy to host] --> I[postprocess_sampled<br/>update the request table]
    end
    ST -->|future| MO([ModelRunnerOutput])
    I -.->|last_sampled_tokens| D
```

The note uses these symbols. The values are from the run.

| Symbol | Meaning | Value |
|---|---|---|
| `N` | rows of the request table, `max_num_reqs` | 256 |
| `L` | longest sequence of the model, `max_model_len` | 262144 |
| `R` | requests in one step | 1, later 2 |
| `T` | tokens in one step, over all requests | 26 in step 1, then 1 |
| `T_pad` | `T` after the padding to the size of a graph | 32 in step 1, then 1 |
| `H` | hidden size of the model | 2048 |
| `V` | vocabulary size | 248320 |

| Side | Object | In step 1 of the run |
|---|---|---|
| input | `SchedulerOutput`: the new requests with their token ids and block ids, and `num_scheduled_tokens` per request | one new request with 26 tokens and 4 block ids |
| between the two calls | `ExecuteModelState` (`model_runner.py:2640`): the input batch and the hidden states `[T_pad, H]` | `[32, 2048]` in `bfloat16`, on the GPU |
| output | `ModelRunnerOutput`: `req_ids` and `sampled_token_ids` `[R, 1]` | `[[32]]`, the token of the text "A" |

The runner is a separate module because it is the only code that knows tensors. The scheduler counts tokens and blocks as integers and never reads a tensor.

## Structure

```
engines/vllm/vllm/
├── docs/design/model_runner_v2.md   # the design document: persistent state, async-first, no CPU and GPU sync
└── vllm/v1/worker/gpu/
    ├── model_runner.py      # GPUModelRunner (:209): execute_model (:1865), sample_tokens (:2279)
    ├── states.py            # RequestState (:9): the request table
    ├── buffer_utils.py      # UvaBuffer (:39), UvaBackedTensor (:146), StagedWriteTensor (:169)
    ├── input_batch.py       # InputBuffers (:23), InputBatch (:43), and the Triton kernels that fill them
    ├── cudagraph_utils.py   # BatchExecutionDescriptor (:75), dispatch (:553), run_fullgraph (:599), run_pw_graph (:625)
    ├── dp_utils.py          # dispatch_cg_and_sync_dp (:232)
    ├── async_utils.py       # AsyncOutput (:117): the copy of the result to host memory
    ├── model_states/interface.py   # compute_sample_logits (:272)
    └── sample/
        ├── sampler.py       # Sampler (:42)
        ├── states.py        # SamplingStates: temperature, top_k, top_p, seed, one row per request
        └── gumbel.py        # gumbel_sample (:393): the sampling kernel

engines/vllm/src/
├── probe_model_runner.py    # starts the server with wraps around 14 methods of the runner, and prints tensor values on request
├── probe_gumbel.py          # calls the sampling kernel on a 4-token vocabulary and compares it with softmax
├── probe_loop_client.py     # sends the requests of one scenario: single, two, abort, seed
└── loop_summary.py          # reads an event file and prints the tables of this note
```

## The request table

The runner keeps the state of each request in a table with a fixed size, `RequestState` (`states.py:9`). A request gets one row when it comes and keeps it until it ends. The design document gives the reason (`docs/design/model_runner_v2.md`, MRV2's Solution). The tensors of one step are then a gather from the table. No code must build them from Python lists at each step. The table has `N = 256` rows here, because `max_num_reqs` is `max_num_seqs` of the scheduler config (`model_runner.py:249`). The design document names 1024 as the default on most platforms.

| Column | Defined | Shape and type | Memory | Holds |
|---|---|---|---|---|
| `all_token_ids` | `states.py:37` | `[N, L]` = `[256, 262144]`, `int32` | host, read by the GPU | the prompt and the output tokens of each request |
| `total_len` | `:55` | `[N]`, `int32` | GPU | the count of tokens in the row |
| `num_computed_tokens` | `:61` | `[N]`, `int32` | GPU | how many tokens have their keys and values in the KV cache |
| `last_sampled_tokens` | `:68` | `[N, 1]`, `int64` | GPU | the last output token of each request |
| `temperature`, `top_k`, `top_p`, `seeds` | `sample/states.py:41` | `[N]` each | host, read by the GPU | the sampling parameters of each request |

`all_token_ids` has `256 × 262144 × 4 = 268435456` bytes, which is 256 MiB. The comment at `states.py:32` says that this tensor can take several GB, so it is not in GPU memory by default. It is a `UvaBuffer` (`buffer_utils.py:39`): pinned host memory that the GPU reads through a second view of the same pages. UVA is unified virtual addressing, one address space for host and GPU memory. A write on the CPU side needs no copy, and a GPU kernel reads only the few rows that it needs.

`execute_model` updates the table first (`model_runner.py:1880` to `:1883`):

1. `finish_requests` (`:1286`) gives the rows of the finished requests back, in the sorted order of their ids.
2. `add_requests` (`:1315`) gives each new request a row. `RequestState.add_request` takes the row from a stack, `free_indices.pop()` (`states.py:100`), and stages the writes of the prompt tokens. It also writes the sampling parameters into the same row of the sampler state (`sample/states.py:41`).
3. `update_requests` (`:1376`) adds the new KV block ids of the running requests.

A request is "new" only in its first step. After that the scheduler sends only its id and its token count, and the token ids stay in the table. In the run, the request got row 156, and 255 rows stayed free. The row is not 0, because the startup of vLLM runs 256 warm-up requests. The stack has the order in which their rows came back.

## The batch of one step

`gather_batch_req_state` (`model_runner.py:1412`) turns the dict of the scheduler into arrays with one fixed order. `sort_batch_req_ids` (`:2672`) puts the decode requests first and the prefill requests last. A decode request is one that gets one token in the step, and a prefill request still has prompt tokens to compute. The function also makes two values. `idx_mapping` gives the table row of each batch position. `uniform_token_count` is 1 when each request of the step gets exactly one token.

`dispatch_cg_and_sync_dp` (`model_runner.py:1933`, `dp_utils.py:232`) then selects how the forward pass runs. A CUDA graph is a recorded list of GPU kernel calls with fixed tensor shapes. A replay starts all its kernels with one call, without Python between them. vLLM records the graphs at startup. So `dispatch` (`cudagraph_utils.py:553`) must find a recorded graph that fits the batch, and the batch gets padding to the size of that graph. The answer is a `BatchExecutionDescriptor` (`cudagraph_utils.py:75`).

| Batch | Graph mode | Key of the graph | In the run |
|---|---|---|---|
| each request gets 1 token | `FULL`: one graph for the whole model | (`num_tokens`, `num_reqs`), 35 graphs: 1, 2, 4, 8, 16, 24, ... 256 requests | 1 token and 1 request, no padding |
| other (a prefill, or a prefill with decodes) | `PIECEWISE`: a graph in pieces, keyed by the token count | `num_tokens`, 51 sizes: 1, 2, 4, 8, 16, 24, ... 256, 272, ... 512 | 26 tokens, padded to 32 |
| no graph fits | `NONE`: plain PyTorch calls | | not seen. A prompt of more than 512 tokens takes this branch (read in `dispatch`, not run). |

The 35 graphs and the 51 sizes are from the run. The probe printed the keys of the graph manager, and the server log has the list `cudagraph_capture_sizes`. The startup log says "Graph capturing finished in 2 secs, took 0.56 GiB" (`model_runner.py:1248`). The piecewise mode of this build uses a "breakable" graph (`cudagraph_utils.py:625`, log line "Breakable CUDA graph enabled"). This note does not read that file.

## The input tensors

`prepare_inputs` (`model_runner.py:1494`) fills buffers that have a fixed size, `InputBuffers` (`input_batch.py:23`), and returns slices of them as an `InputBatch` (`:43`). The buffers have the largest size that a step can have: `input_ids` and `positions` have 2048 entries (`max_num_batched_tokens`), and `seq_lens` has `N = 256`. The graphs read these buffers at fixed addresses, so the runner must write into them and cannot make new tensors.

One row of the table per tensor, for the two steps of the run:

| Tensor | Made by | Shape and type | Step 1 (26 prompt tokens) | Step 2 (1 token) |
|---|---|---|---|---|
| `idx_mapping` | `gather_batch_req_state` | `[R]` | `[156]` | `[156]` |
| `query_start_loc` | a cumulative sum on the CPU, `model_runner.py:1571` | `[R + 1]`, `int32` | `[0, 26]` | `[0, 1]` |
| `input_ids` | `prepare_prefill_inputs` (`input_batch.py:329`), `combine_sampled_and_draft_tokens` (`:475`) | `[T_pad]`, `int32` | `[248045, 846, 198, 623, … 271, 248069, 271]`, then 6 pad entries | `[32]` |
| `positions` | `prepare_pos_seq_lens` (`:393`) | `[T_pad]`, `int64` | `[0, 1, … 25]` | `[26]` |
| `seq_lens` | `prepare_pos_seq_lens` | `[R]`, `int32` | `[26]` | `[27]` |
| `logits_indices` | `combine_sampled_and_draft_tokens` | `[R]` | `[25]` | `[0]` |

`query_start_loc` gives the first token of each request in the flat token axis. The batch has no padding between requests: all tokens of the step are one sequence along `T`, and request `r` owns the entries from `query_start_loc[r]` to `query_start_loc[r + 1]`. `logits_indices` is the position of the last token of each request, the only one whose hidden state the sampler needs.

The three functions are Triton kernels, small GPU programs with one instance per request. Each one reads its row through `idx_mapping`:

- **Prompt tokens.** `_prepare_prefill_inputs_kernel` (`input_batch.py:280`) copies `query_len` tokens from `all_token_ids[row]`, from offset `num_computed_tokens[row]`, into `input_ids` (`:310`, `:311`). It does nothing for a request that has no prompt token left (`:298`).
- **Positions.** `_prepare_pos_seq_lens_kernel` (`:357`) writes `num_computed_tokens[row] + i` for token `i` of the request (`:390`), and `seq_len = num_computed_tokens[row] + query_len` (`:384`).
- **The decode token.** `_combine_sampled_and_draft_tokens_kernel` (`:415`) writes `last_sampled_tokens[row]` into `input_ids` (`:458`, `:459`).

The last kernel closes the loop of the generation on the GPU. The token that step 1 sampled is the input of step 2, and it goes from one GPU tensor to another. The CPU does not need its value to build step 2. In the run, `input_ids` of step 2 was `[32]`. The engine received the same token 32 from step 1 only during step 2: the event `AsyncOutput.get_output` came after `prepare_inputs` of step 2.

`prepare_attn` (`model_runner.py:1701`) then makes the two tensors that tell the attention layers where the KV cache of each request is. They are one block table per KV cache group, `[R, 456]`, and the slot mappings `[4, T_pad]`. In step 1 the slots of group 0 were 576 to 601: block 1 times 576 slots per block, plus the positions 0 to 25. In step 2 the slot was 602. The [KV cache note](../../../topics/kv_cache/doc/kv_cache.md) explains both tensors.

## The forward pass

`execute_model` has three branches for the forward pass:

| Mode | Code | Call | In the run |
|---|---|---|---|
| `FULL` | `model_runner.py:2180` | `run_fullgraph(batch_desc)` replays the recorded graph (`cudagraph_utils.py:612`) | each decode step |
| `PIECEWISE` | `:2214` | `run_pw_graph(self.model, model_inputs)` | step 1, and the step in which a second request starts |
| `NONE` | `:2219` | `self.model(**model_inputs)` | not seen |

The `FULL` call has no tensor argument. The comment at `model_runner.py:2174` says why: the inputs are already in the buffers that the graph reads. The call returned after 0.009 ms in the run (median of the decode steps). The GPU had not computed anything by then. The replay only puts the kernels of the model on the GPU queue.

The result is the hidden state of each token of the step, `[T_pad, H]`. `execute_model` stores it with the input batch in `self.execute_model_state` (`model_runner.py:2249`) and returns `None`.

## From the hidden states to one token

`sample_tokens` (`model_runner.py:2279`) takes the stored state and calls `self.sample` (`:2330`, defined `:1739`). The shapes of the run:

| Operation | Code | Input | Output | Why |
|---|---|---|---|---|
| select the last position of each request | `hidden_states[logits_indices]`, `:1765` | `[T_pad, H]` = `[32, 2048]` | `[R, H]` = `[1, 2048]` | only the last token of a request predicts a new token |
| project to the vocabulary | `compute_sample_logits`, `:1766` | `[1, 2048]` | `[R, V]` = `[1, 248320]`, `bfloat16` | one score (logit) per token of the vocabulary |
| sample | `self.sampler`, `:1790` | `[1, 248320]` | `[R, 1]` = `[[32]]`, `int64` | one token id per request |

The order of the first two rows matters. The projection to the vocabulary is the largest matrix product outside the layers, `H × V = 2048 × 248320`. In step 1 the runner computes it for 1 row and not for 26.

`Sampler.__call__` (`sample/sampler.py:131`) applies the parameters of each request. `apply_sampling_params` (`:223`) runs the logits processors, divides by the temperature, and applies `min_p`. `_sample_random` (`:325`) applies `top_k` and `top_p` and then calls `gumbel_sample` (`:347`, `sample/gumbel.py:393`). One kernel serves both the greedy and the random requests of a batch:

$$\text{token} = \arg\max_{i} \left( \frac{\ell_i}{\tau} + g_i \right), \qquad g_i = -\log(-\log u_i)$$

| Symbol | Meaning |
|---|---|
| $\ell_i$ | the logit of token $i$, after the logits processors |
| $\tau$ | the temperature of the request |
| $u_i$ | a number between 0 and 1 that is uniform and different for each token $i$ |
| $g_i$ | the Gumbel noise of token $i$ |

This is the Gumbel-max method. The argmax of the logits plus Gumbel noise selects token $i$ with the probability $\mathrm{softmax}(\ell / \tau)_i$. So the kernel samples from the softmax and never computes it. With temperature 0 the kernel adds no noise (`gumbel.py:198`) and returns the plain argmax (`:212`). In step 1 of the run the three largest logits were 24.875 (token 32), 24.25 (token 79852), and 22.5 (token 623). The kernel returned 32.

The noise is not from a random generator with a state. $u_i$ is a hash of three numbers (`murmur3_uniform32`, `gumbel.py:120`, called at `:205`). They are the seed of the request, the position of the token in the sequence, and the token id $i$. A request with no seed gets a random one when it gets its row (`sample/states.py:57`). The consequence is that a reply depends only on its own request. The same seed gives the same reply, in each batch and after each other request (see the experiment).

## The result and the table update

The sampled tokens are on the GPU, and the engine needs them as Python integers. `sample_tokens` does this with no wait:

1. It makes the `ModelRunnerOutput` with the request ids and no tokens yet (`model_runner.py:2362`).
2. It makes an `AsyncOutput` (`:2377`). The constructor starts the copy of the tokens to host memory on a second CUDA stream (`async_utils.py:149` to `:192`). The copy stream first waits for the main stream (`:150`), and the constructor records an event behind the copy (`:192`). A CUDA stream is one queue of GPU work. With two streams, the copy does not block the kernels of the next step.
3. `postprocess_sampled` (`:2419`, defined `:1821`) updates the request table with the kernel `_post_update_kernel` (`input_batch.py:566`). The kernel writes the new token to `last_sampled_tokens[row]` (`:603`), appends it to `all_token_ids[row]` (`:609`), adds 1 to `total_len[row]` (`:604`), and adds the count of computed tokens to `num_computed_tokens[row]` (`:633`).

`sample_tokens` returns the `AsyncOutput`. The engine later calls `get_output` (`async_utils.py:194`), which blocks in `copy_event.synchronize()` (`:196`) until the copy is done. In the run, the table row of the request changed in step 1 as follows:

| Column of row 156 | Before `postprocess_sampled` | After |
|---|---|---|
| `num_computed_tokens` | 0 | 26 |
| `last_sampled_tokens` | 198 (left by the request that had the row before) | 32 |
| `total_len` | 26 | 27 |
| last 3 entries of `all_token_ids` | 271, 248069, 271 | 248069, 271, 32 |

## Experiment

The environment is the one of [engine_core.md](engine_core.md) (Experiment): GPU 1, vLLM `v0.35.0` at `4cc0dd4cb9`, `Qwen/Qwen3.5-2B` at revision `15852e8c16360a2fea060d615a32b45270f8a8fc`, default server flags, 2026-12-13. The raw output of each run is in `engines/vllm/doc/videos/engine_loop/artifacts/`. Git ignores that directory, so the values are in this note.

`src/probe_model_runner.py` wraps 14 methods of the runner and the function `dispatch_cg_and_sync_dp`, and then starts the normal CLI. It changes no vLLM code. With `PROBE_TENSORS=1` it also reads tensor values. A read of a GPU tensor waits for the GPU, so that mode destroys the timing. The values and the times come from two runs.

### Which tensors does each stage make for the request?

**Purpose.** The sections from "The request table" to "The result and the table update" give shapes and values for the first two steps. This run is their source. It also checks the graph mode of each step, which the KV cache note had only inferred for the decode steps.

**Command.**

```bash
mkdir -p archive/engine_loop
CUDA_VISIBLE_DEVICES=1 PROBE_TENSORS=1 PROBE_OUT=archive/engine_loop/runner.jsonl engines/vllm/env/.venv/bin/python \
  engines/vllm/src/probe_model_runner.py serve Qwen/Qwen3.5-2B \
  --revision 15852e8c16360a2fea060d615a32b45270f8a8fc --port 8000
```

When `curl http://127.0.0.1:8000/health` returns status 200, run the scenarios in a second terminal. Then stop the server with Ctrl-C, and make the summary.

```bash
export PROBE_OUT=archive/engine_loop/runner.jsonl
python3 engines/vllm/src/probe_loop_client.py single
python3 engines/vllm/src/probe_loop_client.py two --no-warm-up
python3 engines/vllm/src/probe_loop_client.py seed --no-warm-up
python3 engines/vllm/src/loop_summary.py runner archive/engine_loop/runner.jsonl > archive/engine_loop/runner_summary.md
```

**Outcome.** The values of the scenario `single` are in the tables of the sections above (raw: `runner.jsonl`, `runner_summary.md`). The request had 44 steps with a forward pass: step 1 was `PIECEWISE` and the 43 other steps were `FULL`. So a decode step of this model replays one full graph. This is now observed.

### Where does the time of one step go?

**Purpose.** The design rule says that no stage waits for the GPU. If this holds, each stage is short on the CPU, and the whole GPU time shows in `get_output`.

**Command.** The server command of the first experiment without `PROBE_TENSORS=1` and with `PROBE_OUT=archive/engine_loop/runner_time.jsonl`. Then the scenario `single` and the summary with the same file.

**Outcome.** Times in ms, with the probe in the server (raw: `runner_time.jsonl`, `runner_time_summary.md`):

| Stage | Step 1 (26 tokens, `PIECEWISE`) | Decode step, median of 43 (`FULL`) |
|---|---|---|
| `execute_model`, whole call | 6.671 | 0.539 |
| of which `prepare_inputs` | 0.229 | 0.132 |
| of which `prepare_attn` | 0.049 | 0.031 |
| of which the forward call | 4.705 (`run_pw_graph`) | 0.009 (`run_fullgraph`) |
| `sample_tokens`, whole call | 0.413 | 0.255 |
| of which `sample` | 0.259 | 0.149 |
| of which `postprocess_sampled` | 0.061 | 0.045 |
| `AsyncOutput.get_output` | no call in this step | 3.648 |

In a decode step, the two calls of the runner take 0.8 ms together, and the wait in `get_output` takes 3.6 ms. The rule holds for the `FULL` mode. The piecewise call of step 1 took 4.7 ms on the CPU. We did not measure how much of this is a wait for the GPU and how much is Python between the pieces of the graph. In the run with `PROBE_TENSORS=1`, the median of `sample` was 4.593 ms in place of 0.149 ms. The read of the logits by the probe waited for the forward pass. One read of a GPU tensor on the CPU is enough to move the whole wait into a stage.

### What changes in the tensors when a second request joins?

**Purpose.** The section "The batch of one step" says that the order is decode first, and that a step with a prefill request takes the `PIECEWISE` mode. The scenario `two` starts request B 60 ms after request A.

**Command.** The scenario `two` of the first experiment.

**Outcome.** (raw: `runner_summary.md`, part "two")

| Steps | Order | Tokens per request | `idx_mapping` | `query_start_loc` | `T` to `T_pad` | Mode | `logits_indices` |
|---|---|---|---|---|---|---|---|
| 1 | A | 26 | `[156]` | `[0, 26]` | 26 to 32 | `PIECEWISE` | `[25]` |
| 2 to 10 | A | 1 | `[156]` | `[0, 1]` | 1 to 1 | `FULL` | `[0]` |
| 11 | A, B | 1, 26 | `[156, 246]` | `[0, 1, 27]` | 27 to 32 | `PIECEWISE` | `[0, 26]` |
| 12 to 44 | A, B | 1, 1 | `[156, 246]` | `[0, 1, 2]` | 2 to 2 | `FULL` | `[0, 1]` |
| 45 to 74 | B | 1 | `[246]` | `[0, 1]` | 1 to 1 | `FULL` | `[0]` |

In step 11, the decode token of A is entry 0 of the token axis and the 26 prompt tokens of B are the entries 1 to 26. The step is one forward pass of 27 tokens, with 5 pad entries. A lost one `FULL` step to the `PIECEWISE` mode because B started. When A ended, its row 156 went back to the stack, and B kept row 246 at batch position 0. The rows of the table do not move. Only `idx_mapping` changes.

### Does the same seed give the same reply?

**Purpose.** The section "From the hidden states to one token" says that the noise depends only on the seed, the position, and the token id.

**Command.** The scenario `seed` of the first experiment. It sends the question three times with `temperature` 0.8 and `max_tokens` 24: with seed 7, with seed 7 again, and with seed 8.

**Outcome.** (raw: `runner_summary.md`, part "seed")

| Request | First 8 sampled tokens | Text |
|---|---|---|
| seed 7 | 32, 81726, 6297, 303, 436, 10673, 42903, 369 | "A KV cache in LLM inference is a dedicated memory buffer that …" |
| seed 7, second time | 32, 81726, 6297, 303, 436, 10673, 42903, 369 | the same text |
| seed 8 | 79852, 6297, 369, 264, 8476, 795, 5759, 421 | "KV cache is a dynamic data structure that …" |

The three requests had the same logits in step 1 (largest: tokens 32, 79852, 623). Seed 8 selected token 79852, the second largest. The two requests with seed 7 agree in all 24 tokens. The test `test_same_seed_repeats_a_sampled_reply` in `test/test_openai_server.py` checks this on a running server.

### Does the sampling kernel draw from the softmax?

**Purpose.** The Gumbel-max identity says that the share of each token in many draws is `softmax(logits / temperature)`. `src/probe_gumbel.py` calls `gumbel_sample` of vLLM directly, with a vocabulary of 4 tokens, the logits `[2, 1, 0, -1]`, temperature 0.8, and 200000 positions of one request.

**Command.**

```bash
CUDA_VISIBLE_DEVICES=1 engines/vllm/env/.venv/bin/python engines/vllm/src/probe_gumbel.py
```

**Outcome.** (raw: `probe_gumbel.log`)

| Token | `softmax(logits / 0.8)` | Share of 200000 draws | Difference |
|---|---|---|---|
| 0 | 0.7183 | 0.7190 | +0.0006 |
| 1 | 0.2058 | 0.2056 | -0.0002 |
| 2 | 0.0590 | 0.0585 | -0.0004 |
| 3 | 0.0169 | 0.0169 | -0.0000 |

The largest standard error of a share is 0.0010 (`sqrt(p (1 - p) / n)`), so each difference is inside one standard error. A second call with seed 7 gave the same 200000 tokens. Seed 8 agreed with seed 7 at 56.0 % of the positions, which is what two independent draws give (`0.7183² + 0.2058² + 0.0590² + 0.0169² = 0.562`). Temperature 0 gave token 0 at each position.

## Takeaways

- **The state lives on the GPU, and the CPU holds counts.** The token ids of a running request are never sent again. The scheduler works with `num_computed_tokens` and the row count. A study of preemption must check the one case where the state comes back. The design document says that the runner adds a preempted request again as a new one.
- **The generation loop is closed on the GPU.** `last_sampled_tokens` feeds the next `input_ids` with no CPU step. This is the fact that makes the batch queue of [engine_core.md](engine_core.md) possible. A feature that needs the token on the CPU before the next step (e.g. structured output with a grammar) must break this loop. `step_with_batch_queue` has a deferred path for it (`core.py:831`) that this note does not read.
- **Two graph modes, and the mode is a property of the batch.** One prefill request moves the whole step to `PIECEWISE`, for all requests in it. Under load with many new requests, the share of `FULL` steps can be low. The baseline measurement must record the graph mode per step (`--cudagraph-metrics` is the flag to try).
- **The first step is CPU-bound in this run.** `run_pw_graph` took 4.7 ms on the CPU for 26 tokens. The split between a wait and Python work is open. It decides the time to the first token, so the profile of the prefill path must answer it.
- **Sampling is a pure function of the request.** The seed, the position, and the token id are the only inputs of the noise. So the same request gives the same reply in any batch. The logits themselves can still differ between two batch sizes by rounding. We did not test that.
- **Compare in llama.cpp.** `llama_decode` takes a batch that the caller builds at each call, and the sampler chain runs on the CPU. The note `decode.md` must show where the token ids live between two calls and what the CPU waits for.
