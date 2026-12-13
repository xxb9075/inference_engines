# KV cache - What a decoder stores between two tokens, and what one token costs

**Last Updated**: 2026-12-13
**Status**: theory, read in vLLM, experiment
**Commits**: `vllm` at `4cc0dd4cb9`

A decoder writes one token at a time, and each new token depends on all tokens before it. The simplest loop gives the whole sequence to the model again for each new token. It then computes the first token as many times as the reply has tokens. A KV cache removes this repeat. The model keeps, for each layer, the key and the value of each token that it computed. A new token then goes through the layers alone and reads the stored rows.

This note has three parts. The theory shows why the stored rows stay valid and what one step computes in prefill and in decode. It also gives the memory of one token with MHA, GQA, and MQA. The second part reads where vLLM holds the keys and the values of one request to Qwen3.5-2B. The third part runs a small decoder of our own with and without the cache, and it checks the size formula against vLLM. The management of that memory (blocks, prefix caching) and llama.cpp are not part of the note today.

## Theory

### Why it exists

A decoder-only transformer maps a sequence of `T` tokens to `T` rows of logits. Row `t` is the prediction of token `t + 1`. To generate text, a loop takes the last row, selects a token, adds it to the sequence, and calls the model again.

The baseline calls the model on the whole sequence each time. With a prompt of `P` tokens and `N` new tokens, step `i` computes `P + i` tokens (`i` from 0 to `N - 1`). Count one token pass for each token that goes through the layer stack in one call:

$$\text{passes}_{\text{baseline}} = \sum_{i=0}^{N-1} (P + i) = N P + \frac{N (N - 1)}{2}$$

The work grows with the square of `N`. Each layer also computes a square matrix of attention scores, so the count of scores grows with the cube of `N`.

| Prompt `P`, new tokens `N` | Token passes of the baseline | Token passes that are necessary (`P + N - 1`) | Ratio |
|---|---|---|---|
| 5, 3 | `5 + 6 + 7 = 18` | 7 | 2.6 |
| 32, 32 | 1,520 | 63 | 24 |
| 32, 512 | 147,200 | 543 | 271 |

The repeat is waste, because it computes the same numbers again. A decoder has a causal mask: position `t` reads only the positions 0 to `t`. So the output of a position does not change when a later token arrives. The test `test_a_new_token_does_not_change_the_old_positions` checks this on our baseline: the logits of 5 tokens are the first 5 rows of the logits of 6 tokens.

### Mechanism

A first idea is to give only the new token to the model. That fails, because the attention of the new token reads the old positions. In the example, the last prompt token with no old position selects token 4, and the baseline selects token 5. The logits differ by up to 6.05 (`test_a_token_that_reads_no_old_position_gives_other_logits`). So the model must keep something of the old positions. The cache follows from one question: what does a new token need from them?

| Symbol | Meaning | Type, shape |
|---|---|---|
| `P`, `N` | tokens of the prompt, new tokens | integers |
| `T` | positions that the cache holds before a call | integer |
| `T_new` | tokens of one call | integer |
| `L` | layers | integer |
| `H`, `H_kv` | query heads, key-value heads. `H_kv` divides `H`. | integers |
| `G` | query heads that share one key-value head, `H / H_kv` | integer |
| `d`, `d_h` | width of the hidden state, width of one head (`d / H`) | integers |
| `V` | size of the vocabulary | integer |
| `b` | bytes of one number | integer |
| `x` | input rows of one layer | float, `[T_new, d]` |
| `q` | queries of the tokens of the call | float, `[H, T_new, d_h]` |
| `k`, `v` | keys and values of the tokens of the call | float, `[H_kv, T_new, d_h]` |
| `K_l`, `V_l` | the cache of layer `l`: keys and values of all positions | float, `[H_kv, T, d_h]` |

In one layer, the attention output of position `t` for one query head is a weighted sum of values:

$$o_t = \sum_{j \le t} a_{tj}\, v_j, \qquad a_{tj} = \operatorname{softmax}_j\!\left(\frac{q_t \cdot k_j}{\sqrt{d_h}}\right)$$

`q_t` is a projection of the input row `x_t` of the layer. `k_j` and `v_j` are projections of the input row `x_j`. The sum runs along the positions `j`, and the mask stops it at `t`. Two facts follow.

1. **The rows of an old position are final.** The input row of the first layer at position `j` is the embedding of token `j`. The output of a layer at position `j` reads only the positions 0 to `j`. So the input row of each layer at position `j` depends only on the tokens 0 to `j`, and `k_j` and `v_j` of each layer never change.
2. **A new position needs only `k_j` and `v_j` of the old positions.** The formula for `o_t` contains no `q_j` and no hidden state of position `j`. A query is used one time, by its own position. That is why the cache holds keys and values and no queries.

So the model stores `K_l` and `V_l` for each layer `l`. A call with `T_new` new tokens then does the same three things in each layer:

1. It projects the new rows to `q`, `k`, and `v`.
2. It writes `k` and `v` into the cache at the positions `T` to `T + T_new - 1`.
3. It computes the scores of the `T_new` queries against all `T + T_new` keys of the cache, with the mask.

This one operation has two names. **Prefill** is the call with the whole prompt: `T = 0` and `T_new = P`. **Decode** is a call with one token: `T_new = 1`. The model has no other difference between the two. The test `test_prefill_in_pieces_fills_the_same_cache` gives the prompt in three calls (2, 2, and 1 tokens) and gets the same cache and the same logits.

```mermaid
flowchart LR
    prompt["prompt, P tokens"] --> prefill["prefill: T_new = P"]
    prefill -- "writes P rows per layer" --> cache[("K_l, V_l for each layer")]
    prefill -- "last row of logits" --> pick["select a token"]
    pick -- "1 token" --> decode["decode: T_new = 1"]
    decode -- "writes 1 row per layer" --> cache
    cache -- "all T + 1 rows" --> decode
    decode -- "1 row of logits" --> pick
```

The example of this note is our small decoder (`../src/decoder.py`) with `L = 2`, `H = 4`, `H_kv = 2`, `d = 8`, `d_h = 2`, `V = 16`, and `float64`. The prompt is `[3, 1, 4, 1, 5]`, and the loop generates 3 tokens. The table follows one layer in prefill and in the first decode step. Each row consumes the row above it.

| Operator | Prefill (`T = 0`, `T_new = 5`) | First decode step (`T = 5`, `T_new = 1`) | Arithmetic |
|---|---|---|---|
| embed the tokens of the call | `[5]` to `x [5, 8]` | `[1]` to `x [1, 8]` | `T_new` rows of width `d` |
| project to queries | `q [4, 5, 2]` | `q [4, 1, 2]` | `H x d_h = 4 x 2 = 8` numbers per token |
| project to keys and values | `k`, `v` `[2, 5, 2]` | `k`, `v` `[2, 1, 2]` | `H_kv x d_h = 2 x 2 = 4` numbers per token, each |
| write into the cache, along the position axis | `K_l`, `V_l` hold `[2, 5, 2]` | `K_l`, `V_l` hold `[2, 6, 2]` | `T + T_new` positions |
| repeat each key-value head `G = 2` times, along the head axis | `[4, 5, 2]` | `[4, 6, 2]` | `H_kv x G = H` |
| scores: each query against each key | `[4, 5, 5]` | `[4, 1, 6]` | `H x T_new x (T + T_new)` |
| softmax along the keys, then the weighted sum of the values | `[4, 5, 2]` to `[5, 8]` | `[4, 1, 2]` to `[1, 8]` | contracts the key axis |
| output projection, residual, MLP, residual | `[5, 8]` | `[1, 8]` | the MLP works on each row alone |
| unembed, after the last layer | logits `[5, 16]` | logits `[1, 16]` | the loop uses only the last row |

The run of the example gives the tokens `[3, 1, 4, 1, 5, 5, 4, 4]`. The cache holds 5 positions after prefill, then 6, then 7. It never holds the last new token. That token is the output of the last step, and no later step needs its key. A generation of `P + N` tokens fills `P + N - 1` positions.

### Cost

**Compute.** With the cache, each token goes through the layers one time, except the last new token:

$$\text{passes}_{\text{cache}} = P + N - 1$$

The cache does not make a decode step free of the history. The one query of a step still reads all keys of the cache. So a step at position `t` computes `t + 1` scores for each layer and query head. The counts of the scores are:

$$\text{scores}_{\text{baseline}} = L H \sum_{i=0}^{N-1} (P + i)^2, \qquad \text{scores}_{\text{cache}} = L H \left( P^2 + \sum_{i=1}^{N-1} (P + i) \right)$$

For the example, the baseline computes `2 x 4 x (25 + 36 + 49) = 880` scores, and the variant with the cache computes `2 x 4 x (25 + 6 + 7) = 304`. The counters of our code give the same values (`test_work_counts_match_the_hand_count`).

**Memory.** The cache of one token is one key and one value, in each layer and in each key-value head:

$$M_{\text{token}} = 2 \cdot L \cdot H_{kv} \cdot d_h \cdot b$$

| Factor | Source |
|---|---|
| 2 | a key and a value |
| `L` | each layer has its own projections, so each layer has its own rows |
| `H_kv` | the key-value heads. The query heads do not count. |
| `d_h` | the numbers of one head |
| `b` | the bytes of one number |

For the example, `M_token = 2 x 2 x 2 x 2 x 8 = 128` bytes. The 7 positions of the run then need `7 x 128 = 896` bytes, and the tensors of the run hold 896 bytes (`test_cache_size_matches_the_formula`).

The cache of one sequence grows by `M_token` for each token, and each sequence has its own cache. So the memory of a server limits the product of two numbers: the count of sequences and their length. For a pool of `M_pool` bytes and sequences of `T` tokens, at most `M_pool / (M_token x T)` sequences fit.

The cache trades memory for compute. For a model shape with `L = 24`, `H = 8`, `d_h = 256`, and 2 bytes per number, MHA needs `2 x 24 x 8 x 256 x 2 = 196,608` bytes per token. A sequence of 262,144 tokens then needs 48 GiB.

### Variants and trade-offs

The first three rows change `H_kv`. They are the reason for two symbols, `H` and `H_kv`.

| Variant | What it changes | What it costs | Numbers for `L = 24`, `H = 8`, `d_h = 256`, `b = 2` |
|---|---|---|---|
| MHA, multi-head attention | `H_kv = H`: each query head has its own key-value head | the largest cache | 196,608 bytes per token |
| MQA, multi-query attention | `H_kv = 1`: all query heads share one key-value head ([Shazeer 2019](https://arxiv.org/abs/1911.02150), Section 3) | the cache shrinks by the factor `H`. The paper reports a slightly worse quality than MHA (Section 4.2). | 24,576 bytes per token |
| GQA, grouped-query attention | `1 < H_kv < H`: each group of `G` query heads shares one key-value head ([Ainslie et al. 2023](https://arxiv.org/abs/2305.13245), Section 2.2) | the cache shrinks by the factor `G`. The paper reports a quality close to MHA at a speed close to MQA (Section 3.2). | `H_kv = 2`: 49,152 bytes per token |

GQA with `G = 1` is MHA, and GQA with `G = H` is MQA. The GQA paper names the reason for both variants (Section 2.2). Fewer key-value heads reduce the size of the cache and the data that each decode step loads. The query heads keep their count, so the compute of the scores does not change. Our code has one parameter for the three layouts (`n_kv_heads` in `../src/decoder.py`), and the tests run all three.

Each other factor of `M_token` has its own technique. They are topics of their own:

| Factor | Technique | What it costs |
|---|---|---|
| `L` | a hybrid model: some layers use a linear attention with a state of fixed size, and they hold no keys and values | a different model. vLLM runs one such model below. |
| `b` | a quantized cache (e.g. 8 bits per number) | precision of the keys and the values |
| `d_h` | a compressed latent vector for the key and the value (MLA) | one more projection in each step |
| `T` | a sliding window: the cache keeps only the newest positions | the model does not see the older tokens |
| sequences | prefix caching: two sequences with the same start share the rows of that start | bookkeeping of the shared rows |

## Implementation in Inference Engines

### vLLM

Paths start at `engines/vllm/vllm/`. The request is the one of the engine note: the question "In one sentence, what is a KV cache in LLM inference?" to `Qwen/Qwen3.5-2B`, 26 prompt tokens. Here it runs with `temperature` 0 and `max_tokens` 8. Each statement below has one of three sources. A `file:line` marks code that was read. "The run" marks an output of the probe of [Experiment](#experiment). An inferred statement says that it is inferred.

Qwen3.5-2B changes the theory in one point. It is a hybrid model. Of its 24 layers, 6 are full attention (the layers 3, 7, 11, 15, 19, and 23), with `H = 8`, `H_kv = 2`, and `d_h = 256` (the `config.json` of the model). The other 18 layers are Gated DeltaNet, a linear attention that keeps a state of fixed size for each request. Only the 6 attention layers hold keys and values. So `L = 6` in the size formula: `M_token = 2 x 6 x 2 x 256 x 2 = 12,288` bytes. With `H_kv = 8` the same layers need 49,152 bytes per token.

#### Architecture

The KV cache lives in two boxes of the [engine map](../../../engines/vllm/doc/architecture.md#architecture): "Scheduler, KVCacheManager" and "UniProcExecutor, Worker, GPUModelRunner". The scheduler side decides which blocks a request owns. It holds only integers. The worker side owns the memory on the GPU, and the attention layers write and read it. The `SchedulerOutput` carries the block ids from one side to the other.

```mermaid
flowchart LR
    subgraph sched["scheduler side: integers"]
        manager["KVCacheManager: req_to_blocks"]
    end
    subgraph worker["worker side: GPU memory"]
        tables["BlockTables: block table, slot mapping"]
        layer["Attention layer: q, k, v of the new tokens"]
        memory[("KV cache: one view per layer")]
    end
    manager -- "block ids in SchedulerOutput" --> tables
    tables -- "slot of each new token" --> layer
    layer -- "write k, v at the slots" --> memory
    memory -- "keys and values of seq_lens positions" --> layer
```

A block is a page of 576 token positions for this model. The reason for 576 is in the [engine note](../../../engines/vllm/doc/architecture.md#online-serving). One pool serves both kinds of layer, and a page must also hold one Gated DeltaNet state.

#### Structure

```
vllm/
├── model_executor/models/qwen3_next.py        # Qwen3NextAttention: projects q, k, v and calls the attention layer
├── model_executor/layers/attention/attention.py   # Attention: the KV cache spec of a layer, the write call, the attention call
├── v1/kv_cache_interface.py                   # AttentionSpec and MambaSpec: the page size of a layer. KVCacheTensor, KVCacheConfig
├── v1/core/kv_cache_manager.py                # scheduler side: allocate_slots, free
├── v1/core/single_type_kv_cache_manager.py    # req_to_blocks: the blocks of each request
├── v1/worker/utils.py                         # allocate_kv_cache, bind_kv_cache_to_layers
├── v1/worker/extensible_kv_cache.py           # the backing memory: address space first, memory on demand
├── v1/worker/gpu/model_runner.py              # initialize_kv_cache, prepare_attn
├── v1/worker/gpu/block_table.py               # BlockTables: from a position to a slot
├── v1/worker/gpu/cudagraph_utils.py           # dispatch, run_fullgraph, run_pw_graph: the CUDA graph of one step
├── compilation/breakable_cudagraph.py         # eager_break_during_capture: the attention call stays a Python call
├── v1/attention/backends/flash_attn.py        # FlashAttentionImpl: do_kv_cache_update, forward
└── _custom_ops.py                             # reshape_and_cache_flash: the write kernel
```

#### The memory of the cache

The model runner creates the cache one time, at the start of the engine (`v1/worker/gpu/model_runner.py:863`, `init_kv_cache`). A request later gets blocks of this pool. `allocate_kv_cache` makes the backing memory and one view for each layer (`v1/worker/utils.py:596`). `bind_kv_cache_to_layers` then gives each layer its view (`v1/worker/utils.py:949`). Before that call, the attribute `kv_cache` of a layer is an empty tensor (`model_executor/layers/attention/attention.py:507`).

The view of an attention layer in the run is `[2298, 2, 576, 512]` in `bfloat16`. The axes are the blocks, the key-value heads `H_kv`, the positions of one block, and `2 x d_h`. The last axis holds the key in its first 256 numbers and the value in its last 256 numbers: the backend splits it there (`v1/attention/backends/flash_attn.py:1359`). So one page of one layer has `2 x 576 x 512 x 2 = 1,179,648` bytes. That is `576 x M_token / L`: the formula of the theory for 576 positions of one layer. `AttentionSpec` computes the same product (`v1/kv_cache_interface.py:504`, `:508`).

The view of a Gated DeltaNet layer is `[2298, 1, 1, 1085440]` in `uint8`. Each block holds one state of 1,085,440 bytes in a page of 1,179,648 bytes. The state does not grow with the tokens. The request of the run had 33 positions. After it, more than 99 % of the 1,085,440 bytes were not zero in each of the 18 layers.

The backing memory has 6 allocations of `2298 x 1,179,648 = 2,710,831,104` bytes each (the run). The 4 KV cache groups of the model have 6 layers each. The layers with the same index in their group share one allocation: the 4 `KVCacheTensor` entries have the same size and the same offset 0. This is possible because one block id belongs to one group at a time (the docstring at `v1/kv_cache_interface.py:629`). The total is `6 x 2,710,831,104 = 16,264,986,624` bytes, the field `size` of each `KVCacheTensor`. The class `ExtensibleKVCache` reserves address space and commits blocks on demand (`v1/worker/extensible_kv_cache.py:77`). The layer stride of the run is 2633 pages, more than the 2298 blocks. That the difference is padding between the layers is inferred from that docstring. It was not read further.

#### The blocks of one request

On the scheduler side, `KVCacheManager.allocate_slots` gives a new request its blocks in its first step (`v1/core/kv_cache_manager.py:428`). Each group keeps the list of blocks of each request in `req_to_blocks` (`v1/core/single_type_kv_cache_manager.py:237`), and `free` removes the list when the request ends (`:732`). In the run, the request got the block ids `[[1], [2], [3], [4]]`. That is one block in each of the three Gated DeltaNet groups, and block 4 in the attention group.

On the worker side, `prepare_attn` builds two tensors for each step (`v1/worker/gpu/model_runner.py:1701`). The block table has one row per request with its block ids (`:1708`). The slot mapping has one entry per new token (`:1715`). A slot is the address of one position in the pool: `slot = block id x block size + position % block size` (`v1/worker/gpu/block_table.py:427`). In the run, the 26 prompt tokens got the slots 2304 to 2329, and `2304 = 4 x 576`. The first decode step got the slot 2330.

#### One step: write, then read

The model code knows nothing of blocks. `Qwen3NextAttention.forward` projects the hidden states of the new tokens to `q`, `k`, and `v` and calls the attention layer (`model_executor/models/qwen3_next.py:471`, `:478`). `Attention.forward` gives the three tensors their head axes (`attention.py:585` to `:590`) and makes two calls:

| Call | Code | In the first step of the run | In the second step |
|---|---|---|---|
| write: `unified_kv_cache_update` calls `FlashAttentionImpl.do_kv_cache_update`, and `reshape_and_cache_flash` writes each new row at its slot | `attention.py:620`, `:797`, `flash_attn.py:1524`, `:1549` | `key [26, 2, 256]` and `value [26, 2, 256]` to the slots 2304 to 2329 | `key [1, 2, 256]` and `value [1, 2, 256]` to the slot 2330 |
| read: `unified_attention_with_output` calls `FlashAttentionImpl.forward`. The kernel gets the queries of the new tokens, the cache, the block table, and the length of each sequence. | `attention.py:623`, `:840`, `flash_attn.py:1284`, `:1496` | `query [26, 8, 256]`, `seq_lens [26]` | `query [1, 8, 256]`, `seq_lens [27]` |

The order is the order of the theory: the new keys are in the cache before the queries read it. The backend states that its `forward` does not write the cache (`forward_includes_kv_cache_update` is `False`, `flash_attn.py:464`). So the kernel of the read call takes all keys and values from the cache, also those of the new tokens. `forward` uses its `key` and `value` arguments only on the path for context parallelism (`flash_attn.py:1399`). `Attention.forward` has two forms of each call, a direct one (`attention.py:600`, `:603`) and one through a registered operator (`:620`, `:623`). In the run, the probe saw the calls come from the lines 620 and 623, so the operator form ran.

The shapes show the three symbols of the theory. The query has `H = 8` heads, the key has `H_kv = 2` heads, and the first axis is `T_new`: 26 in prefill and 1 in decode. vLLM has no separate code for the two phases here. The scheduler only gives the request more or fewer tokens in a step (`v1/core/sched/scheduler.py:737`).

After the request, block 4 holds data in 33 rows of each of the 6 attention layers, the rows 0 to 32. That is `26 + 8 - 1`: the last new token is not in the cache, as in the theory.

The table shows the run with `--enforce-eager`, where each call is a Python call. The probe counted 8 writes and 8 reads for the 8 steps of one layer. A CUDA graph is a recorded list of GPU kernels that vLLM replays without Python. With the default settings, the probe counted 0 writes and 1 read in Python:

| Step | Graph branch of the model runner | The write | The read |
|---|---|---|---|
| The first step, 26 tokens | piecewise: `run_pw_graph` (`v1/worker/gpu/cudagraph_utils.py:625`) | in the recorded part, no Python call | a Python call from the replay, with `query [32, 8, 256]` and `seq_lens [26]` |
| The 7 decode steps, 1 token each | full: `run_fullgraph` (`:599`), inferred | no Python call | no Python call |

A piecewise graph stops its record at each attention call, because `unified_attention_with_output` has the decorator `eager_break_during_capture` (`attention.py:838`, `compilation/breakable_cudagraph.py:75`). The write call has no such decorator, so it stays in the record. The query of the first step has 32 rows, not 26: the graph has a fixed size, and 32 is the next captured size after 26. The block of the request has 33 rows with data after the request, so the padding added no row to it. Where the 6 padded rows go was not read. `dispatch` selects the graph of a step (`cudagraph_utils.py:553`). A decode batch gets a graph for decode batches. Each other batch gets a graph that is keyed by its token count. That the 7 decode steps ran on the full graph is inferred from their 0 Python calls. The probe did not see the replay.

### Ideal against real

| The theory says | vLLM does | Consequence |
|---|---|---|
| Each layer holds keys and values, so `M_token` has the factor `L`. | For Qwen3.5-2B, 6 of 24 layers hold keys and values. The other 18 hold a state of 1,085,440 bytes for each request. | The memory of a request is `M_token x T` plus a constant. `M_token` is 12,288 bytes, not `24 / 6 = 4` times more. The size experiment checks it. |
| The cache of one sequence is one tensor that grows by one position per token. | One pool for all requests is allocated at the start. A request owns blocks of 576 positions, and a position has a slot. | The memory of a request is a multiple of the block size. The request of 33 positions holds 4 blocks, `4 x 7,077,888 = 28,311,552` bytes. Its keys and values need `33 x 12,288 = 405,504` bytes. The theory of the blocks is the topic of paged attention. |
| The keys and the values are two tensors. | One tensor holds both: the last axis is `2 x d_h`. | None for the size. One write puts both rows at one slot. |
| Prefill and decode are two phases. | One step function serves both. A step gives each request a number of tokens. | A request can get its prompt in pieces, as in `test_prefill_in_pieces_fills_the_same_cache`. Chunked prefill is a topic of the scheduler. |
| The work of a generation is its count of token passes. | A step has a fixed part. In the [trace of the engine note](../../../engines/vllm/doc/architecture.md#trace-of-one-chat-request), the `execute_model` call for the 26 prompt tokens took 7.44 ms, and one whole decode step took 4.58 ms. | Token passes measure the work, not the time. The time experiment below shows the same on the CPU. |
| A step writes the new rows, then reads all rows. | The same, as two calls of the backend. In the default mode the probe sees no write call in Python, and no read call of a decode step. So CUDA graphs probably replay them (inferred). | A breakpoint in `do_kv_cache_update` stops only with `--enforce-eager`. A breakpoint in `FlashAttentionImpl.forward` stops one time in the default mode, in the first step. |

## Experiment

### Setup

| Code | Claim that it checks | Command, from the repository root |
|---|---|---|
| `../src/decoder.py` | the baseline: a small decoder in plain tensor operations. `generate` computes the whole sequence for each new token. | `uv run python -m topics.kv_cache.src.decoder` |
| `../src/cached_decoder.py` | the variant: `forward_cached` computes only the new tokens and fills a `KVCache`. Its `generate` has the interface of the baseline. | `uv run python -m topics.kv_cache.src.cached_decoder` |
| `../src/cost.py` | the count formulas of "Cost", the time of both paths, the size formula | `uv run python -m topics.kv_cache.src.cost` |
| `../test/test_cached_decoder.py` | 10 tests: the same logits with MHA, GQA, and MQA, the causal property, a token with no old position, the counts, the size, prefill in pieces | `uv run pytest topics/kv_cache` |
| `../../../engines/vllm/src/probe_kv_cache.py` | where vLLM holds the keys and the values of one request, and which calls write and read them | below |

The environment of all runs:

| Item | Value |
|---|---|
| Date of the runs | 2026-12-13 |
| Machine | AMD Ryzen 9 9950X (16 cores), 2 x NVIDIA GeForce RTX 4090 |
| Our code | the root environment: Python 3.12.13, torch 2.15.0, on the CPU with 16 threads |
| vLLM | `v0.35.0` at `4cc0dd4cb9`, torch 2.14.0+cu130, GPU 1 (`CUDA_VISIBLE_DEVICES=1`), no other process on it |
| Model | `Qwen/Qwen3.5-2B` at revision `15852e8c16360a2fea060d615a32b45270f8a8fc` |
| Raw output | `videos/kv_cache/artifacts/` next to this note, written by `capture.sh` of that directory. Git ignores it, so the values are in this note. |

### Does the cache change the output?

**Purpose.** The theory claims that the cache only removes repeated work. Then the variant with the cache must select the same tokens from the same logits as the baseline.

**Command.**

```bash
uv run pytest topics/kv_cache -v
```

**Outcome.** 10 tests passed (raw: `pytest.txt`). For the example, the tokens are equal for each of MHA, GQA, and MQA. The largest difference of the logits is 0 in `float64` (raw: `cost.txt`). The sweep of the next experiment uses `float32` and a larger model. There the tokens are equal for each length, and the logits differ by at most `6.10e-05`. The two paths compute the same products in batches of different size, so a small difference in `float32` is normal. The tests allow `1e-9` in `float64`.

### How much work and how much time does the cache save?

**Purpose.** The count formulas of "Cost" predict the work. Does the time follow the count of token passes?

**Command.** The sweep uses a decoder with `L = 4`, `H = 8`, `H_kv = 2`, `d = 256`, `V = 1000`, and `float32`. The prompt has 32 tokens. Each time is the median of 3 runs after 1 warm-up run.

```bash
uv run python -m topics.kv_cache.src.cost
```

**Outcome.** The counters of the code equal the formulas for each row (the script asserts it). Raw: `cost.txt`.

| `N` | Token passes, baseline | Token passes, cache | Scores, baseline | Scores, cache | Time, baseline (s) | Time, cache (s) | Time per new token, baseline (ms) | Time per new token, cache (ms) |
|---|---|---|---|---|---|---|---|---|
| 32 | 1,520 | 63 | 2,397,696 | 80,384 | 0.0324 | 0.0122 | 1.011 | 0.381 |
| 64 | 4,064 | 95 | 8,956,928 | 161,792 | 0.0805 | 0.0249 | 1.258 | 0.389 |
| 128 | 12,224 | 159 | 42,948,608 | 422,912 | 0.2186 | 0.0508 | 1.708 | 0.397 |
| 256 | 40,832 | 287 | 253,145,088 | 1,338,368 | 0.6442 | 0.1098 | 2.517 | 0.429 |
| 512 | 147,200 | 543 | 1,712,152,576 | 4,742,144 | 2.0706 | 0.2390 | 4.044 | 0.467 |

Three results follow.

- **The time per new token of the baseline grows with the length.** It is 1.011 ms at `N = 32` and 4.044 ms at `N = 512`. With the cache it stays between 0.38 ms and 0.47 ms.
- **The time with the cache still grows a little.** A decode step reads all keys of the cache. So its cost has a part that grows with the position.
- **The time ratio is much smaller than the count ratio.** At `N = 512` the baseline has 271 times the token passes and 8.7 times the time. One call for one token takes about 0.38 ms. One call of the baseline for about 48 tokens (`N = 32`) takes 1.01 ms, not 48 times more. A call has a fixed cost, and a batch of tokens in one call is cheap for each token. On this small model the fixed cost is the larger part. The split of that fixed cost was not measured.

The times are from a desktop machine, with 3 runs per value. Compare the two paths in one row, and do not read a time as a benchmark.

### Does the size formula give the bytes of the cache in vLLM?

**Purpose.** `M_token = 2 x L x H_kv x d_h x b` is 12,288 bytes for the 6 attention layers of Qwen3.5-2B. The formula must then give the size of the pool that vLLM allocates and that its startup log reports.

**Command.** The probe starts the engine in its own process, with the default settings. It reads the KV cache config and the tensors of the model runner. It wraps `Scheduler.schedule` from outside to read the block ids of the request. It changes no vLLM code.

```bash
CUDA_VISIBLE_DEVICES=1 VLLM_ENABLE_V1_MULTIPROCESSING=0 engines/vllm/env/.venv/bin/python \
  engines/vllm/src/probe_kv_cache.py 2>&1 | tee archive/probe_kv_cache.log | grep PROBE
grep "KV cache" archive/probe_kv_cache.log
```

**Outcome.** Raw: `probe_kv_cache.log`, `startup_kv_lines.log`.

| Quantity | Predicted from the formula | Read in the run |
|---|---|---|
| One page of one attention layer | `576 x 12,288 / 6 = 1,179,648` bytes | the view `[2298, 2, 576, 512]` in `bfloat16`: `2 x 576 x 512 x 2 = 1,179,648` bytes per block. `block_stride` 1,179,648. |
| One block, over the 6 layers of a group | `576 x 12,288 = 7,077,888` bytes | `16,264,986,624 / 2298 = 7,077,888` bytes |
| The pool | `2298 x 576 x 12,288 = 16,264,986,624` bytes, 15.148 GiB | `KVCacheTensor.size` 16,264,986,624 bytes. Log: "2298 KV cache blocks (15.15 GiB)", "Extended KV cache to 2298 blocks (15.15 GiB)". |
| Positions of attention that the pool holds | `2298 x 576 = 1,323,648` | not in the log. The log line "GPU KV cache size: 1,295,498 tokens" is a different number. |

The formula gives the pool to the byte. The line "GPU KV cache size: 1,295,498 tokens" is `2298 / 465 x 262,144`. It is the count of blocks, divided by the 465 blocks of one request at the full context, times that context. The [engine note](../../../engines/vllm/doc/architecture.md#online-serving) derives the 465. The number is smaller than 1,323,648, because each request also holds 9 blocks for the states of the Gated DeltaNet layers.

The number of blocks is not fixed. This run had 2298 blocks, and the server of the engine note had 2300. With `--enforce-eager` the run had 2373 blocks, because no CUDA graph takes memory.

### Where does vLLM hold the keys and the values of one request?

**Purpose.** The request has 26 prompt tokens and 8 new tokens. The theory predicts `26 + 8 - 1 = 33` positions in the cache. Which rows of which tensor hold them?

**Command.** The command of the experiment above. After the request, the probe reads the page of the request in each layer and counts the token rows that are not zero.

**Outcome.** Raw: `probe_kv_cache.log`.

| Quantity | Value |
|---|---|
| Tokens of each step | 26, then 1 seven times: 8 steps |
| Block ids of the request, one list per KV cache group | `[[1], [2], [3], [4]]` |
| Attention layers 3, 7, 11, 15, 19, 23: page `[2, 576, 512]` of block 4 | 33 rows with data, the rows 0 to 32, in each layer. The key half and the value half have 33 rows each. |
| Gated DeltaNet layers: page `[1, 1, 1085440]` of the blocks 1, 2, and 3 | 1,078,326 to 1,082,003 bytes that are not zero, of 1,085,440, in each of the 18 layers |
| Finish reason | `length` |

The prediction holds: 33 rows. The blocks kept their data after the request ended, so the probe could read them. That vLLM clears a block only when a new request gets it is inferred from this, and it was not read in the code.

### Which calls write and read the cache in one step?

**Purpose.** The section "One step: write, then read" names two calls and their shapes. Do they run, in this order, with these shapes?

**Command.** The probe wraps `FlashAttentionImpl.do_kv_cache_update` and `FlashAttentionImpl.forward`. It prints the first 6 calls of layer 3, each with the code that made the call. Run it with `--enforce-eager`, and then without the flag.

```bash
CUDA_VISIBLE_DEVICES=1 VLLM_ENABLE_V1_MULTIPROCESSING=0 engines/vllm/env/.venv/bin/python \
  engines/vllm/src/probe_kv_cache.py --enforce-eager 2>&1 | grep "PROBE layers.3 \|PROBE cache calls"
CUDA_VISIBLE_DEVICES=1 VLLM_ENABLE_V1_MULTIPROCESSING=0 engines/vllm/env/.venv/bin/python \
  engines/vllm/src/probe_kv_cache.py 2>&1 | grep "PROBE layers.3 \|PROBE cache calls"
```

**Outcome.** With `--enforce-eager` (raw: `probe_kv_cache_eager.log`):

```
PROBE layers.3 write key [26, 2, 256] value [26, 2, 256] into kv_cache [2373, 2, 576, 512], slots 2304 to 2329 (26), from attention.py:620
PROBE layers.3 read  query [26, 8, 256], seq_lens [26], block_table [1, 456] with first entries [4, 0], from attention.py:623
PROBE layers.3 write key [1, 2, 256] value [1, 2, 256] into kv_cache [2373, 2, 576, 512], slots 2330 to 2330 (1), from attention.py:620
PROBE layers.3 read  query [1, 8, 256], seq_lens [27], block_table [1, 456] with first entries [4, 0], from attention.py:623
PROBE cache calls of layers.3 in Python: 8 writes, 8 reads
```

Each step has one write and then one read. The block table has 456 columns, the blocks of one request at the full context (`262,144 / 576`, rounded up).

With the default settings (raw: `probe_kv_cache.log`):

```
PROBE layers.3 read  query [32, 8, 256], seq_lens [26], block_table [1, 456] with first entries [4, 0], from run_pw_graph
PROBE cache calls of layers.3 in Python: 0 writes, 1 reads
```

The prediction of 16 Python calls holds only without CUDA graphs. In the default mode, Python sees one read, in the first step. The cache still has 33 rows after the request, so the 8 writes ran inside the graphs.

### Check yourself

Write each answer first. Then run the command.

1. A prompt has 10 tokens and the reply has 5. How many token passes does the baseline need, and how many positions does the cache hold at the end? Check with `token_passes_without_cache(10, 5)` of `../src/cost.py` and with `KVCache.length` after `cached_decoder.generate`.
2. Why does the cache hold no queries? Find the term of the attention formula that would need `q_j` of an old position.
3. A model has `L = 32`, `H = 32`, `H_kv = 8`, `d_h = 128`, and 2 bytes per number. What is `M_token`? Check with `kv_bytes_per_token(32, 8, 128, 2)` of `../src/cached_decoder.py`.
4. The probe runs with `--max-tokens 20`. How many rows of block 4 hold data? How many writes and reads of layer 3 does the probe count with `--enforce-eager`, and how many without it? Check with `probe_kv_cache.py --max-tokens 20`, with and without the flag.
5. Qwen3.5-2B has 24 layers. Why is one block not `24 x 1,179,648` bytes? Check with the groups that `engines/vllm/src/probe_kv_groups.py` prints.
