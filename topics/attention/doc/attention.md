# Attention - What full attention costs in prefill and in decode, and which kernel or variant lowers each term

**Last Updated**: 2026-12-13
**Status**: theory, read in vLLM, experiment
**Commits**: `vllm` at `4cc0dd4cb9`

A decoder layer has one operator that lets a token read the other tokens: the attention. Each other operator works on one position alone. Full attention compares each new token with each token before it. So its cost depends on the length of the text, and the cost of the weight matrices does not. With a short prompt the attention is a small part of a model call. With a long prompt it is the largest part. This note counts that cost for the two phases of a request, and it measures the count on one GPU.

The note is the note of a family of topics. It holds what the members share: the operator, a baseline in plain tensor operations, and the cost of the baseline. It also has the map of the kernels and the variants, which lower one term of the cost each. The second part reads how vLLM selects and calls an attention kernel for Qwen3.5-2B. The third part measures the baseline against a library kernel and against the kernel of vLLM. The inside of that kernel (FlashAttention) and the linear attention are sub-topics, and they are not written today. llama.cpp is not part of the note today. The note builds on three notes. [Inference basics](../../inference_basics/doc/inference_basics.md) has the cost of the weight matrices. [KV cache](../../kv_cache/doc/kv_cache.md) has the keys and the values that a request stores. [GEMM and GEMV](../../gemm/doc/gemm.md) has the roofs of the machine.

## Theory

### Why it exists

A decoder computes one row of numbers for each token. The MLP and the norms of a layer change each row alone. Without one more operator, the row of a token never depends on the tokens before it, and the model cannot use its prompt. The operator that mixes the rows is the mixer of the layer. Full attention is the mixer that reads each earlier position directly, with a weight that the model computes for each pair of positions.

The simplest implementation follows the formula. It computes one score for each pair of a new token and an earlier token, and it holds all scores as one matrix. It then turns each row of the matrix into weights and multiplies the weights with the values. This is the baseline of the family (`../src/attention.py`). It works, and it costs too much in two ways.

- **The score matrix.** A prefill of `P` tokens has `H x P x P` scores in one layer. With the shape of Qwen3.5-2B (`H = 8`, `bfloat16`) and 8,192 tokens, that is 1 GiB for one layer. The baseline holds two such matrices at its peak: 2,112 MiB. With 32,768 tokens one matrix has 16 GiB, and the baseline fails on a GPU with 24 GB ([experiment](#what-does-the-score-matrix-cost-in-a-prefill)). A kernel that does not store the matrix runs the same 8,192 tokens in 32 MiB and 6.6 times faster.
- **The length of the context.** The work of a prefill grows with `P^2`. A decode step computes one token, but it reads the keys and the values of each earlier token. Its time grows with the context length `T` at each step.

Each member of the family lowers one of these terms. A kernel (FlashAttention) keeps the result and removes the matrix. A variant (a sliding window, a linear attention) changes the result and removes a factor `T`. "Variants and trade-offs" has the map.

### Mechanism

One name per thing in the whole note. The symbols are the symbols of the [KV cache](../../kv_cache/doc/kv_cache.md) note, with one difference: here `T` includes the tokens of the call. A call writes the keys and the values of its tokens before it reads, so its queries read `T` positions.

| Symbol | Meaning | Type and shape |
|---|---|---|
| `P`, `N` | tokens of the prompt, new tokens of the reply | integers |
| `T_new` | tokens that one call computes: `P` in prefill, 1 in decode | integer |
| `T` | positions that the call reads: the earlier tokens and the tokens of the call | integer, `T >= T_new` |
| `H`, `H_kv` | query heads, key-value heads. `H_kv` divides `H`. | 8 and 2 |
| `G` | query heads that share one key-value head, `H / H_kv` | 4 |
| `d_h` | width of one head | 256 |
| `L_a` | layers with full attention | 6 of 24 |
| `b` | bytes of one number | 2 (`bfloat16`) |
| `q` | queries of the tokens of the call | float, `[H, T_new, d_h]` |
| `k`, `v` | keys and values of all `T` positions | float, `[H_kv, T, d_h]` |
| `s`, `a` | scores, and weights after the softmax | float, `[H, T_new, T]` |
| `o` | output: one weighted sum of values for each query | float, `[H, T_new, d_h]` |
| `F_pair` | work of one pair of a query and a key, in all heads of one layer | FLOP |
| `F_att`, `M_att` | work of the attention of one call, bytes of keys and values that it reads | FLOP, bytes |
| `M_s` | bytes of the score matrix of one layer | bytes |
| `R`, `BW` | arithmetic rate and memory bandwidth of the device | FLOP per second, bytes per second |

A layer makes `q`, `k`, and `v` from its input rows with three projections. The [KV cache](../../kv_cache/doc/kv_cache.md#mechanism) note derives them and explains why `k` and `v` of the earlier tokens are stored. The model also rotates `q` and `k` by an angle that depends on the position ([Su et al. 2021](https://arxiv.org/abs/2104.09864), Section 3.2). So the product of a query and a key depends on their distance. Both steps come before the operator of this note. The operator starts with `q`, `k`, and `v`, and it has three steps. Query head `h` reads the key-value head `g(h) = floor(h / G)`.

$$s_{h,i,j} = \frac{q_{h,i} \cdot k_{g(h),j}}{\sqrt{d_h}}, \qquad a_{h,i,j} = \frac{e^{s_{h,i,j}}}{\sum_{j' \le p(i)} e^{s_{h,i,j'}}} \ \text{for} \ j \le p(i), \qquad o_{h,i} = \sum_{j \le p(i)} a_{h,i,j} \, v_{g(h),j}$$

- **The score** is a dot product along `d_h`. A large score means that the query and the key point in the same direction. The division by `sqrt(d_h)` keeps the scores in a range where the softmax has useful gradients ([Vaswani et al. 2017](https://arxiv.org/abs/1706.03762), Section 3.2.1).
- **The weights** are a softmax along the key axis `T`. Each row of `a` is positive and has the sum 1.
- **The output** is a sum along the key axis `T`: the values, each multiplied by its weight.
- **The causal mask.** `p(i) = T - T_new + i` is the position of query `i`. A query reads only the keys up to its own position. The baseline computes each score and then sets the forbidden scores to minus infinity, so their weight is 0.

The picture shows the pairs of a prefill with 3 tokens. A row is a query, and a column is a key.

```
                 keys j, axis T
                 0     1     2
query i     0 [  s     -     -  ]      s: a pair that the model computes
axis T_new  1 [  s     s     -  ]      -: a pair that the mask forbids (the key is after the query)
            2 [  s     s     s  ]      a decode step is the last row alone: T_new = 1
```

A prefill has `P (P + 1) / 2` pairs, and the baseline computes all `P^2`. A decode step has `T` pairs and no forbidden pair. The two phases are one function with a different `T_new`. The table gives the shapes of one layer of Qwen3.5-2B for a prompt of 26 tokens.

| Step | Operation | Axis | Prefill, `T_new = T = 26` | Decode, `T_new = 1`, `T = 27` |
|---|---|---|---|---|
| queries | input | | `q [8, 26, 256]` | `q [8, 1, 256]` |
| keys, values | input, from the cache | | `k`, `v` `[2, 26, 256]` | `k`, `v` `[2, 27, 256]` |
| scores | `q . k / 16` | contracts `d_h` | `s [8, 26, 26]`, 5,408 scores | `s [8, 1, 27]`, 216 scores |
| mask | minus infinity where `j > p(i)` | | 325 of 676 pairs in each head | no pair |
| weights | softmax | along `T` | `a [8, 26, 26]` | `a [8, 1, 27]` |
| output | `a . v` | contracts `T` | `o [8, 26, 256]` | `o [8, 1, 256]` |

**The groups.** The 4 query heads of a group read the same key head. The baseline does not copy the keys 4 times. It puts the 4 heads along the query axis, `q [H_kv, G x T_new, d_h]`, and one batched matrix product with `k [H_kv, T, d_h]` gives the scores of the group (`scores`, `../src/attention.py:33`). The product with `v` uses the same view.

**An example by hand.** 3 tokens, one head, `d_h = 4`, so a score is `q . k / 2`.

```
q = [[1, 1, 0, 0],        k = [[0,      0,      0, 0],        v = [[21,  0,  0, 0],
     [1, 1, 0, 0],             [2 ln 2, 0,      0, 0],             [ 0, 21,  0, 0],
     [1, 2, 0, 0]]             [0,      2 ln 2, 0, 0]]             [ 0,  0, 21, 0]]
```

| Query | Scores of the allowed keys | `e^s` | Weights | Output |
|---|---|---|---|---|
| 0 | `0` | 1 | `1` | `[21, 0, 0, 0]` |
| 1 | `0`, `ln 2` | 1, 2 | `1/3`, `2/3` | `[7, 14, 0, 0]` |
| 2 | `0`, `ln 2`, `2 ln 2` | 1, 2, 4 | `1/7`, `2/7`, `4/7` | `[3, 6, 12, 0]` |

The prefill of the 3 tokens gives the three rows. A decode step for token 2 has `T_new = 1` and `T = 3`: it gives `[3, 6, 12, 0]`, the last row. Without the mask, query 0 has the scores `0`, `ln 2`, `ln 2`, the weights `1/5`, `2/5`, `2/5`, and the output `[4.2, 8.4, 8.4, 0]`. Then the output of token 0 depends on tokens that come after it, and a decode step cannot give the same result as a prefill. The code prints these numbers, and the tests check them ([experiment](#does-the-baseline-compute-the-formula)).

### Cost

**The work.** One pair in one head needs a dot product for its score and one weighted value for the output. Each has `d_h` multiplications and `d_h` additions. The exponential and the division are one operation each, against 1,024 FLOP, and the count ignores them.

$$F_{pair} = 4 \, d_h \, H = 8{,}192 \ \text{FLOP in one layer}, \qquad L_a \, F_{pair} = 49{,}152 \ \text{FLOP in all layers}$$

$$F_{att}(\text{prefill}) = L_a \, F_{pair} \, \frac{P (P + 1)}{2}, \qquad F_{att}(\text{decode}) = L_a \, F_{pair} \, T$$

**The bytes.** A call reads the keys and the values of `T` positions. One position has `2 H_kv d_h b = 2,048` bytes in one layer, and 12,288 bytes in all 6 layers. This is `M_token` of the [KV cache](../../kv_cache/doc/kv_cache.md#cost) note.

$$M_{att} = 2 \, L_a \, H_{kv} \, d_h \, b \, T = 12{,}288 \, T \ \text{bytes}$$

The count leaves out the queries and the outputs, `2 H d_h b` = 8,192 bytes for each token of the call in one layer. In decode that is the bytes of 4 positions. In prefill it is 4 times `M_att`, and the text below says where this matters.

**The score matrix of the baseline.** It has one number for each head and each pair, also the forbidden pairs:

$$M_s = H \, T_{new} \, T \, b$$

| `P` | Scores of one layer | `M_s` in `bfloat16` |
|---|---|---|
| 26 | 5,408 | 10,816 bytes |
| 2,048 | 33,554,432 | 64 MiB |
| 8,192 | 536,870,912 | 1 GiB |
| 32,768 | 8,589,934,592 | 16 GiB |
| 262,144 | 549,755,813,888 | 1 TiB |

`M_s` is not a term of the operator. No step of the formula needs all scores at one time, because the softmax of a row needs only that row. So a kernel can remove `M_s` and keep the result. `F_att` and `M_att` stay.

**The intensity.** The [GEMM](../../gemm/doc/gemm.md#cost) note puts an operation on the roofline of a machine with its intensity, the work for each byte. The two phases are on different sides.

$$I(\text{decode}) = \frac{F_{pair}}{2 \, H_{kv} \, d_h \, b} = \frac{2 G}{b} = 4, \qquad I(\text{prefill}) = \frac{G \, (P + 1)}{b} = 2 \, (P + 1) \ \text{FLOP per byte}$$

A decode step has 4 FLOP per byte at each context length. The measured GPU of the GEMM note does 168.4 TFLOPS in `bfloat16` and reads 955 GB/s, so its ridge is at 176 FLOP per byte. A decode step is far on the memory side: its time floor is the read of the keys and the values. A prefill is on the compute side when `2 (P + 1)` is above 176, so from 87 tokens. With the bytes of the queries and the outputs in the count, the intensity is `0.4 (P + 1)`. The prefill is then on the compute side from 440 tokens. For a long prompt the result is the same: a prefill is bound by the arithmetic.

| Call | `F_att` (FLOP) | `M_att` (bytes) | `F_att / R` | `M_att / BW` | `F_att` as a part of the matrix work |
|---|---|---|---|---|---|
| prefill, `P` = 26 | 17,252,352 | 319,488 | 0.1 µs | 0.3 µs | 0.02 % |
| prefill, `P` = 2,048 | 103,129,546,752 | 25,165,824 | 0.612 ms | 0.026 ms | 1.83 % |
| prefill, `P` = 8,192 | 1,649,468,768,256 | 100,663,296 | 9.795 ms | 0.105 ms | 7.33 % |
| prefill, `P` = 32,768 | 26,389,084,372,992 | 402,653,184 | 156.7 ms | 0.422 ms | 29.32 % |
| decode, `T` = 1,024 | 50,331,648 | 12,582,912 | 0.30 µs | 13.18 µs | |
| decode, `T` = 32,768 | 1,610,612,736 | 402,653,184 | 9.56 µs | 421.63 µs | |
| decode, `T` = 262,144 | 12,884,901,888 | 3,221,225,472 | 76.51 µs | 3,373.01 µs | |

The values use `R` = 168.4 TFLOPS and `BW` = 955 GB/s (`../src/cost.py` prints them, and also the values for the datasheet of the GPU). The last column divides by the work of the weight matrices of the same call, `P x F_tok + F_head` of [inference basics](../../inference_basics/doc/inference_basics.md#cost), with `F_tok` = 2,746,318,848 FLOP.

Two lengths follow from the counts.

- **Prefill.** The matrix work grows with `P`, and `F_att` grows with `P^2`. They are equal when `49,152 x (P + 1) / 2` is `F_tok`, at `P` = 111,748 tokens. Below about 2,000 tokens the attention is under 2 % of the work of a prefill. At the full context of the model, 262,144 tokens, it is 2.3 times the matrix work.
- **Decode.** A step reads the weights one time, 3,763,650,176 bytes: 3.94 ms at 955 GB/s. It also reads `M_att`. At the full context that is 3.2 GB and 3.37 ms more. The two reads are equal at `T` = 306,287 tokens, above the full context. So the keys and the values can almost double the time of a decode step. In a step with `B` requests, each request brings its own `M_att`.

### Variants and trade-offs

A kernel computes the same output with less memory or less time. A variant changes the operator, so the model must be trained with it. The table has one row for each term of "Cost".

| Term | Technique | Kind | What it changes | What it costs | Topic |
|---|---|---|---|---|---|
| `M_s`, the score matrix | FlashAttention | kernel | It computes the scores in tiles that fit in the cache of the device, and it keeps a running softmax for each query. The matrix is never stored ([Dao et al. 2022](https://arxiv.org/abs/2205.14135), Section 3.1). | nothing in the result. A kernel for each GPU generation. | `flash_attention/` (planned) |
| the place of `k` and `v` | paged KV cache | kernel | The keys and the values of a request are in blocks, and the kernel finds them through a block table. | one table read for each block | `kv_cache/paged_attention/` (planned) |
| `H_kv` in `M_att` | GQA, MQA | variant | fewer key-value heads | a different model. The [KV cache](../../kv_cache/doc/kv_cache.md#variants-and-trade-offs) note has the papers. | `kv_cache` |
| `b` in `M_att` | quantized KV cache | kernel and data type | 1 byte for each number in place of 2 | precision of the keys and the values | `quantization/` (planned) |
| `d_h` in `M_att` | MLA, multi-head latent attention | variant | It stores one compressed vector for each position and rebuilds the key and the value from it ([DeepSeek-V2](https://arxiv.org/abs/2405.04434), Section 2.1). | one more projection in each step | `mla/` (planned) |
| `T` in `F_att` and `M_att` | sliding-window attention | variant | A query reads only the `w` newest keys. | the model does not read the older tokens directly | `sliding_window_attention/` (planned) |
| `T` in `F_att` and `M_att` | sparse attention | variant | A query reads a selected part of the keys. | the selection, and its quality | `sparse_attention/` (planned) |
| `T` in `F_att` and `M_att` | linear attention | variant | It replaces the keys and the values of all positions by a state of fixed size. A token updates the state and reads it ([Katharopoulos et al. 2020](https://arxiv.org/abs/2006.16236), Section 3.4). | no direct read of one earlier token. The quality depends on the state update. | `linear_attention/` (planned) |

The topic directories are sub-topics of this family, except the two of `kv_cache` and the quantization topic. Two points of the table matter for the model of this workbench. Qwen3.5-2B is a hybrid: 18 of its 24 layers use a linear attention (Gated DeltaNet), and only 6 layers pay the cost of this note. So `L_a` is 6 and not 24, which divides `F_att` and `M_att` by 4. Its 6 full-attention layers use GQA with `G = 4`, which divides `M_att` by 4 again and leaves `F_att` the same.

## Implementation in Inference Engines

### vLLM

Paths start at `engines/vllm/vllm/`. The model is Qwen3.5-2B in `bfloat16` on one RTX 4090 (compute capability 8.9). The request is the chat request of [inference basics](../../inference_basics/doc/inference_basics.md): "In one sentence, what is a KV cache in LLM inference?", 26 prompt tokens. Each statement below has one of three sources. A `file:line` marks code that was read. "The run" marks an output of the probe of [Experiment](#experiment), which starts the engine without CUDA graphs. An inferred statement says that it is inferred.

This part goes from the layer of the model to the call of the kernel. The inside of the kernel belongs to the FlashAttention sub-topic. The 18 Gated DeltaNet layers belong to the linear attention sub-topic.

#### Architecture

The attention is inside the box "one call of the model" of the [model runner](../../../engines/vllm/doc/architecture.md#model-runner-vllmv1workergpumodel_runnerpy). A full-attention layer of the model holds one `Attention` object. That object selects a backend one time, when vLLM builds the model. Each step then calls two functions of the backend. The first one writes the keys and the values of the new tokens into the KV cache, and the second one computes the attention.

```mermaid
flowchart LR
    block["Qwen3NextAttention.forward<br>one of 6 layers"] --> proj["qkv_proj, QK norm, RoPE<br>q, k, v of the new tokens"]
    proj --> layer["Attention.forward"]
    layer -- "1. write" --> write["FlashAttentionImpl.do_kv_cache_update"]
    write --> cache[("KV cache<br>blocks of 576 positions")]
    layer -- "2. read" --> impl["FlashAttentionImpl.forward"]
    cache -- "block table, seq_lens" --> impl
    impl --> lib["flash_attn_varlen_func<br>FlashAttention 2"]
    lib --> gate["output gate, o_proj"]
    selector["get_attn_backend<br>at model build"] -. "FLASH_ATTN" .-> layer
```

#### Structure

```
vllm/
├── model_executor/models/qwen3_next.py           # Qwen3NextAttention: the attention block of the model
├── models/qwen3_5/nvidia/model.py                # Qwen3_5DecoderLayer: selects the block of each layer
├── model_executor/layers/fused_qk_norm_rope.py   # one Triton kernel for the split, the QK norm, and RoPE
├── model_executor/layers/attention/attention.py  # Attention: the layer that holds a backend and calls it
├── v1/attention/
│   ├── selector.py                               # get_attn_backend: asks the platform for a backend class
│   ├── backend.py                                # the interface: AttentionBackend, AttentionMetadataBuilder, AttentionImpl
│   └── backends/
│       ├── registry.py                           # AttentionBackendEnum: the names and the classes of the backends
│       ├── flash_attn.py                         # FlashAttentionBackend, its metadata builder, FlashAttentionImpl
│       └── fa_utils.py                           # get_flash_attn_version: FlashAttention 2, 3, or 4 for a GPU
├── platforms/cuda.py                             # the priority list of the backends for a CUDA GPU
├── vllm_flash_attn/flash_attn_interface.py       # flash_attn_varlen_func: the entry of the compiled kernels
└── v1/core/sched/scheduler.py                    # the split of a long prompt into prefill steps
```

#### The attention block of the model

A layer of Qwen3.5-2B is a `Qwen3_5DecoderLayer`. Its `layer_type` selects the mixer: `Qwen3NextAttention` for `full_attention`, and the Gated DeltaNet class for `linear_attention` (`model_executor/models/qwen3_next.py:526`, `:534`). In the run, the layers 3, 7, 11, 15, 19, and 23 have the backend `FLASH_ATTN`, and the other 18 layers have `GDN_ATTN`.

`Qwen3NextAttention.forward` has four steps (`qwen3_next.py:471`).

1. `qkv_proj` is one stacked matrix `[5120, 2048]` (`:331`, `:476`, the shape from the run). Its output holds the queries and a gate (4,096 numbers), the keys (512), and the values (512) of each token.
2. `_project_qkv_gate` splits that output, applies an RMSNorm to each query head and each key head, and rotates both with RoPE (`:409`). On a CUDA GPU these three operations are one Triton kernel, `fused_qk_rmsnorm_rope_gate` (`:428`, `model_executor/layers/fused_qk_norm_rope.py:139`). The run prints that the layer uses it.
3. `self.attn(q, k, v)` is the operator of this note (`:478`). The scale of the scores is `head_dim ** -0.5` = 0.0625 (the run).
4. The output is multiplied by the sigmoid of the gate, and `o_proj` maps it to the width of the hidden state (`:493`, `:494`). The gate is one more Triton kernel for this model (`fused_sigmoid_gate_mul`, set in `models/qwen3_5/nvidia/model.py:348`).

So the model adds a norm of `q` and `k` and an output gate to the operator of "Mechanism". Both are outside the kernel, and both work on one position alone.

#### The selection of a backend

A backend is a class with three parts (`v1/attention/backend.py:57`). The metadata builder turns the batch of a step into the arguments of the kernel (`:603`). The implementation holds `forward` (`:885`). The backend class itself names both and says what it supports.

The constructor of `Attention` calls `get_attn_backend` with the head size and the data type (`model_executor/layers/attention/attention.py:384`, `v1/attention/selector.py:111`). The selector gives the question to the platform (`selector.py:223`). The CUDA platform has a priority list. For a GPU that is not of capability 10, the order is `FLASH_ATTN`, `FLASHINFER`, `TRITON_ATTN`, `FLEX_ATTENTION`, `TURBOQUANT` (`platforms/cuda.py:174-178`). It takes the first backend of the list that is valid for the layer (`platforms/cuda.py:521`). `AttentionBackendEnum` maps a name to a class, and it has 54 names (`v1/attention/backends/registry.py:34`). The flag `--attention-backend` forces one of them ([engine note](../../../engines/vllm/doc/architecture.md#attention-backend)).

`FLASH_ATTN` is `FlashAttentionBackend` (`registry.py:44`, `v1/attention/backends/flash_attn.py:396`). It has three kernel generations, and `get_flash_attn_version` selects one from the GPU (`v1/attention/backends/fa_utils.py:91-99`). Capability 9 (Hopper) gets FlashAttention 3, capability 10 (Blackwell) gets FlashAttention 4, and each other GPU gets FlashAttention 2. In the run, `FlashAttentionImpl` reports version 2 for the RTX 4090, with 8 heads, 2 key-value heads, and a head size of 256.

#### One step: write, then read

`Attention.forward` changes `q` to `[T_new, 8, 256]` and `k`, `v` to `[T_new, 2, 256]` (`attention.py:585-590`). It then calls `unified_kv_cache_update` and `unified_attention_with_output`. On a CUDA GPU both are registered operators (`:620`, `:623`, and `platforms/cuda.py:637`). The first one writes: `do_kv_cache_update` puts the keys and the values of the new tokens into the cache at their slots (`flash_attn.py:1524`). The backend has `forward_includes_kv_cache_update = False`, so the write is a call of its own (`flash_attn.py:464`). The [KV cache](../../kv_cache/doc/kv_cache.md#one-step-write-then-read) note follows the write.

The second one reads: `FlashAttentionImpl.forward` (`flash_attn.py:1284`). It splits the cache into a key view and a value view (`:1359`) and calls the kernel one time for all requests of the step (`:1496`). The call goes through a launcher object to `flash_attn_varlen_func` (`:122`, `vllm_flash_attn/flash_attn_interface.py:176`). With version 2, that function calls the compiled function `varlen_fwd` (`flash_attn_interface.py:377`). The table gives the arguments of the run for layer 3.

| Argument | Prompt step | First decode step | Meaning |
|---|---|---|---|
| `query` | `[26, 8, 256]` `bfloat16` | `[1, 8, 256]` | the queries of the new tokens: `T_new`, `H`, `d_h` |
| `kv_cache` | `[2373, 2, 576, 512]` | the same | all blocks of the pool: blocks, `H_kv`, positions of a block, key and value |
| `block_table` | `[1, 456]` | the same | the block ids of each request |
| `seq_lens` | `[26]` | `[27]` | `T` of each request |
| `causal` | `True` | `True` | the mask of "Mechanism" |
| `max_query_len` | 26 | 1 | the largest `T_new` of the step |
| `softmax_scale` | 0.0625 | 0.0625 | `1 / sqrt(d_h)` |

The kernel gets no tensor of keys with the shape `[H_kv, T, d_h]`. It gets the whole pool and the block table, and it reads the `T` positions of a request block by block. It does not get a mask tensor: `causal` is a flag, and the kernel never computes a forbidden pair. It returns no weights and no scores. The same kernel serves the prompt step and the decode step.

The profiler names the GPU kernels of the run. A prompt step runs `flash::flash_fwd_splitkv_kernel`. A decode step runs the same kernel and then `flash::flash_fwd_splitkv_combine_kernel`. The backend reports version 2, so these are kernels of FlashAttention 2. The names suggest that a decode step cuts the keys of a long context into parts for several thread blocks and then joins the results. This is inferred from the names, and the FlashAttention sub-topic must read it.

The server runs a step as CUDA graphs. `unified_attention_with_output` has the decorator `eager_break_during_capture` (`attention.py:838`), which ends a graph before the attention and starts a new one after it (`compilation/breakable_cudagraph.py:75`). So the attention call is a Python call in the server too. The probe ran without graphs. That the server runs the same GPU kernels is inferred.

#### A long prompt is cut into steps

The scheduler gives each step a budget of tokens. The `LLM` class on this GPU has a budget of 8,192 tokens (`engine/arg_utils.py:3066`, and the run), and the server has 2,048 (`:3067`). The engine computes a prompt above the budget in several prefill steps. For this model the scheduler also ends each of these steps at a block boundary of 576 positions (`v1/core/sched/scheduler.py:586`, `:652`). The engine stores a Gated DeltaNet state at such a boundary. In the run, a prompt of 32,768 tokens takes 5 steps of 8,064, 8,064, 8,064, 8,064, and 512 tokens, and `8,064 = 14 x 576`.

Each of these steps is a call with `T_new` below `T`: the queries of the step read the keys of all earlier steps from the cache. The pairs of all steps together are the `P (P + 1) / 2` pairs of one prefill, so `F_att` does not change. The server was not run for this note. That it cuts a prompt at 1,728 tokens (`3 x 576`) is inferred from the two code lines.

### Ideal against real

| The theory says | vLLM on the RTX 4090 does | Consequence |
|---|---|---|
| The operator starts with `q`, `k`, and `v`. | The model adds an RMSNorm of `q` and `k`, RoPE, and an output gate around it. Three Triton kernels and two matrix products are in the attention block. | The attention call is 13.7 ms of the 24.6 ms of the block at 8,192 tokens. A time of "the attention" must say which of the two it is ([experiment](#where-does-the-time-of-a-long-prompt-go-in-vllm)). |
| `k` and `v` are tensors `[H_kv, T, d_h]`. | The kernel reads a pool `[2373, 2, 576, 512]` through a block table. | The baseline needs a gather of the blocks before it can run on the data of the engine. The probe does this gather. |
| The baseline holds `M_s`. | The kernel returns only the output. | The engine has no limit of the prompt length from `M_s`. The [KV cache](../../kv_cache/doc/kv_cache.md) pool is the limit. |
| The output is one exact number. | The kernel and the baseline agree within 0.31 % of the largest output, and 82 % to 85 % of the `bfloat16` outputs are equal. | Two kernels that add the same terms in a different order differ in the last bits. A parity test in `bfloat16` needs a tolerance, not an exact match ([experiment](#does-the-baseline-match-the-attention-kernel-of-vllm)). |
| A prefill is one call with `P` queries. | A prompt above the budget runs as steps of 8,064 tokens. | `F_att` is the same. The kernel is called `6 x 33 = 198` times for 260,000 tokens. |
| A prefill runs at `R` = 168.4 TFLOPS. | The kernel reaches 125.7 TFLOPS at 8,192 tokens and 141.9 at 260,000. | The time is 1.19 to 1.34 times `F_att / R` above 8,192 tokens. At 2,048 tokens it is 2.0 times. |
| A decode step reads `M_att` at `BW` = 955 GB/s. | The kernels read at 864 GB/s at a context of 260,003 tokens, and at 458 GB/s at 8,195. | The kernel time is 1.10 times the floor at the full context and 2.1 times at 8,195 tokens. A short context pays a fixed time of about 0.06 ms for 6 layers. |
| The attention is `F_att / (F_att + matrix work)` of a prefill: 6.8 % at 8,192 tokens, 70 % at 260,000. | The attention call is 7.4 % of the model time at 8,192 tokens and 68 % at 260,000. | The count of "Cost" predicts where the time of a long prompt goes. Above about 112,000 tokens, a faster attention kernel helps a prefill more than a faster GEMM. |
| The attention is a small part of a short prefill. | At 2,048 tokens the kernel takes 1.25 ms. | The [inference basics](../../inference_basics/doc/inference_basics.md#where-does-the-time-of-a-step-go) note has 7.9 ms of a TTFT at 2,048 tokens that the matrices do not explain. The attention kernel explains 1.25 ms of them. The probe ran without CUDA graphs, so this compares two run modes. |

## Experiment

### Setup

| Code | Claim that it checks | Command, from the repository root |
|---|---|---|
| `../src/attention.py` | the baseline: the formula of "Mechanism" in plain tensor operations, and the example by hand | `uv run python -m topics.attention.src.attention` |
| `../src/cost.py` | the formulas of "Cost": `F_pair`, `F_att`, `M_att`, `M_s`, the two intensities, the floors | `uv run python -m topics.attention.src.cost` |
| `../src/sweep.py` | the time and the peak memory of the baseline and of a library kernel, in prefill and in decode, with the GPU kernels of each | below |
| `../src/engine_parity.py` | the baseline gives the output of an engine kernel on the tensors that a probe saved | below |
| `../test/` | 22 tests. `test_attention.py` checks the baseline against the example, against the formula as loops, against the library, and against one saved call of vLLM (`data/vllm_layer3_decode.pt`). It also checks that a decode step and a prefill step give the rows of one prefill. `test_cost.py` checks the counts by hand and against the cost model of inference basics. | `uv run pytest topics/attention` |
| `../../../engines/vllm/src/probe_attention.py` | the backend of each layer in vLLM, the arguments of one attention call, the time of each part of a step, and the GPU kernels | below |

`cost.py` and `sweep.py` use `../../inference_basics/src/cost.py` for the shape of the model and for the matrix work, and `../../inference_basics/src/roofs.py` for the timing of a CUDA graph. The environment of all runs:

| Item | Value |
|---|---|
| Date of the runs | 2026-12-13 |
| Machine | AMD Ryzen 9 9950X, 121 GiB DRAM, 2 x NVIDIA GeForce RTX 4090 (24,564 MiB each) |
| GPU | GPU 1 (`CUDA_VISIBLE_DEVICES=1`), no other process on it, power limit 450 W |
| Our code | the root environment: Python 3.12, torch 2.15.0+cu132 (CUDA 13.2) |
| vLLM | `v0.35.0` at `4cc0dd4cb9`, torch 2.14.0+cu130 |
| Model of the probe | `Qwen/Qwen3.5-2B` at revision `15852e8c16360a2fea060d615a32b45270f8a8fc`, `bfloat16` |
| Shape of the sweep | one layer with `H = 8`, `H_kv = 2`, `d_h = 256`, random `bfloat16` values, seed 0 |
| Library kernel | `torch.nn.functional.scaled_dot_product_attention` with `is_causal` and `enable_gqa` |
| GPU timing of the sweep | the median of 20 replays of one CUDA graph. In decode, the graph holds a ring of key-value tensors of at least 800 MiB, with 2 to 64 tensors. A time is the time of the ring divided by its length. |
| Peak memory | `torch.cuda.max_memory_allocated` of one call without a graph, less the memory before the call |
| Roofs | `R` = 168.4 TFLOPS for `bfloat16` products and `BW` = 955 GB/s, both measured in the [GEMM](../../gemm/doc/gemm.md#where-is-the-ridge-of-the-rtx-4090) note |
| Raw output | `videos/attention/artifacts/` next to this note, written by `capture.sh` of that directory. Git ignores it, so the values are in this note. The commands below write to `archive/attention/`, which git also ignores: `mkdir -p archive/attention`. |

The sweeps are experiments of a note, not a baseline. They have no profile record. An earlier run of the same commands on the same day gave the same kernels. Each time of the sweep was within 4 %, and each kernel time of the probe within 1 %. The wrapper times of the model and of the attention were within 5 %. The small write times changed more, up to 23 % for the longest prompt (11.8 ms and 14.6 ms). The torch profiler prints `USDT` lines on this machine, and the commands remove them with `grep -v USDT`.

### Does the baseline compute the formula?

**Purpose.** Each later experiment compares a kernel with the baseline. So the baseline must be right, by more than one independent path. "Mechanism" also says that a decode step is the last row of a prefill.

**Prediction.** The example gives the weights `[1]`, `[1/3, 2/3]`, `[1/7, 2/7, 4/7]` and the outputs of the table. In `float32` the baseline and the library agree within the rounding of `float32`, about 1e-6. In `bfloat16` they differ in about the third digit, because a `bfloat16` number has 8 significant bits.

**Command.**

```bash
uv run python -m topics.attention.src.attention
uv run pytest topics/attention
CUDA_VISIBLE_DEVICES=1 uv run python -m topics.attention.src.sweep --out archive/attention/sweep.json 2>&1 \
  | grep -v USDT > archive/attention/sweep.txt
sed -n '1,/^2\. /p' archive/attention/sweep.txt
```

**Outcome.** The script prints the weights and the outputs of "Mechanism", the decode row `[3, 6, 12, 0]`, and `[4.2, 8.4, 8.4, 0]` without the mask. The 22 tests pass. Part 1 of the sweep compares both paths with the baseline in `float64`, for 1,024 tokens, as a part of the largest output:

| Data type | Baseline | Library kernel |
|---|---|---|
| `float32` | 6.07e-07 | 7.83e-07 |
| `bfloat16` | 4.36e-03 | 2.33e-03 |

One step of a `bfloat16` number is `2^-8` to `2^-7` of its value, 0.39 % to 0.78 %. Both paths are inside one step. The baseline is the less exact one. It rounds each score to `bfloat16` before the softmax. The library kernel very probably keeps the scores at a higher precision. This is inferred from the two differences, not read in the kernel.

### What does the score matrix cost in a prefill?

**Purpose.** "Why it exists" says that the baseline fails because of `M_s`. It also says that a kernel without the matrix is smaller and faster. The experiment gives both numbers and the point of the failure.

**Prediction.** The peak memory of the baseline is at least `M_s`: 1 GiB at 8,192 tokens. It fails between 16,384 tokens (4 GiB) and 32,768 tokens (16 GiB) if it holds more than one matrix. The memory of the library kernel grows with `P`, not with `P^2`. The baseline computes all `P^2` pairs and the library only the allowed half, so the baseline takes at least 2 times as long.

**Command.** Part 2 and part 4 of the sweep of the experiment above.

```bash
sed -n '/^2\. /,/^3\. /p' archive/attention/sweep.txt
sed -n '/^4\. /,$p' archive/attention/sweep.txt
```

**Outcome.** One layer, `P` queries over `P` keys. The rate of the baseline counts `P^2` pairs, and the rate of the library counts `P (P + 1) / 2` pairs.

| `P` | `M_s` (MiB) | Baseline (ms) | Baseline peak (MiB) | Baseline rate (TFLOPS) | Library (ms) | Library peak (MiB) | Library rate (TFLOPS) | Baseline / library |
|---|---|---|---|---|---|---|---|---|
| 256 | 1 | 0.023 | 11 | 23.1 | 0.015 | 9.0 | 17.5 | 1.51 |
| 512 | 4 | 0.044 | 18 | 48.8 | 0.031 | 18.1 | 35.0 | 1.43 |
| 1,024 | 16 | 0.122 | 44 | 70.6 | 0.070 | 20.1 | 61.7 | 1.75 |
| 2,048 | 64 | 0.835 | 144 | 41.2 | 0.211 | 8.1 | 81.5 | 3.96 |
| 4,096 | 256 | 3.441 | 536 | 39.9 | 0.637 | 16.1 | 107.8 | 5.40 |
| 8,192 | 1,024 | 13.406 | 2,112 | 41.0 | 2.037 | 32.3 | 135.0 | 6.58 |
| 16,384 | 4,096 | 53.689 | 8,448 | 41.0 | 7.494 | 64.5 | 146.7 | 7.16 |
| 32,768 | 16,384 | out of memory | | | 29.005 | 129.0 | 151.6 | |

- **The memory.** The peak of the baseline is two score matrices and the mask of `P x P` bytes: `2 x 1,024 + 64 = 2,112` MiB at 8,192 tokens. Each operation of the baseline reads one matrix and writes a new one. At 32,768 tokens it needs 33 GiB and fails. A baseline that changes one matrix in place would run 32,768 tokens in 16 GiB and fail at 65,536. The peak of the library kernel from 2,048 tokens is the output alone, `P x 4,096` bytes.
- **The time.** The profiler gives the kernels of one call at 8,192 tokens. The baseline runs 5 large kernels for 11.151 ms. The two matrix products take 1.994 ms and 1.607 ms. The division, the mask, and the softmax take 2.316 ms, 2.904 ms, and 2.327 ms. Each of these three reads 1 GiB and writes 1 GiB. That is 2.3 ms at the copy rate of the GPU, 920 GB/s in the GEMM note. So 68 % of the time of the baseline moves the score matrix through the memory, and a faster arithmetic does not help. The library runs one kernel, `pytorch_flash::flash_fwd_kernel`, for 2.031 ms. The name shows that torch has its own build of FlashAttention.
- **The cache of the GPU.** The rate of the baseline is 70.6 TFLOPS at 1,024 tokens and 41 TFLOPS from 2,048 tokens. The score matrix has 16 MiB and then 64 MiB. The [GEMM](../../gemm/doc/gemm.md#does-a-benchmark-of-one-matrix-measure-the-global-memory) note found that the cache of this GPU holds 48 MiB and not 96 MiB. So the fall is very probably the point where the matrix leaves the cache (inferred).
- **The roof.** The library kernel reaches 151.6 TFLOPS at 32,768 tokens, 0.90 of `R`. Its rate still grows with `P`. Below 1,024 tokens the two paths are within 2 times of each other, and both are far from the roof.

### Is a decode step bound by the read of the keys and the values?

**Purpose.** "Cost" says that a decode step has 4 FLOP per byte, so its time floor is `M_att / BW`. The experiment checks the floor and gives the distance of two implementations to it.

**Prediction.** For one layer, the floor is `2,048 x T / 955e9` seconds: 2.2 µs at 1,024 keys and 562.2 µs at 262,144 keys. The score matrix of a decode step is small (`8 x T` numbers), so the baseline has no memory problem and must be near the library. Both are near the floor for a long context. A short context shows the fixed time of the kernels.

**Command.** Part 3 and part 4 of the same sweep.

```bash
sed -n '/^3\. /,/^4\. /p' archive/attention/sweep.txt
sed -n '/decode T/,$p' archive/attention/sweep.txt
```

**Outcome.** One layer, 1 query over `T` keys. The rate is the bytes of the keys and the values divided by the time.

| `T` | Keys and values (MiB) | Ring | Baseline (µs) | Baseline (GB/s) | Library (µs) | Library (GB/s) | Floor (µs) | Library / floor |
|---|---|---|---|---|---|---|---|---|
| 1,024 | 2 | 64 | 19.6 | 107 | 10.9 | 192 | 2.2 | 4.95 |
| 4,096 | 8 | 64 | 38.3 | 219 | 22.6 | 371 | 8.8 | 2.57 |
| 16,384 | 32 | 25 | 122.8 | 273 | 57.0 | 589 | 35.1 | 1.62 |
| 65,536 | 128 | 7 | 448.5 | 299 | 166.7 | 805 | 140.5 | 1.19 |
| 262,144 | 512 | 2 | 1,741.8 | 308 | 606.0 | 886 | 562.2 | 1.08 |

The library kernel is at 1.08 times the floor at the full context, and its rate of 886 GB/s is near `BW`. So the prediction of the floor holds. The prediction for the baseline does not hold: it is 2.9 times slower at the full context and reads at 308 GB/s. The profiler shows the cause. The product of the queries with the keys takes 0.296 ms for 256 MiB, which is the bandwidth. The product of the weights with the values takes 1.385 ms for the other 256 MiB, in a kernel with the name `cutlass::Kernel2`. That product has 4 rows of weights and a matrix of `262,144 x 256` values in each group. The library selects a kernel that reads this shape at 194 GB/s. The reason is not known. The library path runs two kernels, `pytorch_flash::flash_fwd_splitkv_kernel` (0.577 ms) and `flash_fwd_splitkv_combine_kernel` (0.032 ms).

A decode step with a context of 1,024 tokens costs about 11 µs in one layer, 5 times the floor. That time is fixed cost of the two kernels, not a read.

### Which backend and which kernel does vLLM run?

**Purpose.** The vLLM part says which backend each layer gets, which FlashAttention version this GPU gets, and which arguments one call has. The code has many branches. The run decides.

**Prediction.** From the priority list and the version function: `FLASH_ATTN` with FlashAttention 2 for the 6 full-attention layers. The prompt step has 26 queries, and each decode step has 1. The cache holds 26 and then 27 positions.

**Command.** The probe starts the engine in its own process, without CUDA graphs, and it changes no code of vLLM. It takes about 1 minute, and it takes almost all memory of GPU 1 in that time. Parts 3 and 4 run prompts up to 260,000 tokens. Parts 1 and 2 are the first lines.

```bash
CUDA_VISIBLE_DEVICES=1 VLLM_ENABLE_V1_MULTIPROCESSING=0 engines/vllm/env/.venv/bin/python \
  engines/vllm/src/probe_attention.py --save-dir archive/attention > archive/attention/probe_attention_full.log 2>&1
grep PROBE archive/attention/probe_attention_full.log > archive/attention/probe_attention.txt
grep -E "PROBE [12]" archive/attention/probe_attention.txt
```

**Outcome.**

```
PROBE 1 backend GDN_ATTN: 18 layers (0 1 2 4 5 6 8 9 10 12 13 14 16 17 18 20 21 22)
PROBE 1 backend FLASH_ATTN: 6 layers (3 7 11 15 19 23)
PROBE 1 FlashAttentionImpl: FlashAttention version 2, heads 8, kv heads 2, head size 256, scale 0.0625
PROBE 1 device NVIDIA GeForce RTX 4090, capability (8, 9)
PROBE 1 Qwen3NextAttention: qkv_proj [5120, 2048], fused split, norm, and RoPE True, fused output gate True
PROBE 1 token budget of one step 8192, block size 576, aligned prefill split True
PROBE 2 prompt tokens 26, new tokens 6, attention calls of layers.3.self_attn.attn: 6
PROBE 2 step 1: query [26, 8, 256] bfloat16, kv_cache [2373, 2, 576, 512], seq_lens [26], block_table [1, 456], causal True, max_query_len 26, max_num_splits 0, scale 0.0625
PROBE 2 step 2: query [1, 8, 256] bfloat16, kv_cache [2373, 2, 576, 512], seq_lens [27], block_table [1, 456], causal True, max_query_len 1, max_num_splits 0, scale 0.0625
```

The prediction holds. Layer 3 gets 6 calls for 6 new tokens: one prompt step and 5 decode steps. The pool has 2,373 blocks in this run. The count depends on the free memory of the GPU at the start, and the [KV cache](../../kv_cache/doc/kv_cache.md) note saw 2,298 blocks. The block table has 456 columns, the blocks of a request at the full context (`262,144 / 576`, rounded up).

### Does the baseline match the attention kernel of vLLM?

**Purpose.** The vLLM part says that the kernel computes the operator of "Mechanism", with the norm, RoPE, and the gate outside it. If that is true, the baseline gives the output of the kernel from the same `q`, `k`, and `v`.

**Prediction.** The same difference as between the baseline and the library in `bfloat16`: a few thousandths of the largest output. Not each output is equal, because the two paths add in a different order.

**Command.** With `--save-dir`, the probe of the experiment above saves two calls of layer 3. A file holds the queries, the keys and the values that the probe gathers from the blocks of the request, and the output of the kernel. The script runs the baseline in `float64` on them. It imports no engine.

```bash
uv run python -m topics.attention.src.engine_parity archive/attention/vllm_layer3_step1.pt \
  archive/attention/vllm_layer3_step2.pt
```

**Outcome.**

| Call | `T_new` | `T` | Largest difference, as a part of the largest output | Outputs that are equal after rounding to `bfloat16` |
|---|---|---|---|---|
| prompt step | 26 | 26 | 1.99e-03 | 84.63 % |
| first decode step | 1 | 27 | 3.14e-03 | 82.42 % |

The kernel of vLLM computes the operator of this note. The differences are inside one `bfloat16` step. The file of the decode step is in the repository as `../test/data/vllm_layer3_decode.pt` (65,985 bytes), and a test compares the baseline with it. The test accepts a largest difference below `2^-7` of the largest output and more than 75 % equal outputs. So the test suite checks the baseline against the engine without the engine.

### Where does the time of a long prompt go in vLLM?

**Purpose.** "Cost" predicts the part of a prefill that is attention, and the floor of a decode step at a long context. The experiment measures both in the engine. It also answers two open points of [inference basics](../../inference_basics/doc/inference_basics.md#ideal-against-real): the time of a prefill outside the matrices, and the growth of TPOT with the context.

**Prediction.** The attention is `F_att / (F_att + P x F_tok + F_head)` of the work of a prefill: 1.8 % at 2,048 tokens, 6.8 % at 8,192, 22.7 % at 32,768, 54.0 % at 131,072, and 69.9 % at 260,000. This is a part of the time only if the attention kernel and the matrix products run at the same rate. In decode, the kernels of 6 layers need at least `12,288 x T / 955e9` seconds: 0.105 ms at 8,195 tokens and 3.35 ms at 260,003.

**Command.** Parts 3 and 4 of the probe output of the experiment above. Each prompt has its own random token ids, so the prefix cache of the engine has no part of it. `--max-tokens` is 6: one prompt, then 5 decode steps.

```bash
grep -E "PROBE [34]" archive/attention/probe_attention.txt | cut -c1-160
```

**Outcome.** Part 3 times each part of a step with a wrapper from outside, with `torch.cuda.synchronize` before and after the part. "Attention block" is `Qwen3NextAttention.forward` of the 6 layers. "Attention call" is `FlashAttentionImpl.forward` inside it, and "write" is `do_kv_cache_update`. The prefill columns are the sum over the prefill steps, in ms.

| `P` | Prefill steps | Model | MLP, 24 layers | Gated DeltaNet, 18 layers | Attention block | Attention call | Write | Attention call / model | Predicted |
|---|---|---|---|---|---|---|---|---|---|
| 128 | 1 | 13.359 | 3.080 | 7.380 | 1.440 | 0.378 | 0.127 | 2.8 % | 0.1 % |
| 512 | 1 | 16.873 | 6.436 | 7.236 | 1.686 | 0.504 | 0.130 | 3.0 % | 0.5 % |
| 2,048 | 1 | 45.242 | 23.966 | 14.294 | 4.678 | 1.666 | 0.209 | 3.7 % | 1.8 % |
| 8,192 | 1 | 184.710 | 94.445 | 58.375 | 24.571 | 13.655 | 0.446 | 7.4 % | 6.8 % |
| 32,768 | 5 | 896.750 | 380.747 | 238.138 | 247.959 | 203.509 | 1.765 | 22.7 % | 22.7 % |
| 131,072 | 17 | 5,769.979 | 1,521.726 | 936.790 | 3,187.056 | 3,006.468 | 7.268 | 52.1 % | 54.0 % |
| 260,000 | 33 | 17,202.913 | 3,028.568 | 1,863.982 | 12,058.732 | 11,694.810 | 14.611 | 68.0 % | 69.9 % |

Part 4 gives the time of the GPU kernels of the attention calls under the profiler, for all 6 layers. The rate is `F_att` divided by the kernel time.

| `P` | Prefill kernel (ms) | Rate (TFLOPS) | Kernel time / (`F_att / R`) | Decode kernels (ms per step) | Floor `M_att / BW` (ms) | Decode / floor | Rate (GB/s) |
|---|---|---|---|---|---|---|---|
| 128 | 0.072 | 5.6 | 29.9 | 0.061 | 0.002 | 36 | 26 |
| 512 | 0.203 | 31.8 | 5.29 | 0.066 | 0.007 | 10 | 96 |
| 2,048 | 1.252 | 82.4 | 2.04 | 0.088 | 0.026 | 3.3 | 286 |
| 8,192 | 13.125 | 125.7 | 1.34 | 0.220 | 0.105 | 2.08 | 458 |
| 32,768 | 201.671 | 130.9 | 1.29 | 0.571 | 0.422 | 1.35 | 705 |
| 131,072 | 3,003.914 | 140.6 | 1.20 | 2.018 | 1.687 | 1.20 | 798 |
| 260,000 | 11,704.885 | 141.9 | 1.19 | 3.696 | 3.346 | 1.10 | 864 |

The decode columns are the median of the 5 decode steps, at a context of `P + 3` tokens. The decode steps of the model as a whole take 7.142 ms after a prompt of 128 tokens and 11.101 ms after 260,000 tokens.

- **The prefill.** The count predicts the measured part within 2 points from 8,192 tokens. A prompt of 260,000 tokens takes 17.2 s in the model, and 11.7 s of them are the attention kernel. Below 2,048 tokens the measured part is larger than the predicted part. The attention call has a fixed time of about 0.4 ms in this run mode.
- **The kernel of vLLM against the roof.** The kernel reaches 141.9 TFLOPS at 260,000 tokens, 0.84 of `R`. At 32,768 tokens it reaches 130.9 TFLOPS, and the library kernel of torch reached 151.6 TFLOPS on one tensor of keys. The kernel of vLLM reads its keys through the block table, in steps of 8,064 tokens, and it is another build of FlashAttention. Which of these differences costs the 14 % is not measured.
- **The decode step.** At the full context the two kernels take 3.696 ms in each step, 1.10 times the floor. A decode step of the model grows by 3.96 ms between the two ends of the sweep, and the kernels grow by 3.64 ms. So the growth of a decode step with the context is the read of the keys and the values, as "Cost" says. At 260,003 tokens that read is one third of the step in this run mode.
- **The two open points.** The attention kernel takes 1.252 ms at 2,048 tokens. The inference basics note has 7.9 ms of the TTFT at 2,048 tokens outside the matrices and outside a fixed part. So the attention kernel is 16 % of that, and the other 84 % are not attention. The Gated DeltaNet block is the next candidate: it takes 14.3 ms at 2,048 tokens here, and this note did not split it. For TPOT, the decode kernels grow by 0.16 ms between a context of 131 and of 8,195 tokens. The server showed a growth of 0.22 ms. The read of the keys and the values at `BW` explains 0.10 ms, and the kernel is at 2.1 times that floor at this context.
- **The limits of the run.** The probe runs the engine without CUDA graphs, and each wrapper waits for the GPU. So a decode step takes 7.1 ms here, and the TPOT of the server is 4.59 ms. The kernel times of part 4 do not depend on the wrappers. The parts of part 3 are valid as parts of this run mode. The attention call without its kernels is 0.31 to 0.36 ms in a decode step: Python and the waits, for 6 layers.

### Check yourself

Answer first. Then run the command or read the section that gives the answer.

1. The example has the weights `1/7`, `2/7`, `4/7` for query 2. Change the last key to `[0, 4 ln 2, 0, 0]`. Which weights does query 2 get? Check with `example` and `full_attention` of `../src/attention.py`.
2. A model has `H = 16`, `H_kv = 16`, `d_h = 128`, `bfloat16`. How many FLOP per byte does its decode attention have? Is it more or less memory-bound than Qwen3.5-2B? `intensity` of `../src/cost.py` gives the answer for a `TextConfig`.
3. The baseline fails at 32,768 tokens with one layer. How many tokens can it run in `float32`? The table of the [prefill experiment](#what-does-the-score-matrix-cost-in-a-prefill) and `score_matrix_bytes` give the answer.
4. A prompt has 24,192 tokens. How many prefill steps does the `LLM` class of vLLM take, and how many times does the attention kernel run? Check with `--lengths 24192` of the probe.
5. A step serves 8 requests, each at a context of 32,768 tokens. How many bytes of keys and values do the decode kernels read, and what is the time floor? Compare with the read of the weights.
