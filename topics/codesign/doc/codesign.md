# Hardware-software codesign - Why Amazon Ergo has a sliding window in 48 of its 64 layers, and how that shape fits Trainium3

**Last Updated**: 2026-12-13
**Status**: theory, read in vLLM and llama.cpp, experiment
**Commits**: `vllm` at `4cc0dd4cb9`, `llama.cpp` at `1579b0254`

A company that owns a model, an inference stack, and a chip can select the shape of the model for the chip. Amazon released the open-weights model Ergo on 2026-12-01 and serves it on its own chip, Trainium3. Ergo has a context of 1,048,576 tokens. With full attention in each layer, the keys and the values of one such request need 128 GiB at 1 byte for each number. Ergo gives a sliding window of 512 tokens to 48 of its 64 layers, and only 16 layers read the whole context. This note counts what that shape saves and what it gives up. It then compares the shape with the published numbers of the chip and of one of its kernels. The last part reads how two engines hold the two kinds of layers.

The note has three legs: the model, the hardware, and the engine. The model leg is arithmetic on the `config.json` of Ergo. The hardware leg reads the AWS Neuron documentation and the open kernel library of the chip. We have no Trainium3, so no number of that leg is measured here. The engine leg reads vLLM and llama.cpp at their pins. Ergo needs 583 GiB of weights, so the experiment on our GPU uses gpt-oss-20b, a small model with the same two kinds of layers. One claim of the subject is an inference. Amazon says that it designed the model, the hardware, and the software together. No Amazon source names the sliding window as a choice for the chip. So the note says "fits", and it gives the evidence for each fit.

## Theory

Each statement of this part has one of four kinds. The table says how to read them.

| Kind | Source | State |
|---|---|---|
| computed | the fields of [`config.json`](https://huggingface.co/Amazon-FMR/Ergo/blob/6c3135eb42c8ef2ae46eb693e1a503f57432ff26/config.json) of `Amazon-FMR/Ergo` at revision `6c3135eb42` | checked by `../test/test_kv_budget.py` |
| sourced | the AWS Neuron documentation, read on 2026-12-13 (the site showed Neuron 2.33.1 and 2.34.0 on different pages) | not measured |
| read in code | `aws-neuron/nki-library` at commit `7c9c531` (2026-11-30), one day before the release of Ergo | not run |
| inferred | our reading of two sources together | keeps its hedge |

### Why it exists

A decoder keeps one key and one value for each token, in each layer and in each key-value head ([KV cache, Cost](../../kv_cache/doc/kv_cache.md#cost)). A decode step of a full-attention layer reads all of them ([Attention, Cost](../../attention/doc/attention.md#cost)). So the memory of a request and the read of each step both grow with the context length `T`.

The baseline is a stack with full attention in each layer. With the shape of Ergo it stores `64 x 2,048 = 131,072` bytes for each token, at 1 byte for each number. One request of 1,048,576 tokens then needs 128 GiB. One Trainium3 device has 144 GiB of memory (sourced, "The chip" below). The weights of Ergo take 626,061,868,552 bytes in 65 files, which is 583 GiB. So the cache of one long request would be 22 % of the size of the weights. A server would hold very few such requests.

The baseline also costs time. A decode step at that context reads the 128 GiB one time. At the memory bandwidth of one Trainium3 device, 4.7 TB/s, one read takes 29 ms. This is an estimate from two published numbers, not a measurement.

Ergo answers with a change of the model: most layers read only the newest 512 tokens. The rest of this part describes that shape and the chip, and then it puts the two side by side.

### Mechanism

| Symbol | Meaning | Type | Value for Ergo |
|---|---|---|---|
| `T` | the tokens of one request, the context length | integer | up to 1,048,576 |
| `w` | the window: the tokens that a sliding layer can read | integer | 512 |
| `L_g` | the count of global layers (full attention) | integer | 16 |
| `L_s` | the count of sliding layers (sliding-window attention) | integer | 48 |
| `H` | the query heads of one layer | integer | 64 |
| `H_kv` | the key-value heads of one layer | integer | 8 |
| `d_h` | the numbers of one head, the head dimension | integer | 128 |
| `b` | the bytes of one cached number | integer | 1 (FP8) or 2 (`bfloat16`) |
| `m` | the bytes of one token in one layer, `2 x H_kv x d_h x b` | integer | 2,048 at `b = 1` |
| `P_max` | the partitions of the on-chip buffer of a NeuronCore | integer | 128 |

**The attention stack of Ergo.** The table gives the fields of `config.json` that decide the cache. Each row is computed from the file.

| Field | Value | What it means |
|---|---|---|
| `num_hidden_layers` | 64 | 64 decoder layers |
| `global_attention_every_n_layers` | 4 | the layers 3, 7, ..., 63 are global: `L_g = 16`, `L_s = 48` |
| `local_attention_window` | 512 | `w` of the 48 sliding layers |
| `num_attention_heads`, `num_key_value_heads` | 64, 8 | grouped-query attention with 8 queries for each key |
| `head_dim` | 128 | `d_h`. `64 x 128 = 8,192` is `hidden_size`. |
| `max_position_embeddings` | 1,048,576 | the longest context, `2^20` tokens |
| `quantization_config.quant_method` | `mxfp4` | the weights have 4 bits, with one shared scale for each group of 32 numbers |

The file gives only the period 4. The converter of llama.cpp states which layers are global: layer `i` is a sliding layer when `(i + 1) % 4 != 0` (`conversion/ergo.py:56`). Its comment at `:53` also says that the global layers have no position encoding, and that the sliding layers use RoPE.

**What each kind of layer keeps.** A global layer keeps the rows of each token. A sliding layer keeps only the rows of its window, because no later query can read an older row. The figure shows 8 layers of the stack along the layer axis and the tokens of one request along the token axis.

```text
layer   token 0 ......................................... token T-1
  0     . . . . . . . . . . . . . . . . . . . . . . . . . [ w rows ]   sliding
  1     . . . . . . . . . . . . . . . . . . . . . . . . . [ w rows ]   sliding
  2     . . . . . . . . . . . . . . . . . . . . . . . . . [ w rows ]   sliding
  3     [ T rows .................................................. ]   global
  4     . . . . . . . . . . . . . . . . . . . . . . . . . [ w rows ]   sliding
  5     . . . . . . . . . . . . . . . . . . . . . . . . . [ w rows ]   sliding
  6     . . . . . . . . . . . . . . . . . . . . . . . . . [ w rows ]   sliding
  7     [ T rows .................................................. ]   global
```

**The rest of a layer.** Layer 0 has one dense MLP. The layers 1 to 63 have 256 experts, and a router selects 8 of them for each token (`num_experts`, `num_experts_per_tok`). One more expert runs for each token. An expert computes `relu(x W_up)^2 W_down`, and its output has its own RMSNorm (`moe_expert_output_rms_norm`). The attention is the subject of this note. The experts matter in one place only: an engine needs a kernel for them ("vLLM" below).

**The chip.** Trainium3 is the fourth generation of the AWS chips for machine learning. A kernel for it is written in NKI, the Neuron Kernel Interface. Each row is sourced.

| Fact | Value | Source |
|---|---|---|
| Cores and memory | 8 NeuronCores. 4 HBM stacks with 144 GiB and 4.7 TB/s for the device. | [Trainium3 Architecture Guide](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/architecture/trainium3_arch.html) |
| On-chip buffers | Each core has the buffer SBUF with 32 MiB and the buffer PSUM with 2 MiB. SBUF has 128 partitions (`P_max`). | the same guide, and `attention_mxfp8_tkg.py:110` of the kernel library |
| Matrix products | The Tensor Engine is a grid of `128 x 128` elements. It gives 315 TFLOPS for MXFP8 and MXFP4 inputs and 79 TFLOPS for `bfloat16`, so the 4-bit and 8-bit formats run 4 times faster. | the same guide |
| Data movement | DMA engines move data between HBM and SBUF. A transfer needs at least 2 KiB for each partition to come near the peak bandwidth. Below 256 bytes the fixed cost of a transfer dominates. | [DMA bandwidth guide](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/deep-dives/nki-dma-bandwidth-guide.html) |
| Shapes | The compiler makes programs with fixed tensor shapes. For requests of different lengths, the vLLM plugin of Neuron compiles one program for each size (a bucket) and selects the smallest bucket that fits. | [vLLM Neuron features guide](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/vllm-neuron/docs/guides/features-guide.html) |

MXFP8 and MXFP4 are the microscaling formats of the Open Compute Project. A number has 8 or 4 bits, and each group of 32 numbers shares one 8-bit scale.

**One kernel of the chip.** The kernel library has a decode attention for an MXFP8 KV cache, `attention_mxfp8_tkg` ([source at the commit](https://github.com/aws-neuron/nki-library/blob/7c9c5314a94c4e78c706d62c0237f6bfbcd8df3e/src/nkilib_src/nkilib/experimental/attention_mxfp8/attention_mxfp8_tkg.py), [API page](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/library/api/attention-mxfp8-tkg.html)). It is in the `experimental` part of the library. Its docstring (`:15` to `:31`) cuts the cache of one request into three sizes:

| Unit | Tokens | Layout | Why this size |
|---|---|---|---|
| block | 128 | `[32, 160]` numbers of 4 bytes: 32 partitions, 128 data columns and 32 scale columns. 20,480 bytes, of which `128 x 128 = 16,384` bytes are data. | one operand of the MX matrix product. The kernel sets the tokens of a block to `d_h` (`:170`). |
| fold | 512 | 4 blocks, one below the other | `4 x 32 = 128` partitions: a fold fills `P_max` |
| chunk | 2,048 | 4 folds side by side | one iteration of the running softmax. One DMA transfer loads a chunk (`:665`). |

The kernel accepts only some shapes. It stops when the head dimension is not 128 (`:853`). It stops when the count of query heads is not 32 or 64 (`:151`). It stops when a step has a count of new tokens other than 1, 2, 4, or 8 (`:152`). The bucket must be a multiple of 2,048 tokens (`:243`). The API page says more narrowly that the count of query heads must be 64.

**Where the shape of Ergo meets the chip.** Each row has one fact of the model and one fact of the chip or the kernel. The last column says how strong the link is.

| Shape of Ergo | Chip or kernel | Kind of the link |
|---|---|---|
| `d_h = 128` | The kernel accepts only a head dimension of 128. A block has `d_h` tokens, and `P_max` is 128. | read in code. gpt-oss-20b has the same 64 query heads but `d_h = 64`, and it fails this condition (`../src/trainium3.py`). |
| `H = 64` | The kernel accepts 32 or 64 query heads. | read in code |
| 8 draft tokens for each step: the draft model `Amazon-FMR/Ergo-dspark` has `block_size` 8 | The kernel accepts 1, 2, 4, or 8 new tokens. `64 x 8 = 512` query rows are 4 tiles of 128 rows (`:146`). | read in code |
| weights in MXFP4, cache in FP8 | The matrix product of the chip runs these formats 4 times faster than `bfloat16`. | sourced |
| `w = 512` | A fold has 512 tokens and fills the 128 partitions. | inferred. The two numbers are equal. We did not find the kernel that serves the sliding layers of Ergo. |
| 48 layers keep at most 512 rows, at each context length | Programs have fixed shapes, with one program for each bucket. | inferred. A sliding layer has the same cache shape in each bucket. |
| a global layer reads whole blocks, in order | A chunk load brings `4 x 640 = 2,560` bytes to each partition, above the 2 KiB of the DMA guide. One token of one head is only 128 bytes. | computed from the docstring and the guide. A design that selects single tokens needs a gather of 128-byte rows, below the 256 bytes of the guide. |

The kernel library also shows the opposite case. For Gemma 4, the stock attention kernel does not fit the sliding layers. Their read frame of 1,280 tokens at a block length of 16 gives 80 blocks, which is not a multiple of `P_max`. The stock kernel would then shrink the blocks to 2 tokens. The library has a fork of the kernel for this one model ([`models/gemma4/README.md`](https://github.com/aws-neuron/nki-library/blob/7c9c5314a94c4e78c706d62c0237f6bfbcd8df3e/src/nkilib_src/nkilib/models/gemma4/README.md), read in code). So a shape that the chip did not expect costs a kernel of its own.

**What Amazon says, and what it does not say.** Amazon writes: "Ergo's speed comes from co-designing the model, hardware, and software" ([aboutamazon.com](https://www.aboutamazon.com/amazon-ergo)). The same page gives over 400 output tokens per second on Trainium3. That is a number of Amazon, not measured here. No Amazon source that we found names the window, the head dimension, or the count of heads as a choice for the chip. The kernel at the commit of 2026-11-30 does not name Ergo. So the table above shows that the shape fits. It does not show why Amazon selected the shape.

### Cost

**Memory.** A global layer keeps `T` rows of `m` bytes, and a sliding layer keeps at most `w` rows. The cache of one request is:

$$M(T) = L_g \cdot T \cdot m + L_s \cdot \min(T, w) \cdot m, \qquad m = 2 \cdot H_{kv} \cdot d_h \cdot b$$

For Ergo at `b = 1`, `m = 2 x 8 x 128 x 1 = 2,048` bytes. The first term is `16 x 2,048 = 32,768` bytes for each token. The second term stops at `48 x 512 x 2,048` bytes, which is 48 MiB. The table gives `M(T)` next to the baseline `64 x T x m` ([experiment](#how-many-bytes-does-the-cache-of-ergo-need-at-one-million-tokens)).

| `T` | Baseline, 64 global layers | Global part, 16 layers | Sliding part, 48 layers | `M(T)` | Ratio |
|---|---|---|---|---|---|
| 512 | 0.062 GiB | 0.016 GiB | 48 MiB | 0.062 GiB | 1.000 |
| 4,096 | 0.500 GiB | 0.125 GiB | 48 MiB | 0.172 GiB | 2.909 |
| 32,768 | 4.000 GiB | 1.000 GiB | 48 MiB | 1.047 GiB | 3.821 |
| 131,072 | 16.000 GiB | 4.000 GiB | 48 MiB | 4.047 GiB | 3.954 |
| 1,048,576 | 128.000 GiB | 32.000 GiB | 48 MiB | 32.047 GiB | 3.994 |

The ratio goes to `64 / 16 = 4` for a long context. A short request saves nothing, because each layer still holds each token. The vLLM post on Ergo gives the same factor. Only 16 layers store the long-range rows. So the storage at 1M tokens is 4 times smaller than for a stack of global layers ([vLLM, 2026-12-01](https://vllm.ai/blog/2026-12-01-amazon-ergo)).

**The read of a decode step.** A decode step reads the rows that its layers keep. At 1,048,576 tokens that is 32.047 GiB in place of 128 GiB. At 4.7 TB/s, one read takes 7.32 ms in place of 29.24 ms. Both times are estimates: bytes divided by the published bandwidth of one device. A real server shares the heads of a layer between devices, and it reads the weights of the experts in the same step.

**On one device.** 32.047 GiB is 22.3 % of the 144 GiB of one Trainium3 device, and 128 GiB is 88.9 %. So four requests of 1M tokens fit in the memory of one device with the window, and one request fits without it. The weights need more than 4 devices in both cases.

**What the window gives up.** The saving has a price in the model and a limit in the memory.

- A sliding layer cannot read a token that is more than 512 positions back. A fact from the start of a long context reaches a new token only through the 16 global layers. Amazon publishes no study of this cost that we found.
- The global part still grows with `T`. 32 GiB for one request is large, and the 4 is a constant factor. A design that compresses or selects the rows of the global layers can go below it ("Variants and trade-offs").
- The saving exists only when the engine frees the rows that left the window ("Ideal against real").

### Variants and trade-offs

The [attention note](../../attention/doc/attention.md#variants-and-trade-offs) has the map of the variants that lower the factor `T`. The table repeats three of them from the side of the engine and of the chip. It says what a request keeps, and what an engine needs for it.

| Design | Rows of one request | What an engine and a chip need | Evidence at our pins |
|---|---|---|---|
| full attention in each layer (the baseline) | `T` rows in each layer | one kernel for one shape of cache | the default path of both engines |
| sliding layers between global layers (Ergo 3:1 with `w = 512`, gpt-oss 1:1 with `w = 128`, Gemma 4 31B 5:1 with `w = 1,024`) | `T` rows in the global layers, `w` rows in the others | the same attention kernel with a second mask, and a cache manager that frees old blocks | vLLM: `SlidingWindowManager`. llama.cpp: `llama_kv_cache_iswa`. |
| compressed or sparse attention (e.g. DeepSeek-V4) | fewer rows, or smaller rows, in each layer. The paper gives 10 % of the KV cache of DeepSeek-V3.2 at 1M tokens ([abstract](https://arxiv.org/abs/2606.19348)). | new kernels for the selection and the gather, and a cache manager for each new layout | vLLM: `benchmarks/kernels/benchmark_hisparse_gather.py`, `benchmark_sparse_mla_decode_bf16.py`, and the `HiSparse` managers of `single_type_kv_cache_manager.py:2923` |
| linear attention with a state (e.g. the Gated DeltaNet layers of Qwen3.5-2B) | one state of fixed size in each layer | a kernel for the state update, and a copy of the state for each draft token that can be rejected | vLLM: `benchmarks/kernels/benchmark_gdn_chunk.py`, and `num_speculative_blocks` of `MambaManager` (`:1865`) |

The first two rows use one attention operator. The last two rows change the operator, so each needs kernels on each chip. This is the trade of Ergo. It keeps the standard operator, which each engine and each chip already runs. It accepts a larger cache than the designs of the last two rows. The kernel library of Trainium has experimental kernels for the other designs also (`experimental/sparse_attention_indexer`, `experimental/gdn`, `experimental/mla`), so the chip does not exclude them.

Google is a second witness for the memory argument, not for the chip argument. The Gemma 3 report puts 5 local layers between two global layers. Its reason is that the memory of the KV cache grows too fast with a long context ([Gemma 3 report](https://arxiv.org/abs/2503.19786)). The Gemma 4 report keeps the ratio 5:1 for the same reason ([Gemma 4 report](https://arxiv.org/abs/2607.02770)). Neither report names a chip. We found no Google source that links the window to the TPU.

A closing remark, as an opinion. A company that owns the model, the engine, and the chip can move a cost between the three. Amazon moved the cost of a long context into the model, with a window. A company without its own chip must take the kernels of the chip vendor as given. Apple also owns the three parts, for a device and not for a server. The same question applies there: which model shape makes the memory and the data movement of the chip simple?

## Implementation in Inference Engines

The two engines differ at their pins. llama.cpp `v1.1.1` has the model Ergo. vLLM `v0.35.0` has no model class for Ergo: `git grep "class Ergo"` finds nothing at the pin. The vLLM post describes the support in a container image of the release day, which is later than our pin. So the vLLM part reads the mechanism for sliding layers with gpt-oss-20b, a model of the pin with the same two kinds of layers. Its example is one request of 65,536 tokens.

| | Ergo | gpt-oss-20b |
|---|---|---|
| Layers | 64: 48 sliding, 16 global | 24: 12 sliding (the even layers), 12 global |
| `w` | 512 | 128 |
| `H`, `H_kv`, `d_h` | 64, 8, 128 | 64, 8, 64 |
| `m` in `bfloat16` | 4,096 bytes | 2,048 bytes |
| Weights | 583 GiB, MXFP4 | 12.8 GiB, MXFP4 |

### vLLM

#### Architecture

The mechanism lives in the module [Scheduler and KV cache manager](../../../engines/vllm/doc/architecture.md#scheduler-and-kv-cache-manager-vllmv1core) of the engine map. The model gives each attention layer a window or none. Each layer then asks for a manager class for its blocks. Layers with the same manager and block size form one KV cache group, and each group has its own block list for a request. All groups take their blocks from one pool.

```mermaid
flowchart LR
    layer["attention layer<br/>per_layer_sliding_window"] --> cfg["get_kv_cache_config()<br/>a spec and a manager class"]
    cfg --> g0["group 0<br/>SlidingWindowManager<br/>12 layers"]
    cfg --> g1["group 1<br/>FullAttentionManager<br/>12 layers"]
    g0 --> pool["BlockPool<br/>one pool for all groups"]
    g1 --> pool
    g0 -->|"blocks outside the window"| free["free_blocks()<br/>the entry becomes null_block"]
    free --> pool
```

#### Structure

```text
vllm/
├── model_executor/
│   ├── models/gpt_oss.py                    # the model: a window for each even layer
│   └── layers/attention/attention.py        # Attention: the window, the spec, the manager of one layer
├── v1/
│   ├── kv_cache_interface.py                # KVCacheGroup: the layers that share one block list
│   └── core/
│       ├── kv_cache_planning.py             # the groups from the layers, and the path without the hybrid manager
│       ├── single_type_kv_cache_manager.py  # one manager class for each kind of cache
│       └── block_pool.py                    # the free blocks and the null block
└── config/
    ├── cache.py                             # kv_cache_dtype_skip_layers
    └── vllm.py                              # the decision for the hybrid manager
```

#### A layer states its window

The model gives the window to each even layer: `sliding_window = config.sliding_window if self.layer_idx % 2 == 0 else None` (`vllm/model_executor/models/gpt_oss.py:180`). `Attention.__init__` stores it (`vllm/model_executor/layers/attention/attention.py:294`). `get_kv_cache_config` then selects the manager of the layer (`:658`). A layer with a window returns `SlidingWindowManager.layer_config(spec, sliding_window=...)` (`:738`). A layer without a window returns `FullAttentionManager.layer_config(spec)` (`:750`).

The run shows the result (`swa_blocks_hybrid.txt`, run and observed):

```text
PROBE group: {"group": 0, "manager": "SlidingWindowManager", "sliding_window": 128, "layers": 12, "block_size": 64, "page_size_bytes": 1572864, ...}
PROBE group: {"group": 1, "manager": "FullAttentionManager", "sliding_window": null, "layers": 12, "block_size": 64, "page_size_bytes": 1572864, ...}
```

A block of a group holds 64 tokens of its 12 layers: `12 x 64 x 2,048 = 1,572,864` bytes.

#### Blocks leave the window

Before the scheduler gives new tokens to a request, the manager frees the blocks that no later token can read. `SlidingWindowManager.get_num_skipped_tokens` returns `max(0, num_computed_tokens - self.num_retained_tokens)` (`vllm/v1/core/single_type_kv_cache_manager.py:1349`). The retained count is `sliding_window - 1` (`:1105`): the window counts the token of the query. `remove_skipped_blocks` divides the skipped tokens by the block size and rounds down (`:854`), so only whole blocks leave. `_remove_blocks_in_range` gives them back to the pool and puts the `null_block` in their place (`:795` to `:820`). The block list of the request keeps its length, so the attention kernel still gets a valid block table. The window keeps the null entries out of the result (inferred).

For the example, the last step has about 65,535 computed tokens. `65,535 - 127 = 65,408` tokens are skipped, which is 1,022 whole blocks. The request has 1,024 block entries, so 2 or 3 real blocks stay, by the exact position of the step. The run shows 3 at each context length.

The manager also bounds the blocks of a request before the request starts. `max_admission_blocks` returns `cdiv(num_tokens, block_size) + 1`, where `num_tokens` is the window less one plus the tokens in flight (`:1108` to `:1134`). The comment at `:1131` gives the reason for the `+ 1`: the window can start inside a block.

#### A draft token and the window

Speculative decoding computes rows for draft tokens, and the target model can reject them. In a layer with a KV cache, a rejected row costs nothing: the next step writes the same position again. The sliding manager needs only one more rule. `extra_retained_tokens` extends the old edge of the window, so that the manager does not free a block that a second pass still needs (`:1076` to `:1081`). A layer with a recurrent state is different. Its state is one tensor that each token changes, so a rejected token must be undone. `MambaManager` asks for `num_speculative_blocks` more state blocks for each request (`:1865`, `:1896`). This is the engine side of the trade in "Variants and trade-offs" (read in code, not run).

For Ergo, the vLLM post reports the speed with the draft model DSpark, which proposes 8 tokens for each pass. The speed of one user goes from 101.4 to 300.9 tokens per second on 8 B300 GPUs. This is a measurement of the vLLM project, on hardware that we do not have.

#### The cache format of each kind of layer

`CacheConfig.kv_cache_dtype_skip_layers` names layers that keep the full precision when the cache is quantized (`vllm/config/cache.py:296`). `Attention.__init__` accepts the value `sliding_window` there (`vllm/model_executor/layers/attention/attention.py:339`). The vLLM post uses this for Ergo on a GPU: FP8 in the 16 global layers, `bfloat16` in the 48 sliding layers. The sliding part then has 96 MiB in place of 48 MiB, which is still a constant.

#### The experts need a kernel of their own

The pin has an expert activation `RELU2` (`vllm/model_executor/layers/fused_moe/activation.py:29`) and a MoE backend with the name `deep_gemm_mega_moe` (`vllm/config/kernel.py:133`). The vLLM post says that the standard MoE kernels for SwiGLU experts cannot compute the experts of Ergo. The reasons are their `relu^2` and their RMSNorm for each expert. The post runs Ergo on that backend. We did not read which kernel serves Ergo, because the model class is not at the pin (inferred from the post). The point for this note: the attention of Ergo needed no new kernel in vLLM, and its experts did.

### llama.cpp

#### Architecture

llama.cpp builds one ggml graph for a model and holds the cache in cells. A model with sliding layers gets two caches: one for the global layers and one for the sliding layers. The second cache is small, and its size does not depend on the context. Nothing of this part was run: we have no GGUF file of Ergo.

#### Structure

```text
llama.cpp/
├── conversion/ergo.py            # the converter: the window, the pattern of the layers, the fields of the experts
└── src/
    ├── models/ergo.cpp           # the hyperparameters and the graph of Ergo
    ├── llama-hparams.cpp         # set_swa_pattern: which layers are sliding layers
    └── llama-kv-cache-iswa.cpp   # the two caches of a model with sliding layers
```

#### The model in one file

The converter writes the window and one flag for each layer (`conversion/ergo.py:55`, `:56`). The loader reads the window into `n_swa`, selects the standard window type, and loads the pattern with the period 4 (`src/models/ergo.cpp:20` to `:22`). The global layers get no RoPE: `hparams.rope_pattern = hparams.is_swa_impl` (`:25`). The graph normalizes the queries and the keys of each head before the attention (`:109`, `:110`). Layer 0 has a dense MLP with `LLM_FFN_RELU_SQR` (`:139` to `:145`). The other layers call `build_moe_ffn` with the same activation and with the norm of each expert (`:148` to `:161`). So llama.cpp also needed new graph code for the experts, and none for the attention.

#### Two caches

`llama_kv_cache_iswa` makes one cache for the layers without a window and one for the layers with a window (`src/llama-kv-cache-iswa.cpp:53` to `:67`). The first has the size of the context. The second has `GGML_PAD(min(size_base, n_swa + n_ubatch), 256)` cells for one sequence (`:73`). For Ergo with a batch of 512 tokens, that is `512 + 512 = 1,024` cells at each context length (computed from the line, not run). The option `--swa-full` gives the second cache the full size (`:76`).

### Ideal against real

| The theory says | vLLM at the pin (gpt-oss-20b) | Consequence |
|---|---|---|
| A sliding layer keeps `w` rows. | It keeps whole blocks: 3 blocks of 64 tokens for `w = 128`, so 192 rows. | `M(T)` is a lower bound. Add up to 2 blocks for each group. The test allows this margin. |
| The sliding part is constant during a request. | During a prefill, the group also holds the tokens in flight: the peak is 258 blocks at 65,536 tokens. | The server budgets 259 blocks for the sliding group. The capacity grows by 1.60, not by 2. |
| The window always saves memory. | Only the hybrid KV cache manager frees blocks. With `disable_hybrid_kv_cache_manager`, each layer keeps each token (`vllm/v1/core/kv_cache_planning.py:941`, `:698`). A platform without support has the same result (`vllm/config/vllm.py:2385`). | The model gives the chance, and the engine must take it. The Neuron documentation says that its vLLM plugin keeps the full allocation by default for such models ([KV cache analysis design](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/vllm-neuron/docs/design/accuracy/kv_cache_analysis_design.html), sourced). |
| One format for the whole cache, `b = 1`. | The format is set for each kind of layer (`kv_cache_dtype_skip_layers`). | The sliding part is small, so its precision is cheap. The formula takes one `b` for each kind. |
| llama.cpp: a sliding layer keeps `w` rows. | The second cache has `n_swa + n_ubatch` cells, padded to 256 (read in code). | The same margin as in vLLM: the window plus one batch. |

## Experiment

### Setup

| File | What it does | Claim that it checks |
|---|---|---|
| `../src/kv_budget.py` | reads the attention fields of a `config.json` and prints the bytes of the global part and of the sliding part | "Cost", Memory |
| `../src/trainium3.py` | holds the published numbers of Trainium3 and of the kernel with their sources, and checks a model shape against them | "Where the shape of Ergo meets the chip" |
| `../test/test_kv_budget.py` | compares the formula with values worked by hand and with the blocks that vLLM held | the two parts of `M(T)` |
| `../test/test_trainium3.py` | compares the tiling and the memory arithmetic with values worked by hand | the table of the fit |
| `../test/data/` | the fields of the two `config.json` files, and the two JSON outputs of the vLLM probe | |
| `../../../engines/vllm/src/probe_swa_blocks.py` | starts vLLM in the process of the script and sends one request for each context length. It counts the real blocks of the request in each group. | "Blocks leave the window" |

```bash
uv run pytest topics/codesign                      # 13 tests, no GPU
uv run python -m models.src.fetch gpt_oss_20b      # 13 GB into the Hugging Face cache, one time
bash topics/codesign/doc/videos/codesign/artifacts/capture.sh archive/codesign    # each experiment below, 55 s
```

`capture.sh` runs the commands of this part and saves each output. The raw files of the runs of this note are in `videos/codesign/artifacts/`, which git ignores. Their names are in the outcomes below.

### How many bytes does the cache of Ergo need at one million tokens?

**Purpose.** "Cost" claims a factor of 4 between a stack of global layers and the stack of Ergo. Does the formula give it from the fields of the file, and at which context does the saving start?

**Environment.** No device. The root environment on the study machine, 2026-12-13. The input is `../test/data/ergo_config.json`: the fields of `config.json` of `Amazon-FMR/Ergo` at revision `6c3135eb42c8ef2ae46eb693e1a503f57432ff26`.

**Command.**

```bash
uv run python -m topics.codesign.src.kv_budget
```

**Outcome.** Raw: `kv_budget_ergo.txt`. The script prints the table of "Cost". One token needs 2,048 bytes in one layer, 131,072 bytes in 64 global layers, and 32,768 bytes in the 16 global layers of Ergo. At 1,048,576 tokens the baseline needs 128.000 GiB and Ergo needs 32.047 GiB: a ratio of 3.994. At 512 tokens the ratio is 1.000, and at 4,096 tokens it is 2.909. So the window saves little for a short request and almost 4 times for a long one. `test_one_million_tokens_of_ergo` holds the values.

### Does the shape of Ergo meet the conditions of the Trainium3 kernel?

**Purpose.** "Where the shape of Ergo meets the chip" claims that the kernel `attention_mxfp8_tkg` accepts the attention shape of Ergo. It also claims that a similar model does not pass. Which conditions pass?

**Environment.** No device, and no Trainium3. The conditions are constants in `../src/trainium3.py`, each with its line in `aws-neuron/nki-library` at commit `7c9c531`. The memory and the bandwidth are from the Neuron documentation, read on 2026-12-13. The kernel itself did not run.

**Command.**

```bash
uv run python -m topics.codesign.src.trainium3
uv run python -m topics.codesign.src.trainium3 --model gpt_oss_20b --draft-tokens 1 --context 131072
```

**Outcome.** Raw: `trainium3_ergo.txt`, `trainium3_gpt_oss.txt`.

| Condition of the kernel | Ergo | gpt-oss-20b |
|---|---|---|
| head dimension `== 128` | 128, ok | 64, no |
| query heads in `(32, 64)` | 64, ok | 64, ok |
| new tokens of one step in `(1, 2, 4, 8)` | 8, ok | 1, ok |
| bucket a multiple of 2,048 | 1,048,576, ok | 131,072, ok |

Ergo passes the four conditions. gpt-oss-20b fails on the head dimension, and the library has other kernels for it (`models/gpt_oss/`). The script also prints the tiling. A block of 128 tokens has 20,480 bytes, a fold has 512 tokens, and a chunk load brings 2,560 bytes to each partition. For one request of 1,048,576 tokens it prints 22.3 % of one device and 7.32 ms for one read. For the baseline it prints 88.9 % and 29.24 ms. These values are arithmetic on published numbers. They show that the shape is accepted. They do not show a speed.

### Does vLLM hold a constant count of blocks for the sliding layers?

**Purpose.** "Blocks leave the window" claims that the sliding group of a request stops at a few blocks. It also claims that the global group grows by one block for each 64 tokens. Does a real request show both, and does `M(T)` give the bytes?

**Environment.** The study machine, GPU 1 (RTX 4090, 24,564 MiB, 17 MiB used before the run), 2026-12-13. vLLM `v0.35.0` at `4cc0dd4cb9`. `openai/gpt-oss-20b` at revision `6cee5e81ee83917806bbde320786a8fb61efebee`, with the cache in `bfloat16`. Settings: `max_model_len` 65,536, `gpu_memory_utilization` 0.92, no prefix caching, the engine in the process of the script. One request for each context length: `T - 8` prompt tokens and 8 new tokens.

**Command.**

```bash
HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=1 VLLM_ENABLE_V1_MULTIPROCESSING=0 engines/vllm/env/.venv/bin/python \
    engines/vllm/src/probe_swa_blocks.py --out archive/codesign/swa_blocks_hybrid.json 2>&1 | grep PROBE
```

Keep `HF_HUB_OFFLINE=1`. The repository has two other weight files (27.5 GB) that the catalog entry leaves out, and vLLM may download them without it. We did not try a start without it.

**Outcome.** Raw: `swa_blocks_hybrid.txt`, `swa_blocks_hybrid.json`, `swa_blocks_hybrid_full.log`. The model takes 13.8 GiB, and the pool has 3,632 blocks.

| `T` | Sliding group, blocks at the last step | Sliding group, peak | Global group, blocks | Sliding bytes | Global bytes | `M(T)` global |
|---|---|---|---|---|---|---|
| 256 | 3 | 4 | 4 | 4,718,592 | 6,291,456 | 6,291,456 |
| 1,024 | 3 | 16 | 16 | 4,718,592 | 25,165,824 | 25,165,824 |
| 4,096 | 3 | 64 | 64 | 4,718,592 | 100,663,296 | 100,663,296 |
| 16,384 | 3 | 256 | 256 | 4,718,592 | 402,653,184 | 402,653,184 |
| 65,536 | 3 | 258 | 1,024 | 4,718,592 | 1,610,612,736 | 1,610,612,736 |

The sliding group ends with 3 blocks at each length: 4.5 MiB. The formula gives `12 x 128 x 2,048 = 3,145,728` bytes, which is 2 blocks. The third block is the margin of "Ideal against real". The global group has exactly `T / 64` blocks, and its bytes equal the first term of `M(T)` (`test_formula_against_the_blocks_of_vllm`).

The peak column shows what the theory leaves out. A prompt up to 16,384 tokens holds all its blocks in the sliding group at one moment. The server computes a long prompt in steps of 8,192 tokens (`max_num_batched_tokens=8192` in the log). The peak of 258 blocks at 65,536 tokens is two such steps and the window. That two steps are in flight is our reading of the count, not a line of the log.

### What does the window give the server?

**Purpose.** "Ideal against real" claims that the saving needs the hybrid KV cache manager. How many bytes does one request hold without it, and how many requests does the same GPU memory admit in both cases?

**Environment.** The same as in the experiment above, with one more setting: `disable_hybrid_kv_cache_manager` True.

**Command.**

```bash
HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=1 VLLM_ENABLE_V1_MULTIPROCESSING=0 engines/vllm/env/.venv/bin/python \
    engines/vllm/src/probe_swa_blocks.py --no-hybrid --out archive/codesign/swa_blocks_full.json 2>&1 | grep PROBE
```

**Outcome.** Raw: `swa_blocks_full.txt`, `swa_blocks_full.json`, `swa_blocks_full_full.log`. The engine now has one group of 24 layers with `FullAttentionManager`, and a block has 3,145,728 bytes.

| | Hybrid manager | Without it |
|---|---|---|
| Groups | 2 (sliding, global) | 1 (24 layers) |
| Blocks in the pool | 3,632 of 1.5 MiB | 1,808 of 3 MiB |
| One request of 65,536 tokens, at its last step | 1,615,331,328 bytes (1.5 GiB) | 3,221,225,472 bytes (3.0 GiB) |
| Blocks budgeted for that request | `1,024 + 259 = 1,283` | 1,024 |
| "Maximum concurrency for 65,536 tokens per request" in the log | 2.83 | 1.77 |

The bytes of a finished prefill differ by 1.994, close to the `24 / 12 = 2` of the formula (`test_without_the_hybrid_manager_each_layer_keeps_each_token`). The capacity of the server differs by less: `2.83 / 1.77 = 1.60`. The server budgets the sliding group for the tokens in flight, 259 blocks, and not for the 3 blocks of the end. Both logged values follow from the block counts: `3,632 / 1,283 = 2.83` and `1,808 / 1,024 = 1.77`. For Ergo, no run of ours gives the real value. The formula gives 3.994 at 1M tokens. The tokens in flight lower the gain more at a short context than at a long one (inferred).

### Check yourself

1. Ergo has 64 layers, 8 key-value heads, and a head dimension of 128. How many bytes does one token need in the cache of one layer at FP8, and in a stack of 64 global layers? Check: `uv run python -m topics.codesign.src.kv_budget`, the lines above the table.
2. At which context length does the cache of Ergo have half the size of the baseline? Predict from `M(T)`, then try `--contexts 1024 1536 2048`.
3. gpt-oss-20b has a window of 128 tokens and blocks of 64 tokens in vLLM. Why does a request hold 3 blocks in the sliding group, and not 2? Check: the comment at `vllm/v1/core/single_type_kv_cache_manager.py:1131`.
4. The kernel `attention_mxfp8_tkg` sets the tokens of a block to the head dimension. How many blocks fill the 128 partitions, and how many tokens is that? Check: `uv run pytest topics/codesign/test/test_trainium3.py::test_tiling_of_the_kernel -v`.
5. The hybrid manager halves the bytes of a finished request of gpt-oss-20b. Why does the logged concurrency grow by only 1.60? Check: the last table of "What does the window give the server?".
