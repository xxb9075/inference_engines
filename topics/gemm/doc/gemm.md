# GEMM and GEMV - Why one matrix product is bound by the memory with one row and by the compute with many

**Last Updated**: 2026-12-13
**Status**: theory, read in vLLM, experiment
**Commits**: `vllm` at `4cc0dd4cb9`

Almost all work of a decoder is one operation: the product of some input rows with a weight matrix. With one input row the operation has the name GEMV (general matrix times vector). With many rows it has the name GEMM (general matrix times matrix). The two names stand for the same arithmetic, but a machine runs them at very different speeds. A product with one row reads each weight for one multiplication, so the memory sets its time. A product with many rows uses each weight many times, so the arithmetic units set its time. This note finds the row count where one case becomes the other, and it names the kernel that runs on each side.

The note has three parts. The theory counts the work and the bytes of one product, and it puts the product on the roofline of a machine. The second part reads how vLLM gives a linear layer of Qwen3.5-2B to a kernel, and which kernel cuBLAS then selects. The third part measures one product from 1 row to 4,096 rows on an RTX 4090 and on a Ryzen 9 9950X. llama.cpp is not part of the note today. The note builds on [inference basics](../../inference_basics/doc/inference_basics.md), which counts the products of one model call.

## Theory

### Why it exists

One call of Qwen3.5-2B makes 115 matrix products. Their matrices have 3,762,552,832 of the 3,763,650,176 bytes that the call reads, which is 99.97 % ([inference basics](../../inference_basics/doc/inference_basics.md#cost)). The time of a call is thus the time of its products. A decode step gives each product one row for each request. A prefill step gives each product one row for each prompt token. So the same weight matrix meets 1 row in one step and 2,048 rows in the next.

The simplest way to compute a product with `B` rows is the definition, one row after the other: `B` products of one row. It works, and it costs too much. Each product of one row reads the complete weight matrix. The example of this note is the stacked gate and up matrix of one MLP. It has 12,288 x 2,048 weights in `bfloat16`: 50,331,648 bytes. With 32 rows, the simple way moves 32 x 50,331,648 = 1,610,612,736 bytes of weights. One pass that serves all 32 rows moves 50,331,648 bytes. On the RTX 4090 of this study the two take 1,753.8 µs and 59.5 µs. That is a factor of 29.5 ([What does one pass per row cost?](#what-does-one-pass-per-row-cost)).

The mechanism of this note is that one pass: read each weight one time and use it for all rows. It turns bytes into reuse. The cost model then says when the reuse is large enough that the memory is no longer the limit.

### Mechanism

| Symbol | Meaning | Type | Shape |
|---|---|---|---|
| `B` | the count of input rows: the requests of a decode step, or the tokens of a prefill step | integer | scalar |
| `k` | the width of an input row | integer | scalar |
| `n` | the width of an output row | integer | scalar |
| `X` | the input rows | float | `[B, k]`: axis 0 is the row, axis 1 is the input feature |
| `W` | the weight matrix | float | `[n, k]`: axis 0 is the output feature, axis 1 is the input feature |
| `Y` | the output rows | float | `[B, n]`: axis 0 is the row, axis 1 is the output feature |
| `b` | the bytes of one number: 2 for `bfloat16`, 4 for `float32` | integer | scalar |
| `F` | the work of one product, in FLOP (one multiplication or one addition) | integer | scalar |
| `M` | the bytes that one product moves | integer | scalar |
| `I` | the intensity `F / M`, in FLOP per byte | float | scalar |
| `P` | the compute roof of the machine: the most FLOP per second for one data type | float | scalar |
| `BW` | the memory roof of the machine: the most bytes per second of the memory that holds `W` | float | scalar |
| `I*` | the ridge `P / BW`, in FLOP per byte | float | scalar |
| `B*` | the row count at which the two time floors of a product are equal | float | scalar |
| `t_0` | the fixed time of one kernel, which does not depend on the shape | float | scalar |

**The definition.** A product contracts `k`: each output is one dot product along `k`.

$$Y = X W^{T}, \qquad Y[r, i] = \sum_{j=0}^{k-1} X[r, j]\, W[i, j]$$

The example with small numbers is `B = 2`, `n = 3`, `k = 4`:

```
X [2, 4] = [[1, 2, 3, 4],        W [3, 4] = [[ 1,   0,   1,   0  ],
            [0, 1, 0, -1]]                   [ 0.5, 0.5, 0.5, 0.5],
                                             [-1,   2,   0,   1  ]]

Y[0, 2] = 1 * -1 + 2 * 2 + 3 * 0 + 4 * 1 = 7

Y [2, 3] = [[4, 5, 7],
            [0, 0, 1]]
```

`product_naive` in `../src/gemm.py` is this sum with Python numbers, and it prints the same `Y`.

**The two names.** BLAS, the standard interface of linear algebra libraries, has one routine for each case. GEMV is the product with one row. GEMM is the product with `B` rows. The arithmetic is the same, and only the shape differs.

| Operator and equation | Weight | Input to output | Arithmetic of the output |
|---|---|---|---|
| GEMV: `y = W x` | `bfloat16`, `[12288, 2048]` | `[2048]` to `[12288]` | 12,288 dot products along `k`, each of 2,048 terms |
| GEMM: `Y = X W^T` | the same matrix | `[B, 2048]` to `[B, 12288]` | `B x 12288` dot products along `k`, each of 2,048 terms |

**The order of the work.** The definition does not say in which order a machine does the `B n k` multiplications. Two orders matter here.

1. By rows: for each row of `X`, go through all of `W`. This is `B` times GEMV. `W` passes through the memory `B` times (`product_by_rows`).
2. By tiles: cut `W` into tiles. Read one tile, use it for the same columns of all `B` rows, then read the next tile. `W` passes through the memory one time (`product_tiled`).

```
                 columns k0..k1   k2..k3
W [3, 4]        ┌──────────────┬──────────────┐
  outputs 0..1  │ tile, read   │ tile, read   │   a tile of W meets columns k0..k1
                │ one time     │ one time     │   of all B rows of X before the
                ├──────────────┼──────────────┤   next tile is read
  output 2      │ tile         │ tile         │
                └──────────────┴──────────────┘
X [2, 4]        ┌──────────────┬──────────────┐
  rows 0..1     │ used by the  │ used by the  │
                │ tiles above  │ tiles above  │
                └──────────────┴──────────────┘
```

The order by tiles is the reason why GEMM is a routine of its own. The reuse of a weight is `B`: one read, `B` multiplications. A tile also lets a kernel hold a part of `W` in a fast memory while it works on it. With one row there is no reuse, and a tile gives nothing: GEMV is a stream of `W` through the arithmetic units.

**Narrow operands, wide sums.** A `bfloat16` number has 8 significant bits. A sum of 2,048 terms needs more. A kernel for `bfloat16` reads the operands as `bfloat16`, adds in `float32`, and rounds one time when it writes the output. `product_mixed` shows why: 2,048 terms of 1.0 x 1.0 give 2,048 with a `float32` accumulator and 256 with a `bfloat16` accumulator. After 256, the next sum 257 is not a `bfloat16` value and rounds back to 256. The order of the additions still changes the last bit of a `float32` sum. Two kernels that add in different orders can thus give two outputs that differ by one rounding step.

### Cost

Each output is a dot product of `k` terms, and each term is one multiplication and one addition. A product moves each operand at least one time: it reads `W` and `X`, and it writes `Y`.

$$F = 2\,B\,n\,k, \qquad M = b\,(n k + B k + B n), \qquad I = \frac{F}{M}$$

For a small `B` the weights are almost all bytes, and the intensity is `I ≈ 2 B / b`. In `bfloat16` that is `I ≈ B`: **the intensity in FLOP per byte is the row count.** In `float32` it is `B / 2`. For a very large `B` the input and the output are the largest operands, and `I` tends to `2 n k / (b (n + k))`. That is 1,755 FLOP per byte for the example.

A machine has two roofs. The roofline model gives a lower bound of the time of one product. The ridge `I*` is the intensity at which the two terms of the bound are equal.

$$t \ge t_0 + \max\left(\frac{F}{P},\ \frac{M}{BW}\right), \qquad I^{*} = \frac{P}{BW}, \qquad B^{*} = \frac{b\,n k}{2\,n k\,BW / P - b\,(n + k)}$$

`B*` follows from `F / P = M / BW`. Left of the ridge (`I < I*`) the memory term is larger, and the product is memory-bound. Right of it the product is compute-bound.

```
attainable FLOP per second (log)
      P ┤                    ┌───────────────────────────  compute roof: P
        │                   /            ● 2048 rows, I = 945
        │                  /     ● 256 rows, I = 223
        │                 /
        │         ● 16 rows, I = 15.9          memory roof: the slope is BW
        │   ● 1 row, I = 1.0
        └──────────────────┴─────────────────────────────  I, FLOP per byte (log)
                      I* = P / BW
```

The example is `W [12288, 2048]` in `bfloat16`. The table uses the datasheet roofs of the RTX 4090, which are an estimate: 82.6 TFLOPS for FP32 and 1,008 GB/s. They give `I*` = 81.9 FLOP per byte and `B*` = 86.0 rows. `roofline.py` prints the table.

| `B` | `F` (FLOP) | `M` (bytes) | `I` (FLOP per byte) | `F / P` (µs) | `M / BW` (µs) | Bound |
|---|---|---|---|---|---|---|
| 1 | 50,331,648 | 50,360,320 | 1.00 | 0.6 | 50.0 | memory |
| 2 | 100,663,296 | 50,388,992 | 2.00 | 1.2 | 50.0 | memory |
| 16 | 805,306,368 | 50,790,400 | 15.86 | 9.7 | 50.4 | memory |
| 64 | 3,221,225,472 | 52,166,656 | 61.75 | 39.0 | 51.8 | memory |
| 128 | 6,442,450,944 | 54,001,664 | 119.30 | 78.0 | 53.6 | compute |
| 256 | 12,884,901,888 | 57,671,680 | 223.42 | 156.0 | 57.2 | compute |
| 2048 | 103,079,215,104 | 109,051,904 | 945.23 | 1,247.9 | 108.2 | compute |

The model makes three statements that do not need a machine.

- **One row is memory-bound.** With `B = 1`, `I` is 1 FLOP per byte in `bfloat16`. Each machine with a ridge above 1 is then at its memory roof. The time is `M / BW`, and a faster arithmetic unit changes nothing.
- **Rows are free up to the ridge.** Between 1 row and `B*` rows the bound grows only by the bytes of `X` and `Y`. From 1 to 64 rows it grows from 50.0 µs to 51.8 µs.
- **Many rows are compute-bound.** Above `B*` the time is `F / P` and grows in proportion to `B`.

Two more terms decide how near a real kernel comes to the bound.

- **The working set.** `BW` is the bandwidth of the memory level that holds `W`. A matrix that stays in a cache moves faster than `BW` of the main memory. A model has many matrices, and one call reads each of them one time, so its weights come from the main memory.
- **The fixed time.** `t_0` is paid for each kernel. For a small matrix it is larger than both floors.

### Variants and trade-offs

| Variant | What it changes | What it costs | Where it is used |
|---|---|---|---|
| GEMV kernel | one dot product for each output, the weights as a stream | serves one row | a decode step for one request ([vLLM](#from-the-function-of-torch-to-the-kernel)) |
| Tiled GEMM kernel | a tile of `W` in a fast memory, used by all rows | a tile has a least size, so few rows fill it badly | each product with 2 or more rows |
| Tensor-core GEMM | one instruction multiplies two small matrices in `float16` or `bfloat16`: a higher `P` | needs a narrow data type, and its tiles are 16 x 16 at least | `bfloat16` products on the GPU |
| Skinny GEMM | GEMV structure with the few rows unrolled in each thread | one compiled kernel for each row count, plans per GPU | [vLLM](#the-skinny-gemm-of-vllm), on newer GPUs only |
| Stacked matrices | one product for the matrices that read the same input | none in bytes or FLOP | `qkv_proj`, `gate_up_proj` ([inference basics](../../inference_basics/doc/inference_basics.md#ideal-against-real)) |
| Batch-invariant kernel | one kernel for each row count, so a row gets the same output in each batch | speed: the library can no longer select the best kernel | `VLLM_BATCH_INVARIANT` ([vLLM](#one-kernel-for-each-row-count)) |
| Narrower weights | fewer bytes in `M`: a lower memory floor | accuracy, and a kernel that computes on the narrow form | quantization (`topics/quantization/`, planned) |
| Wider vector instructions | a higher `P` on a CPU | the library must select the path for this CPU | [the CPU experiment](#where-is-the-ridge-of-the-ryzen-9-9950x) |

## Implementation in Inference Engines

### vLLM

Paths start at `engines/vllm/vllm/`. The model is Qwen3.5-2B in `bfloat16` on one RTX 4090 (compute capability 8.9). The request is the chat request of [inference basics](../../inference_basics/doc/inference_basics.md): 26 prompt tokens. Each statement below has one of three sources. A `file:line` marks code that was read. "The run" marks an output of the probes of [Experiment](#experiment). An inferred statement says that it is inferred.

#### Architecture

A matrix product is the inside of the box "one call of the model" of the [model runner](../../../engines/vllm/doc/architecture.md#model-runner-vllmv1workergpumodel_runnerpy). vLLM has no GEMM kernel of its own on this GPU. Each linear layer of the model goes through one dispatch function to `torch.nn.functional.linear`. torch gives the product to cuBLAS, and cuBLAS selects a kernel from the shape.

```mermaid
flowchart LR
    layer["linear layer<br>quant_method.apply"] --> method["UnquantizedLinearMethod.apply"]
    method -- "VLLM_BATCH_INVARIANT" --> persistent["matmul_persistent<br>one Triton kernel"]
    method --> dispatch["cuda_unquantized_gemm"]
    dispatch -- "the layer has a plan" --> skinny["CuteSkinnyGemm"]
    dispatch -- "RTX 4090" --> flinear["torch.nn.functional.linear"]
    flinear --> cublas["cublasGemmEx"]
    cublas -- "1 row" --> gemv["GEMV kernel"]
    cublas -- "2 or more rows" --> gemm["tensor-core GEMM kernels"]
```

#### Structure

```
vllm/
├── model_executor/layers/linear.py       # UnquantizedLinearMethod: selects and calls the product of a linear layer
├── model_executor/layers/utils.py        # dispatch_unquantized_gemm, cuda_unquantized_gemm: the product on a CUDA GPU
├── model_executor/layers/vocab_parallel_embedding.py   # the output head: the same dispatch
├── model_executor/kernels/linear/cute_dsl/
│   ├── skinny_gemm_plans.py              # which weight shapes use the skinny GEMM, per GPU capability
│   ├── skinny_gemm.py                    # the configuration and the compile of the skinny GEMM
│   └── _skinny_gemm.py                   # CuteSkinnyGemm: the kernel
├── model_executor/determinism/batch_invariant.py   # matmul_persistent: one kernel for each row count
└── config/kernel.py                      # linear_backend: the flag that selects another backend
```

#### The dispatch of a linear layer

A linear layer of vLLM does not call a product itself. It holds a method object, and for weights that are not quantized that object is `UnquantizedLinearMethod` (`model_executor/layers/linear.py:169`). The method selects its product function one time, when the model is built: `dispatch_unquantized_gemm` (`linear.py:179`, `model_executor/layers/utils.py:932`). On a CUDA GPU with the default `linear_backend` of `auto` (`config/kernel.py:448`), the result is `cuda_unquantized_gemm` (`utils.py:944`). The run prints this name.

In a step, `apply` calls the selected function (`linear.py:236`). `cuda_unquantized_gemm` has two branches (`utils.py:693`). A layer with the mark `use_skinny_gemm` goes to the skinny GEMM (`utils.py:707`). `maybe_use_skinny_gemm` sets the mark after the weights are loaded (`utils.py:674`, called from `linear.py:224`). It needs a `bfloat16` weight, no bias, and a plan for the weight shape (`utils.py:684-690`). Each other layer goes to `torch.nn.functional.linear` (`utils.py:708`). The output head takes the same path (`model_executor/layers/vocab_parallel_embedding.py:90`). In the run, no layer of the model has the mark. One model call makes 115 calls of `torch.nn.functional.linear`, and all 115 come from `utils.py:708`. That is the count of matrices of [inference basics](../../inference_basics/doc/inference_basics.md#cost).

vLLM holds the matrices that read the same input as one stacked matrix, e.g. `gate_up_proj` is a `MergedColumnParallelLinear` (`model_executor/models/qwen3_moe.py:105`). The 115 products have 7 different weight shapes (the run).

#### From the function of torch to the kernel

`torch.nn.functional.linear` has one entry into cuBLAS for each row count and for each data type that the run tried: `cublasGemmEx`. The run stops at this function with `gdb` and reads its shape arguments. A product with 1 row is thus a GEMM call with one column, and cuBLAS itself selects a GEMV kernel for it. The table gives the kernels of the run for the request, in the engine without CUDA graphs.

| Step | Rows of each product | Kernel |
|---|---|---|
| The prompt of one request | 26, and 1 for the output head | 5 tensor-core GEMM kernels for the 6 weight shapes of the layers (e.g. `cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_64x1_tn_align8` for `[12288, 2048]`). The output head uses the GEMV kernel. |
| A decode step of one request | 1 | `internal::gemvx::kernel` for all 115 products |
| A decode step of two requests | 2 | `cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_128x2_tn_align8`, or its `128x1` form, for all 115 products |

The server runs a step as one CUDA graph. A graph replays the kernels that its capture recorded, so the server very probably runs the same kernels. This is inferred: the run did not read the kernels of a graph.

#### The skinny GEMM of vLLM

vLLM has a kernel of its own for products with few rows, `CuteSkinnyGemm` (`model_executor/kernels/linear/cute_dsl/_skinny_gemm.py:14`). It accepts 1 to 16 rows (`skinny_gemm.py:230`). Its structure is the GEMV structure with the rows unrolled.

- One thread block computes 1 to 4 outputs (`_skinny_gemm.py:95`). The kernel has no tile of `W` in shared memory and no tensor core.
- Each thread loads 2, 4, or 8 numbers of `W` at a time (`vector_width`, `skinny_gemm.py:20`). The load is a stream that does not go into the cache (`LoadCacheMode.STREAMING`, `_skinny_gemm.py:77`). It loads the rows of `X` through the cache (`:71`), because all blocks read them.
- The sums are `float32` values in registers (`_skinny_gemm.py:128`, `:193`). The threads of a warp add their sums (`:221`), and one thread writes the output in the data type of the input (`:250`).

A layer uses the kernel only when a table has a plan for its weight shape and the device capability (`skinny_gemm_plans.py:479`, `:489`). The table has plans for the capabilities 10.0, 10.3 and 12.1, with 209 configurations for 1, 2, 4, and 8 rows. Its header says that an entry stays only where the kernel beats cuBLAS by more than 5 % under CUDA graph replay (`skinny_gemm_plans.py:8`). A comment in `utils.py:196` gives the reason for one of these GPUs: cuBLAS selects a kernel with 16 x 16 tiles for 2 to 4 tokens.

The RTX 4090 has the capability 8.9, so no layer gets a plan (the run). The kernel also does not compile for this GPU. The run calls it directly, and the compiler answers `Unsupported GPU architecture 'sm_89'`, because the kernel uses an instruction that starts with `sm_90` (`_skinny_gemm.py:229`).

#### One kernel for each row count

With the environment variable `VLLM_BATCH_INVARIANT`, `apply` does not call the selected function. It calls `linear_batch_invariant` (`linear.py:235`), which runs one Triton kernel for each row count (`matmul_persistent`, `model_executor/determinism/batch_invariant.py:1146`, `:774`, `:283`). A row then gets the same output alone and in a batch. This path was read, not run.

### Ideal against real

| The theory says | vLLM on the RTX 4090 does | Consequence |
|---|---|---|
| GEMV and GEMM are two routines. | One call, `cublasGemmEx`, for each row count. cuBLAS selects the kernel. | The kernel is not a decision of the engine. A study of a step must read the kernel names, not the code of the engine. |
| A product has one kernel. | The sweep of one matrix from 1 to 4,096 rows meets 7 kernels in `bfloat16`. | Each row count has its own distance to the bound: 1.00 to 1.13 times ([sweep](#where-is-the-ridge-of-the-rtx-4090)). |
| `P` is 82.6 TFLOPS and `BW` is 1,008 GB/s: `B*` = 86 rows. | The tensor cores reach 168.4 TFLOPS in `bfloat16`, and a sum reads at 955 GB/s: `B*` = 196 rows. | A decode step stays memory-bound up to about 196 requests. The [inference basics](../../inference_basics/doc/inference_basics.md) note measured 157 TFLOPS with one product of 2,048 rows. The sweep gives 162.6 TFLOPS at 2,048 rows and 168.4 at 1,024. |
| Rows are free up to the ridge. | The second row costs 3.1 µs more for this matrix, and 543.5 µs more for one model call. Rows 2 to 64 then cost almost nothing. | The first request that shares a step pays for the change of kernel. This is the jump of 0.51 ms in the batch sweep of inference basics. |
| The kernel for few rows keeps the GEMV structure. | cuBLAS has such a kernel for `float32` (`gemmSN_TN_kernel`, 2 to 4 rows), not for `bfloat16` on this GPU. The skinny GEMM of vLLM does not compile for `sm_89`. | A skinny `bfloat16` kernel for the RTX 4090 could remove most of the 543.5 µs. This note did not write one. |
| `t_0` is small. | 2.0 µs for the GEMV kernel and 9.3 µs for the GEMM kernel, read from a product with a `[32, 2048]` weight. | 18 small matrices (`in_proj_ba`) give 132.0 µs of the 543.5 µs. |
| A row has one result. | The same row has 99.89 % of its 12,288 outputs equal alone and in a batch of 2. | Two runs of one request can differ when the batch differs. `VLLM_BATCH_INVARIANT` removes this at a cost in speed that this note did not measure. |

## Experiment

### Setup

| Code | Claim that it checks | Command, from the repository root |
|---|---|---|
| `../src/gemm.py` | the orders of the work give the same `Y`, and a `bfloat16` accumulator stops at 256 | `uv run python -m topics.gemm.src.gemm` |
| `../src/roofline.py` | the formulas of "Cost": `F`, `M`, `I`, the bound, `B*` | `uv run python -m topics.gemm.src.roofline` |
| `../src/gpu_sweep.py` | the roofs of the GPU, and the time and the kernel of one product per row count. Also the working set, the pass per row, each weight shape of the model, and the accumulator. | below |
| `../src/cpu_sweep.py` | the roofs of the CPU per thread count, the time of one product per row count on two kernel paths | below |
| `../src/blas_entry.py` | the library routine that runs a product of torch, on the CPU and on the GPU | below |
| `../test/` | 13 tests. They check the orders against a value worked by hand and against the library, the accumulators, and the cost model against counts worked by hand. | `uv run pytest topics/gemm` |
| `../../../engines/vllm/src/probe_linear_kernels.py` | the dispatch of vLLM on this GPU, and the kernel of each product of one request | below |

The environment of all runs:

| Item | Value |
|---|---|
| Date of the runs | 2026-12-13 |
| Machine | AMD Ryzen 9 9950X (16 cores, 32 threads, L2 16 MiB, L3 64 MiB), 121 GiB DRAM, 2 x NVIDIA GeForce RTX 4090 |
| Our code | the root environment: Python 3.12, torch 2.15.0+cu132 (CUDA 13.2), built with MKL 2024.2 and oneDNN 3.13.3 |
| vLLM | `v0.35.0` at `4cc0dd4cb9`, torch 2.14.0+cu130, cuBLAS 13.1.1.3 |
| GPU | GPU 1 (`CUDA_VISIBLE_DEVICES=1`), no other process on it, power limit 450 W |
| CPU | other users had processes on the machine (load average 1 to 2), and no core was reserved |
| Product | `torch.nn.functional.linear(x, w)` with `w [12288, 2048]`, random values, no bias |
| GPU timing | the median of 20 replays of one CUDA graph. The graph holds a ring of weight matrices of at least 800 MiB, with 64 matrices at most. A time is the time of the ring divided by its length. A sweep is the median of 3 passes over all row counts. |
| CPU timing | the median of 5 to 30 passes over a ring of at least 384 MiB, with `OMP_PLACES=cores OMP_PROC_BIND=spread`. A sweep is the median of 3 passes over all row counts. |
| Raw output | `videos/gemm/artifacts/` next to this note, written by the commands of `capture.sh` of that directory. Git ignores it, so the values are in this note. The commands below write to `archive/gemm/`, which git also ignores: `mkdir -p archive/gemm`. |

The sweeps are experiments of a note, not a baseline. They have no profile record. A second run of all commands on the same day gave each GPU time within 1.5 %, with the same kernels. The CPU machine had other work during that run. Its roofs were the same within 1 %. Its sweep times were 4 % to 28 % higher in `float32` and 0.3 % to 11 % higher in `bfloat16`. So read a CPU time as one sample. The torch profiler prints `USDT` lines on this machine, and the commands remove them with `grep -v USDT`.

### Do the orders of the work give the same result?

**Purpose.** "Mechanism" says that the order by rows and the order by tiles compute the same `Y`. It also says that the accumulator must be wider than a `bfloat16` operand.

**Prediction.** Each order gives `[[4, 5, 7], [0, 0, 1]]` for the example. 2,048 terms of 1.0 x 1.0 give 2,048 in a `float32` accumulator. A `bfloat16` accumulator stops at 256 = 2^8.

**Command.**

```bash
uv run python -m topics.gemm.src.gemm
uv run pytest topics/gemm
```

**Outcome.** The script prints the same `Y` for `naive`, `by rows`, `tiled`, and the library. It prints `float32 accumulator 2048, bfloat16 accumulator 256`. The 13 tests pass. On random `float64` values the orders agree with the library within 1e-12, which is the rounding of 12 additions.

### What does one pass per row cost?

**Purpose.** "Why it exists" says that `B` products of one row read the weights `B` times. The experiment gives the cost of the baseline.

**Prediction.** `B` passes of one row take `B` times the time of one row. One pass with `B` rows takes almost the time of one row, because `B` up to 32 is left of the ridge.

**Command.** Part 4 of the GPU sweep. Each row goes through the complete ring before the next row starts.

```bash
CUDA_VISIBLE_DEVICES=1 uv run python -m topics.gemm.src.gpu_sweep 2>&1 | grep -v USDT
```

**Outcome.** The times are for one matrix, in `bfloat16`.

| `B` | `B` passes of one row (µs) | One pass of `B` rows (µs) | Ratio |
|---|---|---|---|
| 1 | 54.9 | 54.9 | 1.00 |
| 2 | 109.7 | 58.2 | 1.89 |
| 4 | 219.2 | 58.3 | 3.76 |
| 8 | 438.3 | 58.4 | 7.51 |
| 16 | 876.5 | 58.7 | 14.94 |
| 32 | 1,753.8 | 59.5 | 29.46 |

`B` passes take `B` x 54.8 µs within 0.2 %. One pass with 32 rows takes 59.5 µs. The baseline costs 29.5 times as much, and the cause is the 31 extra reads of the weights.

### Where is the ridge of the RTX 4090?

**Purpose.** "Cost" gives `B*` = 86 rows from the datasheet. The experiment measures the two roofs and the time of one product for each row count. It checks that the bound holds and where the product changes sides.

**Prediction.** With the datasheet roofs, a product of 1 row takes at least 50.0 µs. The time stays near that value up to 64 rows, and it grows in proportion to `B` above 86 rows.

**Command.** Parts 1 and 2 of the GPU sweep. The same command in the vLLM environment checks a second torch and cuBLAS.

```bash
CUDA_VISIBLE_DEVICES=1 uv run python -m topics.gemm.src.gpu_sweep --out archive/gemm/gpu_sweep.json 2>&1 | grep -v USDT
CUDA_VISIBLE_DEVICES=1 engines/vllm/env/.venv/bin/python -m topics.gemm.src.gpu_sweep --rows 1 2 16 128 256 1024 2>&1 | grep -v USDT
```

**Outcome.** The roofs first. The memory roof is the rate of a sum over 2 GiB. The compute roof of a data type is the largest rate of its sweep.

| Roof | Datasheet (estimate) | Measured | Where |
|---|---|---|---|
| `BW`, a sum (read) | 1,008 GB/s | 955 GB/s | 2 GiB of `bfloat16` |
| `BW`, a copy (read and write) | 1,008 GB/s | 920 GB/s | 1 GiB to 1 GiB |
| `P`, `bfloat16` | none read | 168.4 TFLOPS | 1,024 rows |
| `P`, `float16` | none read | 168.1 TFLOPS | 512 rows |
| `P`, `float32` | 82.6 TFLOPS | 46.4 TFLOPS | 4,096 rows |

With the measured roofs, `I*` is 176.3 FLOP per byte in `bfloat16`, and `B*` is 195.9 rows. The table gives the sweep in `bfloat16`. The bound is `max(F / P, M / BW)` with the measured roofs. The rate columns divide `M` and `F` by the measured time.

| `B` | `I` | Time (µs) | Bound (µs) | Time / bound | GB/s | TFLOPS | Side |
|---|---|---|---|---|---|---|---|
| 1 | 1.0 | 54.8 | 52.7 | 1.04 | 919 | 0.9 | memory |
| 2 | 2.0 | 57.9 | 52.7 | 1.10 | 870 | 1.7 | memory |
| 4 | 4.0 | 58.0 | 52.8 | 1.10 | 870 | 3.5 | memory |
| 8 | 8.0 | 58.1 | 52.9 | 1.10 | 870 | 6.9 | memory |
| 16 | 15.9 | 58.4 | 53.2 | 1.10 | 870 | 13.8 | memory |
| 32 | 31.4 | 59.2 | 53.6 | 1.10 | 866 | 27.2 | memory |
| 64 | 61.7 | 59.3 | 54.6 | 1.09 | 880 | 54.4 | memory |
| 128 | 119.3 | 63.8 | 56.5 | 1.13 | 847 | 101.0 | memory |
| 256 | 223.4 | 84.0 | 76.5 | 1.10 | 686 | 153.3 | compute |
| 512 | 396.4 | 162.1 | 153.0 | 1.06 | 401 | 159.0 | compute |
| 1024 | 646.7 | 306.1 | 306.1 | 1.00 | 260 | 168.4 | compute |
| 2048 | 945.2 | 634.0 | 612.1 | 1.04 | 172 | 162.6 | compute |
| 4096 | 1228.8 | 1,291.8 | 1,224.2 | 1.06 | 130 | 159.6 | compute |

- **The bound holds, and the kernels are near it.** Each time is 1.00 to 1.13 times the bound. The row of 1,024 rows is 1.00 by construction: it defines `P`.
- **The product changes sides between 128 and 256 rows**, as `B*` = 195.9 says. From 1 to 128 rows the time grows by 16 %. From 256 to 4,096 rows it grows by a factor of 15.4 for 16 times the rows.
- **The datasheet prediction of 86 rows is wrong by a factor of 2.3.** The 82.6 TFLOPS are the FP32 rate without the tensor cores. The tensor cores give 168.4 TFLOPS for `bfloat16`.
- **`float32` has a lower ridge.** Its bytes are double and its roof is 46.4 TFLOPS, 56 % of the datasheet value. `I*` is 48.6 FLOP per byte and `B*` is 102.8 rows. A product of 1 row takes 108.7 µs, twice the `bfloat16` time, because it reads twice the bytes.
- **`float16` has the same roofs as `bfloat16`**, with one exception: 256 rows take 118.8 µs, 1.55 times the bound. The cause was not found.
- **The second environment agrees.** With torch 2.14.0+cu130 the product takes 54.7 µs with 1 row and 57.9 µs with 2 rows. `P` is 167.9 TFLOPS.

### Which kernel runs each row count?

**Purpose.** The sweep has steps that the roofline does not explain: 3.1 µs from 1 to 2 rows, then nothing up to 64 rows. The experiment names the kernel of each row count and gives the cost of the change of kernel for a complete model call.

**Prediction.** torch has one function for the product, so one library call is expected. The kernel inside the library is expected to change with the row count: one kernel for 1 row, and a GEMM kernel for more.

**Command.** The entry into cuBLAS, then parts 2 and 5 of the GPU sweep. `blas_entry.py` needs `gdb`.

```bash
CUDA_VISIBLE_DEVICES=1 uv run python -m topics.gemm.src.blas_entry --device cuda
CUDA_VISIBLE_DEVICES=1 uv run python -m topics.gemm.src.gpu_sweep 2>&1 | grep -v USDT
```

**Outcome.** `gdb` stops at `cublasGemmEx` for each product, with `m=12288`, `k=2048`, and `n` equal to the row count. This is so for 1, 2, and 64 rows, for an input that is a vector, and for `bfloat16` and `float32`. No call reaches `cublasSgemv_v2` or `cublasSgemm_v2`. The profiler then names the kernel that cuBLAS selects.

| Data type | Rows | Kernel |
|---|---|---|
| `bfloat16` | 1 | `internal::gemvx::kernel` |
| `bfloat16` | 2 to 16 | `cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_128x2_tn_align8` |
| `bfloat16` | 32 | `cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_64x1_tn_align8` |
| `bfloat16` | 64 | `ampere_bf16_s16816gemm_bf16_128x64_ldg8_f2f_stages_64x3_tn` |
| `bfloat16` | 128 | `cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x64_32x6_tn_align8` |
| `bfloat16` | 256, 512 | `ampere_bf16_s1688gemm_bf16_128x64_sliced1x2_ldg8_f2f_tn` |
| `bfloat16` | 1024 | `ampere_bf16_s1688gemm_bf16_128x128_ldg8_f2f_stages_32x1_tn` |
| `bfloat16` | 2048, 4096 | `ampere_bf16_s1688gemm_bf16_64x128_sliced1x2_ldg8_f2f_tn` |
| `float32` | 1 | `gemv2T_kernel_val` |
| `float32` | 2, 4 | `gemmSN_TN_kernel` |
| `float32` | 8 and more | `ampere_sgemm_...` in 5 variants, and `cutlass_80_simt_sgemm_256x128_8x4_tn_align1` for 256 rows |

The second table gives each weight shape of one call of Qwen3.5-2B with 1 row and with 2 rows, in `bfloat16`. The GB/s column divides the weight bytes by the time.

| Matrix | `[n, k]` | Count | 1 row (µs) | GB/s | 2 rows (µs) | GB/s | Added for each (µs) | Added for all (µs) |
|---|---|---|---|---|---|---|---|---|
| `in_proj_qkvz` | [8192, 2048] | 18 | 36.8 | 913 | 37.5 | 896 | 0.7 | 12.3 |
| `in_proj_ba` | [32, 2048] | 18 | 2.0 | 66 | 9.3 | 14 | 7.3 | 132.0 |
| `out_proj` | [2048, 2048] | 18 | 10.6 | 793 | 13.5 | 623 | 2.9 | 51.8 |
| `gate_up_proj` | [12288, 2048] | 24 | 53.6 | 938 | 58.2 | 865 | 4.5 | 108.9 |
| `down_proj` | [2048, 6144] | 24 | 28.6 | 880 | 37.5 | 671 | 8.9 | 213.0 |
| `qkv_proj` | [5120, 2048] | 6 | 24.0 | 872 | 24.4 | 860 | 0.3 | 2.0 |
| `o_proj` | [2048, 2048] | 6 | 10.6 | 794 | 13.5 | 623 | 2.9 | 17.4 |
| `lm_head` | [248320, 2048] | 1 | 1,069.1 | 951 | 1,075.4 | 946 | 6.3 | 6.3 |
| All 115 | | 115 | 4,139 | | 4,682 | | | 543.5 |

- **One call, many kernels.** GEMV against GEMM is a decision of cuBLAS, made from the shape. The `bfloat16` sweep meets 7 kernels after the GEMV kernel.
- **The second row costs 543.5 µs for a model call**: 4.139 ms with 1 row and 4.682 ms with 2 rows. [Inference basics](../../inference_basics/doc/inference_basics.md#where-does-the-time-of-a-step-go) measured 4.176 ms and 4.686 ms with all matrices in one graph. This is the jump of the batch sweep in that note.
- **Two shapes give 63 % of the cost.** `down_proj` adds 213.0 µs and `in_proj_ba` adds 132.0 µs. The matrix of `in_proj_ba` has 131,072 bytes, and its ring of 64 matrices stays in the cache. So its time is the fixed time of a kernel. That is 2.0 µs for the GEMV kernel and 9.3 µs for the GEMM kernel. Why `down_proj` loses more than `gate_up_proj` was not studied.
- **cuBLAS has a kernel for few rows in `float32`.** `gemmSN_TN_kernel` serves 2 rows at 926 GB/s and 4 rows at 917 GB/s. That is the rate of the GEMV kernel. `bfloat16` has no such kernel on this GPU. Its second row goes to a tensor-core kernel at 870 GB/s.

### Does a benchmark of one matrix measure the global memory?

**Purpose.** "Cost" says that `BW` belongs to the memory level that holds `W`. A benchmark that gives the same matrix to each call can keep it in a cache. The experiment finds how many different matrices a benchmark needs.

**Prediction.** A time below the memory floor of 52.7 µs is not possible when the weights come from the global memory. If one matrix of 48 MiB stays in the cache of the GPU, its product is faster than the floor.

**Command.** Part 3 of the GPU sweep and part 3 of the CPU sweep. A ring of 16 products (8 on the CPU) goes over `m` different matrices.

```bash
CUDA_VISIBLE_DEVICES=1 uv run python -m topics.gemm.src.gpu_sweep 2>&1 | grep -v USDT
OMP_PLACES=cores OMP_PROC_BIND=spread uv run python -m topics.gemm.src.cpu_sweep
```

**Outcome.** On the GPU, in `bfloat16`:

| Different matrices `m` | Weights (MiB) | 1 row (µs) | GB/s | 2 rows (µs) | GB/s |
|---|---|---|---|---|---|
| 1 | 48 | 55.1 | 914 | 20.6 | 2,446 |
| 2 | 96 | 55.0 | 915 | 58.3 | 863 |
| 3 | 144 | 52.8 | 954 | 56.0 | 899 |
| 4 | 192 | 54.9 | 916 | 58.2 | 864 |
| 8 | 384 | 54.9 | 916 | 58.2 | 865 |
| 16 | 768 | 54.9 | 916 | 58.2 | 864 |

On the CPU, with 1 row and 16 threads:

| Different matrices `m` | `float32` (MiB) | Time (ms) | GB/s | `bfloat16` (MiB) | Time (ms) | GB/s |
|---|---|---|---|---|---|---|
| 1 | 96 | 2.599 | 38.7 | 48 | 0.044 | 1,155 |
| 2 | 192 | 2.798 | 36.0 | 96 | 0.447 | 113 |
| 4 | 384 | 2.923 | 34.4 | 192 | 0.914 | 55 |
| 8 | 768 | 2.978 | 33.8 | 384 | 1.095 | 46 |

- **One matrix measures the cache.** The GEMM kernel with one matrix takes 20.6 µs, 2.6 times faster than the memory floor allows. With two matrices (96 MiB) the time is 58.3 µs. The cache of the GPU thus holds 48 MiB and not 96 MiB.
- **The GEMV kernel does not gain from the cache**: 55.1 µs with one matrix. A kernel can load data as a stream that does not go into the cache, as the skinny GEMM of vLLM does for `W`. That cuBLAS does the same is inferred from this time.
- **The CPU shows the same effect, 25 times.** One `bfloat16` matrix of 48 MiB fits in the 80 MiB of L2 and L3: 0.044 ms. Eight matrices come from the DRAM: 1.095 ms. One `float32` matrix of 96 MiB does not fit, so its time changes little.
- **Three matrices are 4 % faster than two or four**, in both columns and in both runs of the day. The cause was not studied.
- **The sweeps of this note use a ring** of at least 800 MiB on the GPU and 384 MiB on the CPU. A model has gigabytes of weights, and one call reads each matrix one time.

### Where is the ridge of the Ryzen 9 9950X?

**Purpose.** The roofline is a model of a machine, not of a GPU. The experiment repeats the sweep on the CPU. It checks the three statements of "Cost" on a machine with roofs that are 20 times lower.

**Prediction.** One row is memory-bound: its time is `M / BW` of the DRAM, and more threads do not help. Many rows are compute-bound, and their time falls with the thread count.

**Command.** `blas_entry.py` names the routines. The sweep measures them.

```bash
uv run python -m topics.gemm.src.blas_entry --device cpu
OMP_PLACES=cores OMP_PROC_BIND=spread uv run python -m topics.gemm.src.cpu_sweep --out archive/gemm/cpu_sweep.json
```

**Outcome.** torch has two kernel paths on this CPU, one for each data type.

| Data type | Library | Routine (the run) |
|---|---|---|
| `float32` | MKL 2024.2 | `SGEMM` for each row count, also for 1 row and for a vector input. Inside MKL, 1 row goes to `mkl_blas_def_xsgemv`, and 64 rows reach `mkl_blas_def_sgemm_kernel_0_zen`. No entry of the `avx2` or the `avx512` path is called. |
| `bfloat16` | oneDNN 3.13.3 | the primitive `matmul` with the implementation `brg_matmul:avx512_core_bf16` |

The roofs per thread count. The square product has 2,048 rows and `[2048, 2048]` weights, which fit in the caches.

| Threads | Sum (GB/s) | Copy (GB/s) | `float32` square product (GFLOPS) | `bfloat16` square product (GFLOPS) |
|---|---|---|---|---|
| 1 | 41.2 | 27.6 | 144 | 629 |
| 2 | 43.4 | 28.9 | 277 | 1,139 |
| 4 | 44.1 | 27.8 | 424 | 2,286 |
| 8 | 43.1 | 27.4 | 1,047 | 4,478 |
| 16 | 45.3 | 29.2 | 1,832 | 8,278 |
| 32 | 44.6 | 28.7 | 972 | 4,855 |

The sweep with 16 threads. The bound uses `BW` = 45.3 GB/s and the `P` of each path. `P` is 1,832 GFLOPS for `float32` (`I*` = 40.5, `B*` = 84.8 rows). It is 8,278 GFLOPS for `bfloat16` (`I*` = 182.8, `B*` = 204.1 rows).

| `B` | `float32` time (ms) | Bound (ms) | Time / bound | GFLOPS | `bfloat16` time (ms) | Bound (ms) | Time / bound | GFLOPS |
|---|---|---|---|---|---|---|---|---|
| 1 | 3.250 | 2.225 | 1.46 | 15 | 1.125 | 1.112 | 1.01 | 45 |
| 2 | 4.614 | 2.226 | 2.07 | 22 | 1.226 | 1.113 | 1.10 | 82 |
| 4 | 3.066 | 2.229 | 1.38 | 66 | 1.195 | 1.114 | 1.07 | 168 |
| 8 | 4.157 | 2.234 | 1.86 | 97 | 1.195 | 1.117 | 1.07 | 337 |
| 16 | 4.340 | 2.244 | 1.93 | 186 | 1.197 | 1.122 | 1.07 | 672 |
| 32 | 6.293 | 2.264 | 2.78 | 256 | 1.210 | 1.132 | 1.07 | 1,331 |
| 64 | 7.210 | 2.305 | 3.13 | 447 | 1.279 | 1.152 | 1.11 | 2,518 |
| 128 | 8.796 | 3.517 | 2.50 | 732 | 1.409 | 1.193 | 1.18 | 4,571 |
| 256 | 13.133 | 7.033 | 1.87 | 981 | 1.852 | 1.557 | 1.19 | 6,956 |
| 512 | 21.863 | 14.067 | 1.55 | 1,179 | 3.819 | 3.113 | 1.23 | 6,747 |
| 1024 | 47.289 | 28.133 | 1.68 | 1,090 | 6.443 | 6.226 | 1.03 | 7,999 |
| 2048 | 92.084 | 56.267 | 1.64 | 1,119 | 16.264 | 12.452 | 1.31 | 6,338 |

The thread count, and `float32` on the other path (16 threads):

| Threads | `float32`, 1 row (ms) | `float32`, 256 rows (ms) | `bfloat16`, 1 row (ms) | `bfloat16`, 256 rows (ms) |
|---|---|---|---|---|
| 1 | 2.979 | 91.696 | 1.167 | 21.082 |
| 4 | 2.970 | 32.145 | 1.084 | 5.906 |
| 16 | 2.969 | 13.096 | 1.133 | 1.826 |
| 32 | 2.971 | 16.054 | 1.177 | 2.038 |

| Rows | `float32` through MKL (ms) | `float32` through oneDNN (ms) | Rate through oneDNN |
|---|---|---|---|
| 1 | 3.250 | 2.285 | 44.1 GB/s |
| 16 | 4.340 | 2.651 | 38.3 GB/s |
| 256 | 13.133 | 3.827 | 3,367 GFLOPS |
| 2048 | 92.084 | 31.435 | 3,279 GFLOPS |

- **The three statements hold on the CPU.** One `bfloat16` row takes 1.125 ms, 1.01 times `M / BW`. The time stays between 1.195 and 1.279 ms from 2 to 64 rows. It grows from 256 rows, near `B*` = 204.
- **One row does not need more threads.** One thread reads at 41.2 GB/s, 91 % of the roof with 16 threads. The `float32` row takes 2.979 ms with 1 thread and 2.969 ms with 16. The product of 256 rows is 7.0 times faster with 16 threads in `float32` and 11.5 times faster in `bfloat16`.
- **The two machines have the same ridge.** The GPU has 21 times the bandwidth (955 against 45.3 GB/s). It has 20 times the rate (168.4 against 8.28 TFLOPS). `I*` is 176 on the GPU and 183 on the CPU. Each machine thus needs about 200 rows in `bfloat16` to leave the memory roof.
- **The library path decides the compute roof.** The `bfloat16` path is 4.4 times the `float32` path of MKL with one thread (629 against 144 GFLOPS). `float32` through oneDNN is 3.4 times MKL at 256 rows. MKL uses its default path with a kernel for Zen processors here, and oneDNN uses AVX-512. That the MKL kernel is narrower than AVX-512 is inferred from these rates. The kernel was not read.
- **The `float32` path of MKL is far from the bound with few rows**: 1.4 to 3.1 times. Its time also changes between runs. The same product of 1 row takes 3.250 ms in the sweep and 2.969 ms in the thread table.
- **32 threads are slower than 16.** The CPU has 16 cores, and the second thread of a core adds no arithmetic unit.

### Which kernels does vLLM run for one request?

**Purpose.** The vLLM part says that each linear layer goes to `torch.nn.functional.linear`, and that the kernels of a step are those of the sweep. The experiment checks both in the engine.

**Prediction.** One model call makes 115 products. A decode step of one request uses the GEMV kernel for each product. A decode step of two requests uses a GEMM kernel.

**Command.** The script starts the in-process engine without CUDA graphs, replaces `torch.nn.functional.linear` with a wrapper from outside, and runs each product inside the torch profiler. It runs one request, then two requests in one batch.

```bash
CUDA_VISIBLE_DEVICES=1 VLLM_ENABLE_V1_MULTIPROCESSING=0 engines/vllm/env/.venv/bin/python \
    engines/vllm/src/probe_linear_kernels.py 2>&1 | grep PROBE
```

**Outcome.**

```
PROBE torch 2.14.0+cu130, NVIDIA GeForce RTX 4090, capability DeviceCapability(major=8, minor=9)
PROBE dispatch_unquantized_gemm('auto') = cuda_unquantized_gemm
PROBE weight shapes 7, shapes with a skinny GEMM plan: 0
PROBE layers with use_skinny_gemm: 0
PROBE the skinny GEMM kernel of vLLM does not compile on this GPU: DSLUserCodeError: error[CONFIG_UNSUPPORTED_ARCH]: Unsupported GPU architecture 'sm_89'. …
PROBE one request, step 2: 115 products, 115 from utils.py:708
PROBE    18 x weight [8192, 2048] bfloat16, 1 row(s): internal::gemvx::kernel
PROBE    24 x weight [12288, 2048] bfloat16, 1 row(s): internal::gemvx::kernel
…
PROBE two requests, step 2: 115 products, 115 from utils.py:708
PROBE    24 x weight [12288, 2048] bfloat16, 2 row(s): cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_128x2_tn_align8
…
```

Each step has 115 products with 7 weight shapes, and line 708 of `model_executor/layers/utils.py` makes each call. The shape `[2048, 2048]` has 24 products: 18 `out_proj` and 6 `o_proj`. The kernels are those of the table in [the vLLM part](#from-the-function-of-torch-to-the-kernel). The prompt step of one request has 26 rows, and the prompt step of two requests has 48 rows. The output head has 1 row in the first case and 2 rows in the second. vLLM computes scores only for the last token of each request.

The run has no CUDA graph. The statement that the server runs the same kernels stays inferred.

### Does a row get the same result alone and in a batch?

**Purpose.** "Mechanism" says that a `bfloat16` kernel adds in `float32` and that the order of the additions changes the last bit. The experiment checks the first statement on the kernels of cuBLAS, and it measures the second.

**Prediction.** 2,048 terms of 1.0 x 1.0 give 2,048 on each kernel. Most outputs are equal to a `float32` sum that is rounded one time. The GEMV kernel and a GEMM kernel add in different orders. So some outputs of one row differ between a batch of 1 and a batch of 2.

**Command.** Part 6 of the GPU sweep, with seed 0.

**Outcome.** The reference is `torch.nn.functional.linear` on the `float32` copies of `x` and `w`, rounded to `bfloat16`.

| Rows | Outputs equal to the reference | Largest difference, as a part of the largest output | 2,048 terms of 1.0 x 1.0 |
|---|---|---|---|
| 1 | 99.99 % | 0.0022 | 2,048 |
| 2 | 99.87 % | 0.0021 | 2,048 |
| 64 | 99.89 % | 0.0026 | 2,048 |

| The same row, alone and as row 0 of a batch of | Outputs of the row that are equal |
|---|---|
| 2 | 99.89 % |
| 64 | 99.85 % |
| 1,024 | 99.89 % |

Each kernel gives 2,048 for the long sum, so none adds in `bfloat16`. About 1 output in 1,000 differs from the reference, by at most 0.26 % of the largest output. One `bfloat16` step is 0.39 % to 0.78 % of a value, so the differences are single rounding steps. One row has 12,288 outputs, so about 14 of them change when a second request joins the step. A sampler with `temperature` 0 can then select another token when two scores are very near. This is the reason for the batch-invariant mode of vLLM.

### Check yourself

Write the answer first, then run the command.

1. A machine has `P` = 46.4 TFLOPS and `BW` = 955 GB/s. At which row count does a `float32` product with `[12288, 2048]` weights leave the memory roof? `uv run python -c "from topics.gemm.src.roofline import balance_rows; from topics.inference_basics.src.cost import Machine; print(balance_rows(12288, 2048, 4, Machine('gpu', 46.4e12, 955e9, 'measured')))"`
2. How long does a product of 1 row with the output head `[248320, 2048]` take in `bfloat16` at 955 GB/s? Compare with the row `lm_head` of the weight shape table.
3. What does a `bfloat16` accumulator give for 200 terms of 1.0 x 1.0, and for 300 terms? `uv run python -c "import torch; from topics.gemm.src.gemm import product_mixed as p; print([p(torch.ones(1, k, dtype=torch.bfloat16), torch.ones(1, k, dtype=torch.bfloat16), torch.bfloat16).item() for k in (200, 300)])"`
4. A benchmark gives one `bfloat16` matrix of 48 MiB to the CPU 100 times and reports 0.044 ms for one row. Which memory does it measure, and what is the time in a model? See [the working set](#does-a-benchmark-of-one-matrix-measure-the-global-memory).
5. Two requests share a decode step. Which kernel runs `gate_up_proj`, and how much time does the second request add to the 115 products? Run `probe_linear_kernels.py` and read the weight shape table.
