# Apple GPU bring-up - How one Metal kernel goes from source to result on the M5, and what each stage costs

**Last Updated**: 2026-12-18
**Status**: experiment (bring-up: one kernel, its stages, cold and warm)
**SDK**: Xcode 27.3 (27C47), macOS SDK 27.3

A GPU does not run a kernel by itself. A host program finds the device, compiles the kernel, makes a pipeline state, writes the commands into a command buffer, and commits it. On an Apple GPU this host side is Metal. The first call of a kernel can then take much longer than the kernel itself. A single wall-clock time does not show where the extra time goes.

This note follows one call of Y = gelu(A X + B) on the Apple M5 of the MacBook Pro, through each stage of the Metal compute path. It names the stages and the Apple GPU terms that they use, and it gives the cost of the example. Then it measures each stage with an empty and with a full shader cache. The tasks that follow (each way to load a kernel, the threadgroup sweep, Metal 4) start from this harness.

## Theory

### Why it exists

The simplest way to time a kernel is a host clock around the whole program. The running example is one call with M = K = N = 1024. From the first Metal call to the result, that clock gives 60.1 ms when the shader cache is empty, and 19.7 ms when it is full. The GPU executes the kernel in 5.83 ms in both cases. So between 70 % and 90 % of the first call is not the kernel. The one number cannot say which stage takes that time, or which part a cache or a different load path removes. The numbers come from the experiment below (record `20261218_apple_gpu_gelu_stages`).

### Mechanism

The running example is one fused layer: a matrix product, a bias, and the GELU activation, in one kernel.

| Symbol | Meaning | Type | Shape (axes) |
|---|---|---|---|
| `A` | the weight matrix | float32 | `[M, K]` (output row, reduction index) |
| `X` | the input | float32 | `[K, N]` (reduction index, column) |
| `B` | the bias, one value per output row | float32 | `[M]` (output row) |
| `v` | the pre-activation of one element, `B[row] + Σ_k A[row, k] X[k, col]` | float32 | scalar per thread |
| `Y` | the output, `gelu(v)` | float32 | `[M, N]` (output row, column) |
| `M`, `K`, `N` | the sizes, 1024 each in the example | uint32 | |

GELU uses its tanh form: `gelu(v) = 0.5 v (1 + tanh(√(2/π) (v + 0.044715 v³)))`.

The kernel `linear_gelu` gives one thread to one element of `Y` ([`linear_gelu.metal`](../src/Sources/gelu_stages/Kernels/linear_gelu.metal)). The thread loops along `K` and contracts `k`, adds `B[row]`, and applies GELU. The grid has `N` threads along x (the column) and `M` threads along y (the row).

| Step | Equation | Input → output | Count for the example |
|---|---|---|---|
| grid | one thread per `(col, row)` | `[N, M]` threads | `1024 × 1024 = 1,048,576` threads |
| threadgroup | `32 × 8` threads share one group | threads → groups | `(1024/32) × (1024/8) = 4096` threadgroups |
| SIMD group | 32 threads run one instruction stream | groups → SIMD groups | `1,048,576 / 32 = 32,768` SIMD groups |
| contraction | `v = B[row] + Σ_k A[row, k] X[k, col]`, along `K` | `A [M, K]`, `X [K, N]`, `B [M]` → `v` per thread | 1024 multiply-adds per thread |
| activation | `Y[row, col] = gelu(v)` | `v` → `Y [M, N]` | one `tanh` per thread |

Three Apple GPU terms carry the rest of the note:

- **SIMD group**: the 32 threads that the GPU runs together. The pipeline state reports the width as `threadExecutionWidth` = 32 on the M5 (`MTLComputePipeline.h:269`, run and observed).
- **Threadgroup**: the threads that run on one GPU core together and can share threadgroup memory. The limit for this kernel is `maxTotalThreadsPerThreadgroup` = 1024 (`MTLComputePipeline.h:263`, run and observed). The example uses 32 × 8 = 256.
- **Unified memory**: the CPU and the GPU use one memory. `hasUnifiedMemory` is true on the M5 (`MTLDevice.h:515`, run and observed). A buffer in `MTLStorageModeShared` (`MTLResource.h:84`) is read by both sides with no copy.

The host side goes through nine stages. The first six run one time per process. The last four run for each call.

```mermaid
flowchart LR
    D[device] --> Q[command queue]
    Q --> L[library]
    L --> F[function]
    F --> P[pipeline state]
    P --> Bu[buffers]
    Bu --> E[encode]
    E --> S[commit: wait for the GPU]
    S --> G[GPU execution]
    G --> C[completion]
```

| Stage | Swift call (Objective-C name in the SDK) | What it makes or does | SDK |
|---|---|---|---|
| device | `MTLCreateSystemDefaultDevice()` | the object of the GPU | `MTLDevice.h:130` |
| command queue | `device.makeCommandQueue()` (`newCommandQueue`) | the queue that orders command buffers | `MTLDevice.h:644` |
| library | `makeLibrary(source:options:)` or `makeDefaultLibrary(bundle:)` | MSL text compiled to AIR, or a `.metallib` with AIR loaded | `MTLDevice.h:787`, `:760` |
| function | `library.makeFunction(name:)` | the handle of `linear_gelu` in the library | `MTLLibrary.h:484` |
| pipeline state | `device.makeComputePipelineState(function:)` | the GPU binary of the function, compiled from AIR | `MTLDevice.h:835` |
| buffers | `device.makeBuffer(bytes:length:options:)` | `A`, `X`, `B`, `Y` in shared memory | `MTLDevice.h:689`, `:683` |
| encode | `makeCommandBuffer()`, `makeComputeCommandEncoder()`, `setBuffer`, `setBytes`, `dispatchThreads`, `endEncoding()` | one command buffer with one dispatch | `MTLCommandQueue.h:34`, `MTLCommandBuffer.h:395`, `MTLComputeCommandEncoder.h:71`, `:65`, `:243`, `MTLCommandEncoder.h:101` |
| commit, GPU, completion | `commit()`, `waitUntilCompleted()`, `gpuStartTime`, `gpuEndTime` | the GPU runs the command buffer, then the CPU sees the end | `MTLCommandBuffer.h:306`, `:354`, `:289`, `:294` |

The compile has two halves. The Metal front end compiles MSL to AIR, the intermediate form of Apple. The back end compiles AIR to the binary of this GPU when the pipeline state is made. A `.metallib` holds AIR that the build compiled (`swift build` does it for `Kernels/*.metal`), so it skips the front end but not the back end. Metal keeps both results in a shader cache of the user (`getconf DARWIN_USER_CACHE_DIR`, then `com.apple.metal/`), so a second process skips the compiles that the first one did. After a run of the source path, `com.apple.metal/` holds `32024/libraries.data` and `16777235_339/functions.data` (run and observed). The names suggest one file for each half of the compile. That is an inference, but the warm times below drop for both halves.

The three GPU times share one clock. `gpuStartTime` and `gpuEndTime` are "the host time in seconds" when the GPU starts and ends the command buffer (`MTLCommandBuffer.h:287`). The harness reads the host clock with `CACurrentMediaTime()`, so it subtracts the two directly. The run confirms it: in all 2000 dispatches of the experiment, the GPU start comes after the commit and the GPU end comes before the wait returns.

### Cost

| Quantity | Formula | Example |
|---|---|---|
| floating-point operations | `2 M K N` (one multiply and one add per term) | `2 × 1024³ = 2,147,483,648` FLOP |
| GELU | `M N` evaluations of `tanh` | 1,048,576 |
| smallest traffic to memory | `4 (M K + K N + M + M N)` bytes, each value read or written one time | `4 × (3 × 1,048,576 + 1024) = 12,587,008` B (12.6 MB) |
| arithmetic intensity | FLOP / byte | `2,147,483,648 / 12,587,008 = 170.6` FLOP/B |
| loads that the naive kernel issues | `M N × 2 K × 4` bytes, each thread reads its row of `A` and its column of `X` | 8,589,934,592 B (8.6 GB) |

With a reuse of each value, the call is compute-bound (170.6 FLOP/B). The naive kernel reads every element of `A` and `X` 1024 times, so the caches must serve almost 700 times the smallest traffic. The peak FP32 rate and the memory bandwidth of the M5 GPU are not measured here (`.claude/skills/teach-ai-system/reference.md`, local). The threadgroup sweep task places the kernel on the roofline.

The stages have two kinds of cost. The six setup stages cost one time per process, and the cache decides the size of two of them. The four dispatch stages cost each call. A server that keeps one process and one pipeline state pays the dispatch stages only.

### Variants and trade-offs

| Way to get the kernel | What it changes | What it costs | Measured here |
|---|---|---|---|
| MSL source at run time | the program compiles the text | the front end and the back end, unless the cache holds both | yes |
| `.metallib` from the build | the build runs the front end | the back end at the first pipeline state, unless the cache holds it | yes |
| binary archive (`MTLBinaryArchive`) | the program stores GPU binaries itself | a file per GPU and OS version | no (next task) |
| Metal 4 compiler (`MTL4Compiler`) | explicit compile calls with their own queue | a new API | no (Metal 4 task) |

## Experiment

### Setup

| Item | Value | Source |
|---|---|---|
| Machine | MacBook Pro, Apple M5: 10 CPU cores (4 performance, 6 efficiency), 10 GPU cores, 16 GiB unified memory | `sysctl`, `system_profiler SPDisplaysDataType` |
| OS and tools | macOS 26.6.2, Xcode 27.3 (27C47), SDK 27.3, Swift 6.4.4, Metal Toolchain 27C47 | `sw_vers`, `xcodebuild -version`, `swift --version`, `xcodebuild -showComponent MetalToolchain` |
| Python | the root uv environment: Python 3.12.13, numpy, no new dependency | `uv sync` |
| Device state | AC power, low-power mode off, temperature not read | `pmset -g batt`, `pmset -g` |

The bring-up needs two installs from Apple and the uv environment, and nothing from Homebrew:

1. Install Xcode from the App Store, then start it one time. The start installs the system components (`xcodebuild -checkFirstLaunchStatus` returns 0).
2. Download the Metal Toolchain. Xcode 27.3 does not include it, and `xcrun metal` fails without it:

   ```bash
   xcodebuild -downloadComponent MetalToolchain      # 838.9 MB on 2026-12-18
   xcrun metal --version                             # Apple metal version 32023.928
   ```

3. Build the root Python environment: `uv sync`.

A compile of MSL at run time worked before the Metal Toolchain was installed (run and observed), because the Metal framework of the OS compiles the text. `xcrun metal` and the `.metallib` of `swift build` need the toolchain.

The code:

```
topics/apple_gpu_bringup/
├── src/
│   ├── Package.swift                    # SwiftPM: one executable, macOS 26, Kernels/ as a processed resource
│   ├── .swift-format, .clang-format     # format rules of the Swift and the MSL files
│   ├── Sources/gelu_stages/
│   │   ├── Kernels/linear_gelu.metal    # the kernel: one thread per element of Y
│   │   ├── Setup.swift                  # device, queue, library (source or metallib), function, pipeline state, each timed
│   │   ├── Dispatch.swift               # buffers, encode, commit, wait, and the four dispatch times
│   │   ├── Report.swift                 # fixed inputs, the CPU check, the JSON report
│   │   └── GeluStages.swift             # command line: run (timing) and check (files in, Y out)
│   ├── measure.py                       # starts the program per cell, clears the cache for cold, writes the record
│   └── report.py                        # writes the team report doc/progress/apple_gpu_bringup/ from the record
├── test/test_linear_gelu.py             # the GPU against numpy, both library paths
└── doc/records/profiles/20261218_apple_gpu_gelu_stages/record.json
```

Build and run one process:

```bash
swift build -c release --package-path topics/apple_gpu_bringup/src
$(swift build -c release --package-path topics/apple_gpu_bringup/src --show-bin-path)/gelu_stages run --library source
```

The program prints one JSON object: the device facts, the six setup times, one entry per dispatch, and `maxAbsError`. That value compares 512 elements of `Y` with a Double computation on the CPU.

### Does the kernel compute gelu(A X + B)?

Purpose: each time below is valid only when the kernel gives the right `Y`. Prediction: the result matches a float64 computation within a few float32 units in the last place. It is not bit-exact, because the GPU sums in another order and fuses each multiply and add.

```bash
uv run pytest topics/apple_gpu_bringup
```

The test writes `A`, `X`, `B` for `M = 64`, `K = 96`, `N = 48` with seed 0, runs `gelu_stages check` for both library paths, and compares `Y` with numpy in float64 at `atol = 1e-5`. Result on 2026-12-18: 2 passed. The largest error was 5.3e-7 for both paths, about 2 units in the last place of `max |Y|` = 2.0. In the timing runs (`M = K = N = 1024`), `maxAbsError` was 1.81e-6 in every process.

### How long does each stage take, cold and warm?

Purpose: find which stages make the first call slow, and which part the shader cache removes. Environment: the Setup table, the code at branch `notes/apple_gpu_bringup` from commit `223913d`, `M = K = N = 1024`, threadgroup 32 × 8, release build, 2026-12-18.

Prediction: with an empty cache, the library and the pipeline state take most of the first call. With a full cache, both are small. The source path pays the front end and the back end, and the `.metallib` path pays the back end only. The per-call stages other than the GPU are small next to 5.8 ms.

```bash
uv run python -m topics.apple_gpu_bringup.src.measure --out topics/apple_gpu_bringup/doc/records/profiles
```

The script runs 20 processes per cell. A cold process starts after the script deletes the shader cache. A warm cell starts with one process that fills the cache, and the script discards it. Each process runs 5 warm-up dispatches and 20 repeats. The tables give the median with the minimum and the maximum. The record is [`records/profiles/20261218_apple_gpu_gelu_stages/record.json`](records/profiles/20261218_apple_gpu_gelu_stages/record.json), and the raw JSON of each process is in `raw/` next to it (not tracked).

Setup stages, one time per process (ms):

| Stage | source, cold | source, warm | metallib, cold | metallib, warm |
|---|---|---|---|---|
| device | 11.08 [10.69, 23.78] | 10.96 [10.63, 14.92] | 10.78 [10.62, 11.03] | 10.69 [10.46, 11.44] |
| command queue | 0.38 | 0.38 | 0.38 | 0.38 |
| library | **20.23** [19.71, 22.90] | 0.26 | 0.26 | 0.24 |
| function | 0.01 | 0.00 | 0.01 | 0.01 |
| pipeline state | **11.15** [10.95, 12.34] | 0.24 | **25.23** [24.98, 25.47] | 0.29 |
| buffers (12.6 MB) | 0.59 | 0.52 | 0.55 | 0.52 |
| first result (setup + first dispatch) | **60.14** [50.81, 74.50] | 19.68 [19.13, 24.01] | **44.61** [44.01, 54.83] | 19.26 [18.97, 20.08] |

Dispatch stages (ms). The first dispatch is the first call of each process. The steady values pool the 20 repeats of 20 processes (400 dispatches):

| Stage | first, source cold | first, other cells | steady, all cells |
|---|---|---|---|
| encode | 0.157 | 0.124 to 0.152 | 0.008 |
| commit to GPU start | 1.146 | 1.040 to 1.101 | 0.109 |
| GPU execution | **15.825** [5.835, 16.400] | 5.827 to 5.844 | **5.83** [5.82, 6.51] |
| GPU end to wait return | 0.108 | 0.102 to 0.113 | 0.084 |
| total | 17.289 | 7.105 to 7.198 | 6.04 to 6.09 |

What the values mean:

- The cache decides the first call. The cold library and the cold pipeline state take 31.4 ms on the source path (20.23 + 11.15) and 25.5 ms on the `.metallib` path (0.26 + 25.23). With a full cache, both paths take about 0.5 ms for the two stages, and the first result drops to about 19.5 ms.
- The prediction holds for the source path: it pays the front end (20.2 ms) and the back end (11.2 ms). The `.metallib` path skips the front end, but its back end takes 25.2 ms, more than twice the back end of the source path. The cause is not measured. One possible cause is other compile options in the `.metallib` that `swift build` makes. The next task compares the two binaries.
- With a full cache, the device (10.7 to 11.1 ms) is the largest setup stage. A long-lived process pays it one time.
- The first dispatch has a fixed extra cost. Its encode takes 0.12 to 0.16 ms against 0.008 ms in steady state. Its commit takes about 1.1 ms against 0.11 ms.
- The first GPU execution of the source-cold processes took 15.8 ms in most processes, against 5.83 ms in all other cells. The `.metallib`-cold cell had one such process (maximum 15.99 ms). The cause is not measured. A lower GPU clock after the idle time of the compile is an inference, and the temperature and the clock were not read.
- In steady state the GPU executes the kernel in 5.83 ms, which is 368 GFLOP/s (2,147,483,648 FLOP / 5.83 ms). The host stages around it add 0.2 ms per call (6.04 − 5.83).

Deviations from the protocol of `profile-ai` are in the record. The user asked for this measurement, but did not confirm the table of instruments before the run. No parity record exists. The pytest test and `maxAbsError` take its place for this bring-up.

### Check yourself

1. Predict the first result of a warm process on the source path if you remove `com.apple.metal/` but keep the program the same. Then run the cold cell of `measure.py` with `--processes 3`.
2. Which stage of the table does a server with one long-lived process pay for each request? Check it against the steady column.
3. Predict the GPU time for `M = K = N = 512`, from the FLOP count. Run `gelu_stages run --m 512 --k 512 --n 512` and compare.
4. Why does the parity test use `atol = 1e-5` and not an exact match? Read the comment in `test_linear_gelu.py`, then change the order of the sum in the kernel and run the test.
