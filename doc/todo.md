# Learning plan

The plan has two tracks: cloud inference with vLLM and on-device inference with llama.cpp. The Apple GPU of the MacBook Pro M5 is part of the on-device track. The plan has four stages: bring-up, the common foundations that are read in both engines, the cloud path, and the on-device path. The list nests: a stage, then a master topic, then its sub-topics. Stage 2 groups its master topics by the four layers of an inference stack: the engine, the server, model compression, and the model. Stage 3 and Stage 4 follow the [inference optimization roadmap](https://www.yuque.com/u41022237/xy0omf/gvrrfvrr72lzeyqw). Each task keeps its place in the plan. A finished task gets `[√]` and its date.

Video sources: the [basic vLLM series](https://space.bilibili.com/3706982481528907/lists/8686810?type=season) (lessons B1 to B19) and the [advanced vLLM series](https://space.bilibili.com/3706982481528907/lists/9076999?type=season) (lessons A1 to A25). They were recorded from 2026-07 to 2026-11, before the vLLM pin. The code at the pin is the reference.

## Repository setup
- [√] Add the four engines as submodules in `engines/{engine}/{engine}` with an `upstream` remote each (2026-12-03)
- [√] Create the root uv application with ruff, pyright, and pytest (2026-12-03)
- [√] Build the vLLM environment from the submodule and serve one chat request (2026-12-03)
- [√] Build llama.cpp for CUDA and for the CPU in `engines/llama.cpp/env/install.sh`, and serve one chat request with `llama-server` (2026-12-07)
- [√] Read the first digest of the original projects (`pull-upstream`) and pin vLLM, llama.cpp, and SGLang to their latest release tags (2026-12-08)
- [√] Pin the models of the notes in `models/catalog.toml`, with the download script `models/src/fetch.py` (2026-12-08)

## Stage 1: bring-up and structure of vLLM and llama.cpp, and bring-up of the Apple GPU

### vLLM (`engines/vllm/`)
- **Bring-up and basic profiling**
  - [√] Run offline batched inference with the `LLM` class in `engines/vllm/src/offline_generate.py` (2026-12-03)
  - [√] Check a running server through its HTTP API in `engines/vllm/test/test_openai_server.py` (2026-12-03)
  - [√] Write `engines/vllm/doc/entrypoints.md`: each way to use vLLM (the `LLM` class, `AsyncLLM`, `vllm serve`, `run-batch`, the CLI clients) and its parameters, with one script for each in `src/` (2026-12-08)
  - [√] Move the vLLM note to Qwen3.5-2B and measure its startup, KV cache, tests, benchmark command, and attention backends again (2026-12-08)
  - [√] Run each command and script of `engines/vllm/doc/entrypoints.md` by hand, and correct the note where a result differs (2026-12-13)
  - [ ] Try the memory and context settings of `vllm serve` (`--gpu-memory-utilization`, `--max-model-len`) and record what the startup log changes
  - [ ] Measure a vLLM baseline with `vllm bench serve` (TTFT, TPOT, throughput) under a fixed protocol and write the profile record
  - [ ] Extend the baseline to long prompts, at half and close to the maximum context of the model, and record TTFT, TPOT, the KV cache use, and the reply
- **Structure** (`doc/architecture.md`)
  - [√] Follow one chat request from the API server through EngineCore and the worker to the token stream (B1, B2, B4, B12) (2026-12-13)
  - [√] Map each topic family (attention, KV cache, scheduling, quantization, speculative decoding, compilation, parallelism, MoE) to its modules (2026-12-13)

### llama.cpp (`engines/llama.cpp/`)
- **Bring-up and basic profiling**
  - [√] Read the model shape and the KV cache size of a GGUF file with `gguf-py` in `engines/llama.cpp/src/gguf_info.py` (2026-12-07)
  - [√] Check a running `llama-server` through its HTTP API in `engines/llama.cpp/test/test_openai_server.py` (2026-12-07)
  - [ ] Move llama.cpp to Qwen3.5-2B: convert the pinned revision to GGUF and measure the llama.cpp note again
  - [ ] Measure a llama.cpp baseline with `llama-bench` on the GPU and on the CPU, and write the profile record
  - [ ] Extend the baseline to long prompts, at half and close to the maximum context of the model (`llama-bench -p`, `-d`), and run the same prompts on `llama-server` to check the reply
- **Structure** (`doc/architecture.md`)
  - [ ] Follow one request of `llama-server` through its slots, `llama_decode`, and the ggml graph
  - [ ] Map each topic family to its modules in `tools/server/`, `src/` (libllama), and `ggml/`

### Apple GPU (`topics/apple_gpu_bringup/`)
- **Toolchain and the Metal compute path**
  - [ ] Map the Metal compute path on the M5: MSL source, library, pipeline state, command queue, command buffer, encoder, dispatch, and completion
  - [ ] Write the theory: the Apple GPU execution model (SIMD group, threadgroup, threadgroup memory, unified memory) and the cost of gelu(A·X + B)
  - [ ] Run gelu(A·X + B) from Swift with each way to load a kernel (source at run time, offline `.metallib`, binary archive, MPS and MPSGraph), with a test against numpy
- **Measurement**
  - [ ] Measure the time of each stage (compile, pipeline state, encode, commit to GPU start, GPU execution), cold and warm, and write the profile record
  - [ ] Sweep the threadgroup size, and compare separate kernels with one fused kernel for a GEMV shape and a GEMM shape
- **Metal 4**
  - [ ] Port the harness to Metal 4 (command allocator, argument table, residency set, `MTL4Compiler`) and compare its stage times with Metal 3
  - [ ] Compare a `simdgroup_matrix` GEMM with the tensor matmul of Metal Performance Primitives on the neural accelerators of the M5

## Stage 2: common foundations, each read in vLLM and in llama.cpp

### Inference basics (`topics/inference_basics/`)
- [√] Write the theory of `inference_basics.md`: the generation loop, one decoder step of Qwen3.5-2B, prefill against decode, and TTFT, TPOT, and throughput (2026-12-13)
- [√] Map each step of the theory to its code in vLLM, with links to the engine notes (2026-12-13)
- [ ] Map each step of the theory to its code in llama.cpp, with links to the engine notes
- [√] Predict TTFT from the prompt length and TPOT from the weight bytes, then measure both on one vLLM server (2026-12-13)

### Inference engine

#### Runtime (`engines/{engine}/doc/`)
- **Engine loop**
  - [√] vLLM: study the busy loop of EngineCore and how a request becomes a `Request`, in `engine_core.md` (B5 to B7) (2026-12-14)
  - [ ] llama.cpp: study the slots and the task loop of `llama-server`, in `server.md`
- **Model step**
  - [√] vLLM: study Model Runner V2 from the scheduler output to the output token, in `model_runner.md` (B16, B17, B19) (2026-12-14)
  - [ ] llama.cpp: study `llama_decode` from the batch to the logits and the sampler chain, in `decode.md`

#### KV cache (`topics/kv_cache/`)
- [√] Write the theory of `kv_cache.md`: prefill and decode, what a decoder caches, and its size per token with MHA, GQA, and MQA (2026-12-14)
- [√] Implement a small decoder with and without a KV cache in `src/`, with a test that compares the two (2026-12-14)
- [√] Read where vLLM holds the KV cache of one request, and check the size formula against its startup log (2026-12-14)
- [ ] Read where llama.cpp holds the KV cache of one request, and check the size formula against its startup log
- **KV cache management** (`paged_attention/`, `prefix_caching/`, `kv_offload/`)
  - [ ] Write the theory of `paged_attention.md`: static allocation, fragmentation, the block table, and copy-on-write
  - [ ] vLLM: study KVCacheConfig from planning to the GPU KV cache tensors in `kv_cache_manager.md`, and explain the KV cache size that the server log reports (B8 to B11)
  - [ ] Read decode attention with a paged KV cache in vLLM (A4) and the cells of `llama_kv_cache` in llama.cpp
  - [ ] Study prefix caching: hashed blocks in vLLM against the prompt cache of the `llama-server` slots (`--cache-reuse`)
  - [ ] Study KV offload: estimate the cost of a transfer over PCIe, then measure `--no-kv-offload` in llama.cpp

#### Batching and scheduling (`topics/continuous_batching/`)
- [ ] Write the theory: static against continuous batching, and chunked prefill
- [ ] vLLM: study continuous batching and chunked prefill in the scheduler, in `scheduler.md` (B13, B14)
- [ ] Read how `llama-server` batches its slots (`--parallel`, `--cont-batching`)
- [ ] Measure throughput and latency against the number of parallel requests on both engines, and write the record

#### Kernels (`topics/gemm/`)
- **GEMM and GEMV**
  - [√] Study GEMM and GEMV with the roofline model, and measure both on the RTX 4090 and on the Ryzen 9 9950X (2026-12-14)

#### Graph conversion and compilation (`topics/compilation/`)
- [ ] Write the theory of `compilation.md`: eager execution against a static graph, graph capture, and conversion to ONNX, TensorRT, and GGUF
- [ ] Read where vLLM runs the PyTorch modules eagerly, and where llama.cpp builds and runs its ggml graph

#### Decoding acceleration (`topics/speculative_decoding/`)
- [ ] Write the theory of speculative decoding: draft and verify, the acceptance rule, and the speed against the acceptance rate (A12)
- [ ] Measure the acceptance rate and the speed of a draft model in vLLM and in llama.cpp (`--model-draft`)

### Inference server

#### Request routing and load balancing (`topics/request_routing/`)
- [ ] Write the theory: round-robin, least-load, and prefix-aware routing, and why a KV cache makes a server stateful
- [ ] Read how `llama-server` selects a slot for a request (`--slot-prompt-similarity`)
- [ ] Put two vLLM servers behind a router, and compare the prefix cache hits of round-robin and prefix-aware routing

#### Distributed serving and disaggregation (`topics/parallelism/`)
- [ ] Write the theory of `parallelism.md`: the five parallelism modes, prefill and decode disaggregation, and the bytes that each one moves between devices
- [ ] Read how llama.cpp splits one model over two GPUs (`--split-mode`, `--tensor-split`)

#### Resource management and provisioning (`topics/provisioning/`)
- [ ] Write the theory: capacity from a latency target, the signals for autoscaling (queue length, KV cache use), and the cold start
- [ ] Predict how many parallel users one RTX 4090 serves under a P99 TTFT target, then check it under load

### Model compression

#### Quantization (`topics/quantization/`)
- [ ] Write the theory: number formats, symmetric and asymmetric quantization, and the granularity (tensor, channel, group)
- [ ] Quantize one tensor from FP16 to INT8 by hand in `src/`, with a test against the PyTorch result
- [ ] Compare FP16, INT8, and INT4 of one model in vLLM and in llama.cpp: memory, throughput, and perplexity in one table
- **Post-training methods**
  - [ ] Study GPTQ and AWQ for weight-only quantization (A8, A9)
  - [ ] Study SmoothQuant and W8A8 computation (A10)

#### Pruning (`topics/pruning/`)
- [ ] Write the theory of `pruning.md`: unstructured and structured sparsity, the magnitude score, and the speed that each one gives
- [ ] Prune one model by magnitude at several sparsity levels in `src/`, and measure the perplexity and the speed

#### Distillation (`topics/distillation/`)
- [ ] Write the theory of `distillation.md`: logit and feature distillation, and the student as a small model or a draft model
- [ ] Measure one distilled student against its teacher on both engines: memory, throughput, and perplexity

### Model architecture

#### Attention (`topics/attention/`)
- [√] Write the theory of `attention.md`: the cost of full attention in prefill and in decode, and the map of the kernels and the algorithm variants (2026-12-14)
- [√] Implement the baseline full attention in `topics/attention/src/`, with a test against `scaled_dot_product_attention` of PyTorch (2026-12-14)
- [√] Read how vLLM selects and calls the attention backend of Qwen3.5-2B, and measure the attention part of a long prompt (2026-12-14)
- **FlashAttention** (`flash_attention/`)
  - [ ] Write the theory of FlashAttention: tiling and online softmax (v1), the work split (v2), and the asynchronous pipeline (v3, Hopper only) (A1 to A3)
  - [ ] Implement tiled attention with online softmax in plain tensor operations in `flash_attention/src/`, with a test against the baseline
  - [ ] Read the `FLASH_ATTN` backend of vLLM (B18) and `ggml_flash_attn_ext` with its CUDA kernels in llama.cpp
  - [ ] Compare `FLASH_ATTN`, `TRITON_ATTN`, and `FLASHINFER` in vLLM, and `--flash-attn` on and off in llama.cpp, and write the profile records
- **Linear attention** (`linear_attention/`)
  - [ ] Write the theory of linear attention: the kernel feature map, the parallel form, the recurrent form with its fixed-size state, and the path to Gated DeltaNet and KDA (A7)
  - [ ] Implement linear attention in the parallel and the recurrent form in `linear_attention/src/`, with a test that the two forms agree
  - [ ] Read the Gated DeltaNet layers of Qwen3.5-2B in vLLM (`LinearAttentionBackend`) and `llama-memory-recurrent` in llama.cpp

## Stage 3: cloud inference with vLLM

### Serving performance
- **Load and metrics**
  - [ ] Compare an offline benchmark with online serving: Poisson arrivals with `vllm bench serve --request-rate`, P50 and P99 against the load
  - [ ] Read the Prometheus metrics of vLLM under load (running and waiting requests, `vllm:kv_cache_usage_perc`, TTFT, TPOT)
- **Structured output**
  - [ ] Study structured output with xgrammar in vLLM

### Compilation (`topics/compilation/`)
- **CUDA graphs**
  - [ ] Study CUDA graphs, and measure decode with and without them (A18)
- **Operator fusion**
  - [ ] Study operator fusion: write one fused kernel in Triton and compare it with the separate operators
  - [ ] Study `torch.compile` and its fusion in the compile path of vLLM (A18)

### Distributed serving (`topics/parallelism/`)
- **Parallelism modes**
  - [ ] Study tensor parallelism and measure it on the two RTX 4090 over PCIe (A19)
  - [ ] Study pipeline parallelism and measure it on the two RTX 4090 (A20)
  - [ ] Study context parallelism and data parallelism, read only (A21, A22)
- **Disaggregation**
  - [ ] Study prefill and decode disaggregation and the transfer of the KV cache (B15)

### Speculative decoding (`topics/speculative_decoding/`)
- [ ] Study EAGLE: reuse of features and continuous drafting (A14)
- [ ] Study MTP: the training objective and its use in decoding (A15)
- [ ] Study Medusa, DFlash, and DSpark (A13, A16, A17), with DSpark read in DeepInfer

### Models of the cloud
- **Attention of large models** (`topics/attention/`)
  - [ ] Analyze the FlashAttention kernel with `teach-ai-kernel` on the RTX 4090, in `flash_attention/`
  - [ ] Study MLA: low-rank compression, matrix absorption, and decoupled RoPE, in `mla/` (A5)
  - [ ] Study sparse attention with its memory pool, in `sparse_attention/` (A6)
  - [ ] Study sliding-window attention with its memory pool, in `sliding_window_attention/` (A6)
- **MoE** (`topics/moe/`)
  - [ ] Study fused MoE and run it with a small MoE model (A23)
  - [ ] Study expert parallelism and EPLB, read in vLLM and DeepInfer (A24, A25)
- **FP8** (`topics/quantization/`)
  - [ ] Study FP8 weights, activations, and KV cache, and measure them on the RTX 4090 (A11)

### Engines
- [ ] Read the scheduler and the parallelism modes of DeepInfer (read-only)

## Stage 4: on-device inference with llama.cpp

### CPU inference
- [ ] Explain with the roofline why decode on the CPU is bound by memory bandwidth, and measure tokens per second against the thread count
- **SIMD**
  - [ ] Read the SIMD paths of `ggml_vec_dot_f32` in `ggml/src/ggml-cpu/` and find the path that the Ryzen 9 9950X uses
- **Threads and memory access**
  - [ ] Study the thread pool (`ggml_graph_compute_thread`) and core binding, and read `perf stat` for cache misses and context switches

### Offload and memory
- [ ] Study partial offload: predict, then measure the speed against `-ngl` on one RTX 4090
- [ ] Study the load modes of a model (`--load-mode`, mmap) and measure the startup time and the page faults

### GGUF and low-bit quantization (`topics/quantization/gguf/`)
- **GGUF format**
  - [ ] Study the GGUF format: list the metadata and the tensors of one file with `gguf-py`, and draw its layout
  - [ ] Convert one Hugging Face model to GGUF with `convert_hf_to_gguf.py` and `llama-quantize`, and check the parity of its output
- **Low-bit quantization**
  - [ ] Study k-quants, i-quants, and the importance matrix in `ggml-quants.c`
  - [ ] Compare Q8_0, Q5_K_M, Q4_K_M, and IQ4_XS: file size, speed, and perplexity with `llama-perplexity`
  - [ ] Study the quantized KV cache (`-ctk`, `-ctv`)

### Backends and features
- [ ] Build llama.cpp with the CPU, the CUDA, and the Vulkan backend, and study how ggml registers and schedules a backend
- [ ] Study structured output with GBNF grammars (`--grammar`)

### ARM and packaging (needs an ARM or Android device)
- **Cross-compilation**
  - [ ] Cross-compile llama.cpp to `arm64-v8a` with the Android NDK and run a GGUF model on the device
  - [ ] Read the NEON and KleidiAI paths of ggml and measure them on the device
- **Offline app**
  - [ ] Package an offline app on `llama.h`: the JNI bridge of `examples/llama.android`

## Extra topics

### Hardware-software codesign (`topics/codesign/`)
- [√] Explain why Amazon Ergo has a sliding window in 48 of its 64 layers and how that shape fits Trainium3, and count the blocks of each KV cache group of gpt-oss-20b in vLLM (2026-12-14)

## Parked

### SGLang
- [ ] Build the SGLang environment (`engines/sglang/env/install.sh`) and serve the same model as vLLM
- [ ] Write the engine map of SGLang and map each topic family to its modules
- [ ] Study the scheduler and the memory pools of SGLang in module study notes
- [ ] Add the SGLang part to the topic notes, with the radix tree for prefix caching and the overlap scheduler first
