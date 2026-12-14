"""Print how vLLM runs the full attention of Qwen3.5-2B: the backend of each layer, the calls of a step, and their time.

The script starts the in-process engine without CUDA graphs, so each attention call is a Python call. It
wraps methods of vLLM classes from outside, and it changes no vLLM code. It prints four parts:

1. The attention backend of each layer, and the FlashAttention version of this GPU.
2. The attention call of the first full-attention layer for one chat request: the shapes of the prompt
   step and of the first decode step. With `--save-dir`, it writes the queries, the keys and the values
   that the kernel read, and the output of the kernel to one file for each of the two steps.
3. A sweep over the prompt length. Each step is timed by its parts: the model call, the three kinds of
   block, and the attention kernel call inside the attention block. `torch.cuda.synchronize` runs before
   and after each part, so a time holds the GPU work of that part.
4. The GPU kernels of the attention call, from the torch profiler, for the same prompt lengths.

Run from the repository root:

    CUDA_VISIBLE_DEVICES=1 VLLM_ENABLE_V1_MULTIPROCESSING=0 engines/vllm/env/.venv/bin/python \
        engines/vllm/src/probe_attention.py --save-dir archive/attention 2>&1 | grep PROBE
"""

import argparse
import functools
import json
import random
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch
from catalog import model_ref
from torch.profiler import ProfilerActivity, profile
from vllm import LLM, SamplingParams
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import QwenGatedDeltaNetAttention
from vllm.model_executor.models.qwen3_moe import Qwen3MoeMLP
from vllm.model_executor.models.qwen3_next import Qwen3NextAttention
from vllm.models.qwen3_5.nvidia.model import Qwen3_5Model
from vllm.v1.attention.backends.flash_attn import FlashAttentionImpl
from vllm.v1.engine.core_client import InprocClient

QUESTION = "In one sentence, what is a KV cache in LLM inference?"
FIRST_ATTENTION_LAYER = "layers.3.self_attn.attn"

state: dict[str, Any] = {"mode": "off", "steps": [], "shapes": [], "captures": [], "kernels": []}


def timed(cls: type, method: str, part: str) -> None:
    """Wrap `cls.method` so that a call in a timed step adds its GPU time to the part `part` of that step."""
    original = getattr(cls, method)

    @functools.wraps(original)
    def call(self: Any, *args: Any, **kwargs: Any) -> Any:
        if state["mode"] != "time":
            return original(self, *args, **kwargs)
        if part == "model":
            state["steps"].append(defaultdict(float))
        torch.cuda.synchronize()
        start = time.perf_counter()
        out = original(self, *args, **kwargs)
        torch.cuda.synchronize()
        state["steps"][-1][part] += time.perf_counter() - start
        return out

    setattr(cls, method, call)


def short(kernel: str) -> str:
    """A kernel name without its template arguments."""
    return kernel.removeprefix("void ").split("<")[0].split("(")[0].strip()


def gather_cache(kv_cache: torch.Tensor, block_ids: torch.Tensor, seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The keys and the values of one request, `[H_kv, T, d_h]` each, from the pages `[blocks, H_kv, N, 2 * d_h]`."""
    pages = kv_cache[block_ids.long()]
    rows = pages.transpose(0, 1).reshape(pages.shape[1], -1, pages.shape[-1])[:, :seq_len]
    key, value = rows.split(rows.shape[-1] // 2, dim=-1)
    return key.clone(), value.clone()


def watch_attention_call() -> None:
    """Wrap the attention call of the backend: its shapes, its inputs and output, and its GPU kernels."""
    original = FlashAttentionImpl.forward

    def forward(
        self: Any, layer: Any, query: Any, key: Any, value: Any, kv_cache: Any, attn_metadata: Any, *a: Any, **k: Any
    ) -> Any:
        first = layer.layer_name.endswith(FIRST_ATTENTION_LAYER)
        if state["mode"] == "kernels":
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                out = original(self, layer, query, key, value, kv_cache, attn_metadata, *a, **k)
                torch.cuda.synchronize()
            events = [e for e in prof.events() or [] if e.device_type.name == "CUDA" and not e.name.startswith("Mem")]
            state["kernels"].append(
                {
                    "tokens": query.shape[0],
                    "names": [short(e.name) for e in events],
                    "seconds": sum(e.device_time_total for e in events) * 1e-6,
                }
            )
            return out
        out = original(self, layer, query, key, value, kv_cache, attn_metadata, *a, **k)
        if state["mode"] == "time" and first:
            state["steps"][-1]["tokens"] = query.shape[0]
        if state["mode"] == "shapes" and first:
            n = attn_metadata.num_actual_tokens
            table = attn_metadata.block_table
            state["shapes"].append(
                f"query {list(query.shape)} {str(query.dtype)[6:]}, kv_cache {list(kv_cache.shape)}, "
                f"seq_lens {attn_metadata.seq_lens.tolist()}, block_table {list(table.shape)}, "
                f"causal {attn_metadata.causal}, max_query_len {attn_metadata.max_query_len}, "
                f"max_num_splits {attn_metadata.max_num_splits}, scale {self.scale}"
            )
            seq_len = int(attn_metadata.seq_lens[0])
            blocks = -(-seq_len // kv_cache.shape[2])
            cache_key, cache_value = gather_cache(kv_cache, table[0, :blocks], seq_len)
            state["captures"].append(
                {
                    "q": query[:n].transpose(0, 1).clone().cpu(),
                    "k": cache_key.cpu(),
                    "v": cache_value.cpu(),
                    "out": k["output"][:n].transpose(0, 1).clone().cpu(),
                    "scale": self.scale,
                }
            )
        return out

    FlashAttentionImpl.forward = forward  # type: ignore[method-assign]


def prompt_ids(tokenizer: Any, length: int, seed: int) -> list[int]:
    """`length` token ids of common English words in a random order, so that two prompts share no prefix."""
    words = [
        "the",
        "of",
        "and",
        "to",
        "in",
        "is",
        "that",
        "for",
        "it",
        "as",
        "was",
        "with",
        "be",
        "by",
        "on",
        "not",
        "he",
        "this",
        "are",
        "or",
        "his",
        "from",
        "at",
        "which",
        "but",
        "have",
        "an",
    ]
    ids = [tokenizer.encode(" " + word, add_special_tokens=False)[0] for word in words]
    rng = random.Random(seed)
    return [rng.choice(ids) for _ in range(length)]


def ms(seconds: float) -> str:
    """A time in milliseconds with three decimals."""
    return f"{seconds * 1e3:9.3f}"


def main() -> None:
    """Start the engine and print the four parts."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lengths", type=int, nargs="+", default=[128, 512, 2048, 8192, 32768, 131072, 260000])
    parser.add_argument("--max-tokens", type=int, default=6)
    parser.add_argument("--save-dir", type=Path, help="write the tensors of part 2 and the values of part 3 here")
    args = parser.parse_args()

    timed(Qwen3_5Model, "forward", "model")
    timed(Qwen3MoeMLP, "forward", "mlp")
    timed(QwenGatedDeltaNetAttention, "forward_cuda", "gated_delta_net")
    timed(Qwen3NextAttention, "forward", "attention_block")
    timed(FlashAttentionImpl, "do_kv_cache_update", "cache_write")
    watch_attention_call()
    timed(FlashAttentionImpl, "forward", "attention_call")

    repo, revision = model_ref()
    llm = LLM(model=repo, revision=revision, enforce_eager=True)
    client = llm.llm_engine.engine_core
    assert isinstance(client, InprocClient), "set VLLM_ENABLE_V1_MULTIPROCESSING=0"
    runner: Any = client.engine_core.model_executor.driver_worker.worker.model_runner  # type: ignore[attr-defined]
    language: Any = runner.model.language_model
    sampling = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)

    backends: Counter[str] = Counter()
    layers_of: dict[str, list[str]] = defaultdict(list)
    for name, module in language.named_modules():
        if hasattr(module, "get_attn_backend") and ".layers." in f".{name}":
            backend = module.get_attn_backend().get_name()
            backends[backend] += 1
            layers_of[backend].append(name.split("layers.")[1].split(".")[0])
    for backend, count in backends.items():
        print(f"PROBE 1 backend {backend}: {count} layers ({' '.join(layers_of[backend])})")
    impl = dict(language.named_modules())[f"model.{FIRST_ATTENTION_LAYER}"].impl
    print(
        f"PROBE 1 {type(impl).__name__}: FlashAttention version {impl.vllm_flash_attn_version}, "
        f"heads {impl.num_heads}, kv heads {impl.num_kv_heads}, head size {impl.head_size}, scale {impl.scale}"
    )
    print(f"PROBE 1 device {torch.cuda.get_device_name()}, capability {torch.cuda.get_device_capability()}")
    block = dict(language.named_modules())[f"model.{FIRST_ATTENTION_LAYER}".removesuffix(".attn")]
    print(
        f"PROBE 1 {type(block).__name__}: qkv_proj {list(block.qkv_proj.weight.shape)}, "
        f"fused split, norm, and RoPE {block.use_fused_qk_norm_rope_gate}, fused output gate {block.use_fused_output_gate}"
    )
    scheduler: Any = client.engine_core.scheduler
    print(
        f"PROBE 1 token budget of one step {scheduler.max_num_scheduled_tokens}, "
        f"block size {scheduler.block_size}, aligned prefill split {scheduler.need_mamba_block_aligned_split}"
    )

    state["mode"] = "shapes"
    output = llm.chat([{"role": "user", "content": QUESTION}], sampling)[0]
    state["mode"] = "off"
    print(
        f"PROBE 2 prompt tokens {len(output.prompt_token_ids or [])}, new tokens {len(output.outputs[0].token_ids)}, "
        f"attention calls of {FIRST_ATTENTION_LAYER}: {len(state['shapes'])}"
    )
    for step, (line, capture) in enumerate(zip(state["shapes"][:2], state["captures"][:2], strict=True), start=1):
        print(f"PROBE 2 step {step}: {line}")
        shapes = ", ".join(f"{name} {list(capture[name].shape)}" for name in ("q", "k", "v", "out"))
        print(f"PROBE 2 step {step} tensors of the kernel: {shapes}")
        if args.save_dir:
            args.save_dir.mkdir(parents=True, exist_ok=True)
            torch.save(capture, args.save_dir / f"vllm_layer3_step{step}.pt")

    tokenizer = llm.get_tokenizer()
    print(
        "PROBE 3 time of each part of a step, in ms. prefill: the steps that hold the prompt. "
        "decode: the median of the steps with one token"
    )
    print(
        f"PROBE 3 {'P':>6s} {'steps':>12s} | {'model':>9s} {'mlp':>9s} {'gdn':>9s} {'attn blk':>9s} "
        f"{'attn call':>9s} {'write':>9s} | {'model':>9s} {'attn blk':>9s} {'attn call':>9s} {'write':>9s}"
    )
    sweep: dict[int, Any] = {}
    parts = ("model", "mlp", "gated_delta_net", "attention_block", "attention_call", "cache_write")
    for length in args.lengths:
        state["steps"] = []
        state["mode"] = "time"
        llm.generate([{"prompt_token_ids": prompt_ids(tokenizer, length, seed=length)}], sampling)
        state["mode"] = "off"
        steps = state["steps"]
        prefill_steps = len(steps) - (args.max_tokens - 1)
        prefill = {part: sum(step[part] for step in steps[:prefill_steps]) for part in parts}
        decode = {part: statistics.median(step[part] for step in steps[prefill_steps:]) for part in parts}
        tokens = [int(step["tokens"]) for step in steps[:prefill_steps]]
        sweep[length] = {"prefill_tokens": tokens, "prefill": prefill, "decode": decode}
        print(
            f"PROBE 3 {length:>6d} {prefill_steps:>3d} prefill | {' '.join(ms(prefill[part]) for part in parts)} | "
            f"{ms(decode['model'])} {ms(decode['attention_block'])} {ms(decode['attention_call'])} {ms(decode['cache_write'])}"
        )
        if prefill_steps > 1:
            print(f"PROBE 3 {length:>6d} tokens of each prefill step: {tokens}")

    print("PROBE 4 the GPU kernels of the attention calls of one request, all 6 layers of a step together")
    for length in args.lengths:
        state["kernels"] = []
        state["mode"] = "kernels"
        llm.generate([{"prompt_token_ids": prompt_ids(tokenizer, length, seed=length + 1)}], sampling)
        state["mode"] = "off"
        calls = state["kernels"]
        prefill = [call for call in calls if call["tokens"] > 1]
        decode = [call for call in calls if call["tokens"] == 1]
        decode_steps = len(decode) // 6
        sweep[length]["kernels"] = {
            "prefill": sorted({name for call in prefill for name in call["names"]}),
            "prefill_seconds": sum(call["seconds"] for call in prefill),
            "decode": sorted({name for call in decode for name in call["names"]}),
            "decode_seconds_per_step": sum(call["seconds"] for call in decode) / max(decode_steps, 1),
        }
        found = sweep[length]["kernels"]
        print(
            f"PROBE 4 {length:>6d} prefill: {len(prefill)} calls, {ms(found['prefill_seconds'])} ms in "
            f"{' + '.join(found['prefill'])}"
        )
        print(
            f"PROBE 4 {length:>6d} decode:  {decode_steps} steps, {ms(found['decode_seconds_per_step'])} ms per step in "
            f"{' + '.join(found['decode'])}"
        )

    if args.save_dir:
        (args.save_dir / "probe_attention.json").write_text(json.dumps(sweep, indent=1))


if __name__ == "__main__":
    main()
