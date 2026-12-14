"""Measure one layer of full attention on a GPU, in prefill and in decode, with plain torch.

The shapes are those of one full-attention layer of Qwen3.5-2B: 8 query heads, 2 key-value heads, and a head
width of 256, in `bfloat16`. Two paths compute each case. The baseline is `full_attention` of this topic,
which builds the score matrix. The library path is `scaled_dot_product_attention` of torch. Each time is the
median of the replays of one CUDA graph, so launches do not count. The peak memory is that of one eager call.

1. Parity: the two paths on the same input.
2. Prefill: `P` queries over `P` keys, with the mask. The time, the peak memory, and the rate of each path.
3. Decode: 1 query over `T` keys. A ring of key-value tensors larger than the cache of the GPU stands for
   the layers of a model, so each call reads its keys and values from the global memory.
4. The GPU kernels of each path.

Run from the repository root, on a free GPU:

    CUDA_VISIBLE_DEVICES=1 uv run python -m topics.attention.src.sweep
"""

import argparse
import json
from collections.abc import Callable
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor

from topics.attention.src import cost as attention_cost
from topics.attention.src.attention import full_attention
from topics.inference_basics.src.cost import TextConfig
from topics.inference_basics.src.roofs import graph_time_s

Path3 = Callable[[Tensor, Tensor, Tensor], Tensor]
RING_BYTES = 800 * 2**20
"""The least bytes of a ring of key-value tensors. The value is far above the cache of the GPU."""


def library_attention(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
    """The same output as `full_attention`, from `scaled_dot_product_attention` of torch."""
    causal = q.shape[1] > 1
    return F.scaled_dot_product_attention(q[None], k[None], v[None], is_causal=causal, enable_gqa=True)[0]


def qkv(c: TextConfig, t_new: int, t: int, dtype: torch.dtype) -> tuple[Tensor, Tensor, Tensor]:
    """Random queries `[H, T_new, d_h]`, keys and values `[H_kv, T, d_h]` on the GPU."""
    q = torch.randn(c.num_attention_heads, t_new, c.head_dim, dtype=dtype, device="cuda")
    k = torch.randn(c.num_key_value_heads, t, c.head_dim, dtype=dtype, device="cuda")
    v = torch.randn(c.num_key_value_heads, t, c.head_dim, dtype=dtype, device="cuda")
    return q, k, v


def peak_bytes(path: Path3, q: Tensor, k: Tensor, v: Tensor) -> int:
    """The bytes that one eager call allocates at its peak, in addition to its inputs."""
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    out = path(q, k, v)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - before
    del out
    return peak


def measure(path: Path3, q: Tensor, k: Tensor, v: Tensor, replays: int) -> dict[str, float | str]:
    """The time and the peak memory of one call, or the error of a call that the GPU memory cannot hold."""
    try:
        peak = peak_bytes(path, q, k, v)
        seconds = graph_time_s(lambda: path(q, k, v), replays)
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        return {"error": "out of memory"}
    torch.cuda.empty_cache()
    return {"seconds": seconds, "peak_bytes": peak}


def ring_time_s(path: Path3, q: Tensor, ring: list[tuple[Tensor, Tensor]], replays: int) -> float:
    """The time of one call, as the mean over a ring of key-value tensors."""

    def work() -> None:
        for k, v in ring:
            path(q, k, v)

    return graph_time_s(work, replays) / len(ring)


def kernel_times(path: Path3, q: Tensor, k: Tensor, v: Tensor) -> dict[str, float]:
    """The GPU kernels that one call runs, in their order, each with its time in seconds."""
    from torch.profiler import ProfilerActivity, profile

    path(q, k, v)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        path(q, k, v)
        torch.cuda.synchronize()
    times: dict[str, float] = {}
    for event in prof.events() or []:
        if event.device_type.name != "CUDA" or event.name.startswith("Mem"):
            continue
        name = event.name.removeprefix("void ").removeprefix("(anonymous namespace)::").split("<")[0][:80]
        times[name] = times.get(name, 0.0) + event.device_time_total * 1e-6
    return times


def largest_difference(a: Tensor, b: Tensor) -> float:
    """The largest difference of two outputs, as a part of the largest output."""
    return float((a.float() - b.float()).abs().max() / b.float().abs().max())


def main() -> None:
    """Print the four parts, and write the values to a JSON file when `--out` is given."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prefill", type=int, nargs="+", default=[256, 512, 1024, 2048, 4096, 8192, 16384, 32768])
    parser.add_argument("--decode", type=int, nargs="+", default=[1024, 4096, 16384, 65536, 262144])
    parser.add_argument("--replays", type=int, default=20)
    parser.add_argument("--out", type=Path, help="write the measured values to this JSON file")
    args = parser.parse_args()
    c = TextConfig()
    dtype = torch.bfloat16
    paths: dict[str, Path3] = {"baseline": full_attention, "library": library_attention}
    torch.manual_seed(0)
    values: dict = {"device": torch.cuda.get_device_name(), "torch": torch.__version__}
    print(f"device: {values['device']}, torch {torch.__version__}, CUDA {torch.version.cuda}")
    print(f"shape: H {c.num_attention_heads}, H_kv {c.num_key_value_heads}, d_h {c.head_dim}, one layer")

    print("1. parity of the two paths, P = 1024: largest difference as a part of the largest output")
    values["parity"] = {}
    for name, kind in (("float32", torch.float32), ("bfloat16", torch.bfloat16)):
        q, k, v = qkv(c, 1024, 1024, kind)
        reference = full_attention(q.double(), k.double(), v.double())
        ours = largest_difference(full_attention(q, k, v), reference)
        theirs = largest_difference(library_attention(q, k, v), reference)
        print(f"   {name:9s} baseline against float64 {ours:.2e}, library against float64 {theirs:.2e}")
        values["parity"][name] = {"baseline": ours, "library": theirs}

    print("2. prefill, P queries over P keys, bfloat16:")
    print(
        f"{'P':>6s} {'scores MiB':>11s} | {'base ms':>9s} {'peak MiB':>9s} {'peak/S':>7s} {'TFLOPS':>7s} | "
        f"{'lib ms':>9s} {'peak MiB':>9s} {'TFLOPS':>7s} | {'base/lib':>8s}"
    )
    values["prefill"] = {}
    for p in args.prefill:
        q, k, v = qkv(c, p, p, dtype)
        row = {name: measure(path, q, k, v, args.replays) for name, path in paths.items()}
        del q, k, v
        values["prefill"][p] = row
        matrix = attention_cost.score_matrix_bytes(c, p, p)
        work = attention_cost.attention_flops(c, attention_cost.causal_pairs(p, p), layers=1)
        dense = attention_cost.attention_flops(c, attention_cost.dense_pairs(p, p), layers=1)
        base, lib = row["baseline"], row["library"]
        if "error" in base:
            left = f"{base['error']:>36s}"
        else:
            left = (
                f"{float(base['seconds']) * 1e3:>9.3f} {float(base['peak_bytes']) / 2**20:>9.0f} "
                f"{float(base['peak_bytes']) / matrix:>7.2f} {dense / float(base['seconds']) / 1e12:>7.1f}"
            )
        right = (
            f"{lib['error']:>27s}"
            if "error" in lib
            else f"{float(lib['seconds']) * 1e3:>9.3f} {float(lib['peak_bytes']) / 2**20:>9.1f} "
            f"{work / float(lib['seconds']) / 1e12:>7.1f}"
        )
        ratio = "" if "error" in base or "error" in lib else f"{float(base['seconds']) / float(lib['seconds']):>8.2f}"
        print(f"{p:>6d} {matrix / 2**20:>11.1f} | {left} | {right} | {ratio}")

    print("3. decode, 1 query over T keys, bfloat16, a ring of key-value tensors:")
    print(
        f"{'T':>7s} {'KV MiB':>8s} {'ring':>5s} | {'base us':>9s} {'GB/s':>6s} | {'lib us':>9s} {'GB/s':>6s} | floor us"
    )
    values["decode"] = {}
    for t in args.decode:
        nbytes = attention_cost.kv_read_bytes(c, t, layers=1)
        length = max(1, min(64, -(-RING_BYTES // nbytes)))
        q, _, _ = qkv(c, 1, 1, dtype)
        ring = [qkv(c, 1, t, dtype)[1:] for _ in range(length)]
        row = {name: ring_time_s(path, q, ring, args.replays) for name, path in paths.items()}
        del ring
        torch.cuda.empty_cache()
        values["decode"][t] = row | {"ring": length}
        floor = nbytes / attention_cost.RTX_4090_MEASURED.bytes_per_second
        print(
            f"{t:>7d} {nbytes / 2**20:>8.1f} {length:>5d} | {row['baseline'] * 1e6:>9.1f} "
            f"{nbytes / row['baseline'] / 1e9:>6.0f} | {row['library'] * 1e6:>9.1f} {nbytes / row['library'] / 1e9:>6.0f} | "
            f"{floor * 1e6:>8.1f}"
        )

    print("4. the GPU kernels of one call, with the time of each under the profiler:")
    values["kernels"] = {}
    for label, (t_new, t) in {"prefill P 8192": (8192, 8192), "decode T 262144": (1, 262144)}.items():
        q, k, v = qkv(c, t_new, t, dtype)
        for name, path in paths.items():
            times = kernel_times(path, q, k, v)
            values["kernels"][f"{label}, {name}"] = times
            print(f"   {label}, {name}: {len(times)} kernels, {sum(times.values()) * 1e3:.3f} ms")
            for kernel, seconds in times.items():
                print(f"      {seconds * 1e3:>8.3f} ms  {kernel}")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(values, indent=1))


if __name__ == "__main__":
    main()
