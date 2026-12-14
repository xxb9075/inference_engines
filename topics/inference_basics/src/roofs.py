"""Measure the two roofs of one GPU and the matrix products of one model call of Qwen3.5-2B, with plain torch.

`cost.py` takes the rate and the bandwidth from the datasheet. This module measures them on the GPU, and
it times the matrix products of one call in the cut that vLLM uses (stacked matrices, see the note). It
has no engine in it. Each time is the median of the replays of one CUDA graph, so launches do not count.

1. The bandwidth: a copy of 1 GiB (it reads and writes), and a sum over 2 GiB (it reads).
2. The rate of `bfloat16` products: one matrix of the MLP with 2048 rows of input.
3. All matrix products of one call: a decode step with `B` rows, and a prefill with `P` rows and 1 row of logits.
4. The cuBLAS kernel that each matrix of a decode step uses with 1 row and with 2 rows.

Run from the repository root, on a free GPU:

    CUDA_VISIBLE_DEVICES=1 uv run python -m topics.inference_basics.src.roofs
"""

import argparse
import itertools
import json
import statistics
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch

from topics.inference_basics.src import cost


@dataclass(frozen=True)
class Matrix:
    """One weight matrix `[n, k]` of a call, with the name that vLLM gives it."""

    name: str
    n: int
    k: int


def call_matrices(c: cost.TextConfig) -> list[Matrix]:
    """The weight matrices of one call in the order of the forward pass, stacked as vLLM holds them.

    vLLM stacks the matrices that read the same input (`qkv_proj`, `gate_up_proj`, `in_proj_qkvz`,
    `in_proj_ba`). The convolution of a Gated DeltaNet layer is not a matrix product and is left out.
    """
    d = c.hidden_size
    key_width = c.linear_num_heads * c.linear_key_head_dim
    value_width = c.linear_num_heads * c.linear_value_head_dim
    query_width = c.num_attention_heads * c.head_dim * (2 if c.attn_output_gate else 1)
    kv_width = c.num_key_value_heads * c.head_dim
    full_every = c.num_hidden_layers // c.full_attention_layers
    matrices = []
    for layer in range(c.num_hidden_layers):
        if layer % full_every == full_every - 1:
            matrices.append(Matrix("qkv_proj", query_width + 2 * kv_width, d))
            matrices.append(Matrix("o_proj", d, c.num_attention_heads * c.head_dim))
        else:
            matrices.append(Matrix("in_proj_qkvz", 2 * key_width + 2 * value_width, d))
            matrices.append(Matrix("in_proj_ba", 2 * c.linear_num_heads, d))
            matrices.append(Matrix("out_proj", d, value_width))
        matrices.append(Matrix("gate_up_proj", 2 * c.intermediate_size, d))
        matrices.append(Matrix("down_proj", d, c.intermediate_size))
    matrices.append(Matrix("lm_head", c.vocab_size, d))
    return matrices


def graph_time_s(work: Callable[[], object], replays: int) -> float:
    """The median time of one replay of a CUDA graph that holds `work`."""
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            work()
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        work()
    graph.replay()
    torch.cuda.synchronize()
    times = []
    for _ in range(replays):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) / 1e3)
    return statistics.median(times)


def bandwidth(replays: int) -> tuple[float, float]:
    """The bytes per second of a copy (read and write of 1 GiB) and of a sum (read of 2 GiB)."""
    source = torch.ones(2**29, dtype=torch.bfloat16, device="cuda")
    target = torch.empty_like(source)
    copy = graph_time_s(lambda: target.copy_(source), replays)
    big = torch.ones(2**30, dtype=torch.bfloat16, device="cuda")
    total = graph_time_s(lambda: big.sum(dtype=torch.float32), replays)
    return 2 * source.numel() * 2 / copy, big.numel() * 2 / total


def matmul_rate(replays: int) -> float:
    """The FLOP per second of one `bfloat16` product: 2048 rows times `gate_up_proj [12288, 2048]`."""
    x = torch.randn(2048, 2048, dtype=torch.bfloat16, device="cuda")
    w = torch.randn(12288, 2048, dtype=torch.bfloat16, device="cuda")
    seconds = graph_time_s(lambda: torch.nn.functional.linear(x, w), replays)
    return 2 * 2048 * 2048 * 12288 / seconds


def call_time_s(weights: list[torch.Tensor], rows: int, head_rows: int, replays: int) -> float:
    """The time of all matrix products of one call: `rows` rows through the layers, `head_rows` rows of logits."""
    inputs = {k: torch.randn(rows, k, dtype=torch.bfloat16, device="cuda") for k in {w.shape[1] for w in weights}}
    head_input = torch.randn(head_rows, weights[-1].shape[1], dtype=torch.bfloat16, device="cuda")

    def work() -> None:
        for w in weights[:-1]:
            torch.nn.functional.linear(inputs[w.shape[1]], w)
        torch.nn.functional.linear(head_input, weights[-1])

    return graph_time_s(work, replays)


def kernel_names(weights: list[torch.Tensor], matrices: list[Matrix], rows: int) -> dict[str, str]:
    """The name of the GPU kernel that runs each distinct matrix with `rows` rows of input."""
    from torch.profiler import ProfilerActivity, profile

    names = {}
    seen = {}
    for matrix, w in zip(matrices, weights, strict=True):
        if matrix.name in seen:
            continue
        seen[matrix.name] = True
        x = torch.randn(rows, w.shape[1], dtype=torch.bfloat16, device="cuda")
        torch.nn.functional.linear(x, w)
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            torch.nn.functional.linear(x, w)
            torch.cuda.synchronize()
        kernels = [e.name for e in prof.events() or [] if e.device_type.name == "CUDA"]
        names[matrix.name] = ", ".join(kernels)[:90]
    return names


def main() -> None:
    """Print the measured roofs, the times of the matrix products of one call, and the kernel names."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64, 128])
    parser.add_argument("--prompts", type=int, nargs="+", default=[16, 128, 256, 512, 1024, 2048])
    parser.add_argument("--replays", type=int, default=20)
    parser.add_argument("--out", type=Path, help="write the measured values to this JSON file, for `compare.py`")
    args = parser.parse_args()

    c = cost.TextConfig()
    print(f"device: {torch.cuda.get_device_name()}, torch {torch.__version__}, CUDA {torch.version.cuda}")
    copy, read = bandwidth(args.replays)
    rate = matmul_rate(args.replays)
    print(f"bandwidth: copy {copy / 1e9:.0f} GB/s, sum {read / 1e9:.0f} GB/s (datasheet 1008)")
    print(f"bfloat16 product [2048, 2048] x [12288, 2048]^T: {rate / 1e12:.1f} TFLOPS (FP32 datasheet 82.6)")
    measured = cost.Machine("RTX 4090", rate, read, "measured with roofs.py: the product rate and the sum bandwidth")
    t_mem = cost.memory_floor_s(cost.call_weight_bytes(c), measured)
    print(
        f"with the measured roofs: balance {measured.balance:.0f} FLOP per byte, t_mem {t_mem * 1e3:.3f} ms, "
        f"T* {cost.balance_tokens(c, measured):.0f} tokens"
    )

    matrices = call_matrices(c)
    weights = [torch.randn(m.n, m.k, dtype=torch.bfloat16, device="cuda") * 0.02 for m in matrices]
    weight_bytes = sum(m.n * m.k for m in matrices) * c.bytes_per_weight
    print(
        f"matrices of one call: {len(matrices)}, {weight_bytes:,} bytes, {weight_bytes / read * 1e3:.3f} ms at the sum bandwidth"
    )

    print("decode step, all matrix products with B rows (graph replay, median):")
    print(f"{'B':>5s} {'ms':>8s} {'GB/s':>6s} {'us per added row':>17s}")
    decode = {}
    for batch in args.batches:
        decode[batch] = call_time_s(weights, batch, batch, args.replays)
    for batch, seconds, slope in zip(decode, decode.values(), added_per_unit(decode), strict=True):
        added = "" if slope is None else f"{slope * 1e6:17.1f}"
        print(f"{batch:>5d} {seconds * 1e3:8.3f} {weight_bytes / seconds / 1e9:6.0f} {added}")

    print("prefill, all matrix products with P rows and 1 row of logits (graph replay, median):")
    print(f"{'P':>5s} {'ms':>8s} {'TFLOPS':>7s} {'us per added token':>19s}")
    prefill = {}
    for prompt in args.prompts:
        prefill[prompt] = call_time_s(weights, prompt, 1, args.replays)
    head = c.vocab_size * c.hidden_size
    for prompt, seconds, slope in zip(prefill, prefill.values(), added_per_unit(prefill), strict=True):
        flops = cost.FLOPS_PER_WEIGHT * (prompt * (weight_bytes // c.bytes_per_weight - head) + head)
        added = "" if slope is None else f"{slope * 1e6:19.2f}"
        print(f"{prompt:>5d} {seconds * 1e3:8.3f} {flops / seconds / 1e12:7.1f} {added}")

    kernels = {}
    for rows in (1, 2):
        print(f"kernels with {rows} row(s) of input:")
        kernels[rows] = kernel_names(weights, matrices, rows)
        for name, kernel in kernels[rows].items():
            print(f"  {name:13s} {kernel}")

    if args.out:
        values = {
            "device": torch.cuda.get_device_name(),
            "torch": torch.__version__,
            "copy_bytes_per_s": copy,
            "read_bytes_per_s": read,
            "matmul_flops_per_s": rate,
            "matrix_bytes": weight_bytes,
            "decode_s": decode,
            "prefill_s": prefill,
            "kernels": kernels,
        }
        args.out.write_text(json.dumps(values, indent=1) + "\n")


def added_per_unit(times: dict[int, float]) -> list[float | None]:
    """The added time for each added row, from one measured row count to the next. The first has none."""
    keys = list(times)
    return [None] + [(times[b] - times[a]) / (b - a) for a, b in itertools.pairwise(keys)]


if __name__ == "__main__":
    main()
