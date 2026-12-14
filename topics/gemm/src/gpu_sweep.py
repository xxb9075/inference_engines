"""Measure one matrix product on a GPU from 1 input row (GEMV) to 4096 rows (GEMM), with plain torch.

The product is `torch.nn.functional.linear(x, w)` with `w [12288, 2048]`, the stacked gate and up matrix of
one MLP of Qwen3.5-2B. Each time is the median of the replays of one CUDA graph, so launches do not count.
A graph holds a ring of weight matrices with the same shape, and the time of one product is the time of the
ring divided by its length. The ring is larger than the cache of the GPU, so each product reads its weights
from the global memory, as a model with many layers does.

1. The memory roof: the bandwidth of a copy and of a sum.
2. The sweep: the time of one product against the row count, with the kernel. The compute roof of a data
   type is the largest rate of its sweep. The bound of the roofline uses the two measured roofs.
3. The working set: the time of one product when the ring has 1 to 16 different matrices.
4. `B` rows as `B` passes of one row through the ring, against one pass of `B` rows.
5. Each matrix shape of one call of Qwen3.5-2B with 1 row and with 2 rows.
6. The `bfloat16` result against a `float32` accumulator, and one row alone against the same row in a batch.

Run from the repository root, on a free GPU:

    CUDA_VISIBLE_DEVICES=1 uv run python -m topics.gemm.src.gpu_sweep
"""

import argparse
import json
import re
import statistics
from pathlib import Path

import torch

from topics.gemm.src.roofline import Product, bound_s, regime
from topics.inference_basics.src import cost
from topics.inference_basics.src.roofs import bandwidth, call_matrices, graph_time_s

DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
RING_BYTES = 800 * 2**20
"""The least bytes of a ring. The value is far above the cache of the GPU, so a product finds no weight in it."""
SWEEP_PASSES = 3
"""A sweep measures each row count this many times, one complete pass after the other, and keeps the median."""


def ring(n: int, k: int, dtype: torch.dtype, copies: int) -> list[torch.Tensor]:
    """`copies` weight matrices `[n, k]` with different values."""
    return [torch.randn(n, k, dtype=dtype, device="cuda") * 0.02 for _ in range(copies)]


def ring_length(n: int, k: int, dtype: torch.dtype, limit: int = 64) -> int:
    """The count of matrices `[n, k]` that gives at least `RING_BYTES`, at most `limit`."""
    return max(1, min(limit, -(-RING_BYTES // (n * k * dtype.itemsize))))


def product_time_s(weights: list[torch.Tensor], rows: int, replays: int) -> float:
    """The time of one product of `rows` rows, as the mean over the ring."""
    x = torch.randn(rows, weights[0].shape[1], dtype=weights[0].dtype, device="cuda")

    def work() -> None:
        for w in weights:
            torch.nn.functional.linear(x, w)

    return graph_time_s(work, replays) / len(weights)


def by_rows_time_s(weights: list[torch.Tensor], rows: int, replays: int) -> float:
    """The time of `rows` products of one row each, as the mean over the ring.

    Each row goes through the complete ring before the next row starts, as a request without a batch does.
    """
    xs = [torch.randn(1, weights[0].shape[1], dtype=weights[0].dtype, device="cuda") for _ in range(rows)]

    def work() -> None:
        for x in xs:
            for w in weights:
                torch.nn.functional.linear(x, w)

    return graph_time_s(work, replays) / len(weights)


def kernel_names(w: torch.Tensor, rows: int) -> list[str]:
    """The names of the GPU kernels that run one product of `rows` rows."""
    from torch.profiler import ProfilerActivity, profile

    x = torch.randn(rows, w.shape[1], dtype=w.dtype, device="cuda")
    torch.nn.functional.linear(x, w)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        torch.nn.functional.linear(x, w)
        torch.cuda.synchronize()
    return [e.name for e in prof.events() or [] if e.device_type.name == "CUDA"]


def sweep(n: int, k: int, dtype: torch.dtype, rows_list: list[int], replays: int) -> dict[int, dict]:
    """The time and the kernel of one product for each row count, with a ring of `[n, k]` matrices."""
    weights = ring(n, k, dtype, ring_length(n, k, dtype))
    passes = [{rows: product_time_s(weights, rows, replays) for rows in rows_list} for _ in range(SWEEP_PASSES)]
    return {
        rows: {
            "seconds": statistics.median(one_pass[rows] for one_pass in passes),
            "kernel": short(kernel_names(weights[0], rows)),
        }
        for rows in rows_list
    }


def best_rate(n: int, k: int, dtype: torch.dtype, times: dict[int, dict]) -> float:
    """The largest FLOP per second of a sweep: the measured compute roof of its data type."""
    return max(Product(rows, n, k, dtype.itemsize).flops / entry["seconds"] for rows, entry in times.items())


def accumulator_check(w: torch.Tensor, rows: int) -> tuple[float, float]:
    """Compare the `bfloat16` product with a `float32` accumulator that rounds one time at the end.

    Returns the share of the outputs that are equal, and the largest difference as a part of the largest output.
    """
    x = torch.randn(rows, w.shape[1], dtype=w.dtype, device="cuda")
    library = torch.nn.functional.linear(x, w)
    wide = torch.nn.functional.linear(x.float(), w.float())
    equal = (library == wide.to(w.dtype)).float().mean().item()
    return equal, ((library.float() - wide).abs().max() / wide.abs().max()).item()


def same_alone_and_in_batch(w: torch.Tensor, rows: int) -> float:
    """The share of the outputs of one row that are equal when the row is alone and when it is row 0 of `rows` rows."""
    x = torch.randn(rows, w.shape[1], dtype=w.dtype, device="cuda")
    alone = torch.nn.functional.linear(x[:1], w)
    return (alone == torch.nn.functional.linear(x, w)[:1]).float().mean().item()


def long_sum(rows: int, k: int) -> float:
    """The `bfloat16` product of `k` terms of 1.0 times 1.0. A `bfloat16` accumulator stops at 256."""
    ones = torch.ones(rows, k, dtype=torch.bfloat16, device="cuda")
    return torch.nn.functional.linear(ones, torch.ones(4, k, dtype=torch.bfloat16, device="cuda")).max().item()


def short(kernels: list[str]) -> str:
    """The kernel names of one product without their template arguments."""
    names = []
    for kernel in kernels:
        inner = re.search(r"Kernel2<(\w+)>", kernel)
        gemv = re.search(r"internal::gemvx::kernel", kernel)
        plain = re.split(r"[<(]", kernel)[0].removeprefix("void ").strip()
        names.append(inner.group(1) if inner else gemv.group(0) if gemv else plain)
    return " + ".join(names)


def main() -> None:
    """Print the six parts, and write the values to a JSON file when `--out` is given."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rows", type=int, nargs="+", default=[2**i for i in range(13)])
    parser.add_argument("--n", type=int, default=12288)
    parser.add_argument("--k", type=int, default=2048)
    parser.add_argument("--replays", type=int, default=20)
    parser.add_argument("--out", type=Path, help="write the measured values to this JSON file")
    args = parser.parse_args()
    n, k = args.n, args.k
    torch.manual_seed(0)
    values: dict = {"device": torch.cuda.get_device_name(), "torch": torch.__version__, "n": n, "k": k}
    print(f"device: {values['device']}, torch {torch.__version__}, CUDA {torch.version.cuda}")

    copy, read = bandwidth(args.replays)
    print(f"1. memory roof: copy {copy / 1e9:.0f} GB/s, sum {read / 1e9:.0f} GB/s (datasheet 1008)")
    values |= {"copy_bytes_per_s": copy, "read_bytes_per_s": read, "flops_per_s": {}, "sweep": {}}

    for name, dtype in DTYPES.items():
        times = sweep(n, k, dtype, args.rows, args.replays)
        peak = best_rate(n, k, dtype, times)
        machine = cost.Machine("RTX 4090", peak, read, "measured")
        print(
            f"2. sweep, {name}, [{n}, {k}], ring of {ring_length(n, k, dtype)}: "
            f"compute roof {peak / 1e12:.1f} TFLOPS, ridge {machine.balance:.0f} FLOP per byte"
        )
        print(
            f"{'rows':>5s} {'FLOP/byte':>9s} {'us':>9s} {'bound us':>9s} {'ratio':>6s} {'GB/s':>6s} {'TFLOPS':>7s} {'bound':>8s}  kernel"
        )
        for rows, entry in times.items():
            p = Product(rows, n, k, dtype.itemsize)
            seconds = entry["seconds"]
            print(
                f"{rows:>5d} {p.intensity:>9.1f} {seconds * 1e6:>9.1f} {bound_s(p, machine) * 1e6:>9.1f} "
                f"{seconds / bound_s(p, machine):>6.2f} {p.bytes / seconds / 1e9:>6.0f} {p.flops / seconds / 1e12:>7.1f} "
                f"{regime(p, machine):>8s}  {entry['kernel']}"
            )
        values["flops_per_s"][name] = peak
        values["sweep"][name] = times

    dtype = torch.bfloat16
    weights = ring(n, k, dtype, ring_length(n, k, dtype))
    print("3. the working set: a ring of 16 products over m different matrices, bfloat16 (us for one product):")
    print(f"{'m':>5s} {'MiB':>6s} {'1 row us':>9s} {'GB/s':>6s} {'2 rows us':>10s} {'GB/s':>6s}")
    values["working_set"] = {}
    for different in (1, 2, 3, 4, 8, 16):
        subset = (weights[:different] * 16)[:16]
        one, two = product_time_s(subset, 1, args.replays), product_time_s(subset, 2, args.replays)
        nbytes = n * k * 2
        print(
            f"{different:>5d} {different * nbytes / 2**20:>6.0f} {one * 1e6:>9.1f} {nbytes / one / 1e9:>6.0f} "
            f"{two * 1e6:>10.1f} {nbytes / two / 1e9:>6.0f}"
        )
        values["working_set"][different] = {"one": one, "two": two}

    print("4. B rows as B passes of one row, against one pass of B rows, bfloat16 (us for one matrix):")
    values["by_rows"] = {}
    for rows in (1, 2, 4, 8, 16, 32):
        split = by_rows_time_s(weights, rows, args.replays)
        whole = product_time_s(weights, rows, args.replays)
        print(
            f"   {rows:>3d} rows: {rows} passes {split * 1e6:8.1f} us, one pass {whole * 1e6:7.1f} us, ratio {split / whole:5.2f}"
        )
        values["by_rows"][rows] = {"split": split, "whole": whole}
    del weights

    print("5. each matrix shape of one call of Qwen3.5-2B, bfloat16:")
    print(
        f"{'matrix':>13s} {'[n, k]':>15s} {'count':>5s} {'ring':>4s} {'1 row us':>9s} {'GB/s':>5s} {'2 rows us':>9s} {'GB/s':>5s}  kernel with 2 rows"
    )
    shapes: dict[tuple[str, int, int], int] = {}
    for m in call_matrices(cost.TextConfig()):
        shapes[(m.name, m.n, m.k)] = shapes.get((m.name, m.n, m.k), 0) + 1
    values["shapes"] = {}
    for (name, sn, sk), count in shapes.items():
        weights = ring(sn, sk, dtype, ring_length(sn, sk, dtype))
        one, two = product_time_s(weights, 1, args.replays), product_time_s(weights, 2, args.replays)
        kernel = short(kernel_names(weights[0], 2))
        nbytes = sn * sk * 2
        print(
            f"{name:>13s} {f'[{sn}, {sk}]':>15s} {count:>5d} {len(weights):>4d} {one * 1e6:>9.1f} {nbytes / one / 1e9:>5.0f} "
            f"{two * 1e6:>9.1f} {nbytes / two / 1e9:>5.0f}  {kernel}"
        )
        values["shapes"][name] = {"n": sn, "k": sk, "count": count, "one": one, "two": two, "kernel_two": kernel}
        del weights

    print("6. the bfloat16 product against a float32 accumulator:")
    w = torch.randn(n, k, dtype=dtype, device="cuda") * 0.02
    values["accumulator"] = {}
    for rows in (1, 2, 64):
        equal, worst = accumulator_check(w, rows)
        total = long_sum(rows, k)
        print(
            f"   {rows:>3d} rows: {equal * 100:.2f} % of the outputs are equal, largest difference {worst:.1e} "
            f"of the largest output, {k} terms of 1.0 x 1.0 give {total:.0f}"
        )
        values["accumulator"][rows] = {"equal": equal, "worst": worst, "long_sum": total}
    values["batch"] = {}
    for rows in (2, 64, 1024):
        share = same_alone_and_in_batch(w, rows)
        print(
            f"   one row alone against the same row in a batch of {rows}: {share * 100:.2f} % of its outputs are equal"
        )
        values["batch"][rows] = share

    if args.out:
        args.out.write_text(json.dumps(values, indent=1) + "\n")


if __name__ == "__main__":
    main()
