"""Measure one matrix product on the CPU from 1 input row (GEMV) to 2048 rows (GEMM), with plain torch.

The product is `torch.nn.functional.linear(x, w)` with `w [12288, 2048]`, as in `gpu_sweep.py`. torch gives
a `float32` product to the BLAS library (MKL) and a `bfloat16` product to oneDNN, so the two data types
are two kernel paths. A time is the median of some passes over a ring of weight matrices, divided by the
length of the ring. The ring is larger than the caches, so each product reads its weights from the DRAM.

1. The roofs per thread count: the bandwidth of a sum and of a copy, and the rate of a square product.
2. The sweep: the time of one product against the row count, with the bound of the roofline.
3. The working set: the time of one product when the ring has 1 to 8 different matrices.
4. The thread count: the time of one product with 1 row and with 256 rows.
5. `float32` through oneDNN: the same data type on the other kernel path.

Run from the repository root. The two variables give each thread its own core:

    OMP_PLACES=cores OMP_PROC_BIND=spread uv run python -m topics.gemm.src.cpu_sweep
"""

import argparse
import json
import statistics
import time
import warnings
from collections.abc import Callable
from pathlib import Path

import torch

from topics.gemm.src.roofline import Product, bound_s, regime
from topics.inference_basics.src import cost

DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16}
RING_BYTES = 384 * 2**20
"""The least bytes of a ring. The caches of the Ryzen 9 9950X hold 80 MiB (L2 and L3)."""
TIME_BUDGET_S = 1.0
SWEEP_PASSES = 3
"""A sweep measures each row count this many times, one complete pass after the other, and keeps the median."""


def timed_s(work: Callable[[], object]) -> float:
    """The median time of `work`: two warm runs, then 5 to 30 runs inside a time budget."""
    work()
    start = time.perf_counter()
    work()
    once = time.perf_counter() - start
    times = []
    for _ in range(max(5, min(30, int(TIME_BUDGET_S / once)))):
        start = time.perf_counter()
        work()
        times.append(time.perf_counter() - start)
    return statistics.median(times)


def sum_bandwidth() -> float:
    """The bytes per second of a sum: a read of 4 GiB."""
    big = torch.ones(2**30)
    return 2**30 * 4 / timed_s(lambda: big.sum())


def copy_bandwidth() -> float:
    """The bytes per second of a copy: a read and a write of 2 GiB each."""
    source = torch.ones(2**29)
    target = torch.empty_like(source)
    return 2 * 2**29 * 4 / timed_s(lambda: target.copy_(source))


def square_rate(dtype: torch.dtype) -> float:
    """The FLOP per second of one product of 2048 rows with `[2048, 2048]` weights. All operands fit in the caches."""
    x = torch.randn(2048, 2048, dtype=dtype)
    w = torch.randn(2048, 2048, dtype=dtype)
    return Product(2048, 2048, 2048).flops / timed_s(lambda: torch.nn.functional.linear(x, w))


def ring(n: int, k: int, dtype: torch.dtype, copies: int) -> list[torch.Tensor]:
    """`copies` weight matrices `[n, k]` with different values."""
    return [(torch.randn(n, k) * 0.02).to(dtype) for _ in range(copies)]


def ring_length(n: int, k: int, dtype: torch.dtype) -> int:
    """The count of matrices `[n, k]` that gives at least `RING_BYTES`."""
    return -(-RING_BYTES // (n * k * dtype.itemsize))


def product_time_s(weights: list[torch.Tensor], rows: int) -> float:
    """The time of one product of `rows` rows, as the mean over the ring."""
    x = torch.randn(rows, weights[0].shape[1]).to(weights[0].dtype)

    def work() -> None:
        for w in weights:
            torch.nn.functional.linear(x, w)

    return timed_s(work) / len(weights)


def onednn_time_s(weights: list[torch.Tensor], rows: int) -> float:
    """The time of one `float32` product of `rows` rows through the inner product of oneDNN."""
    from torch.utils import mkldnn

    layers = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for w in weights:
            layer = torch.nn.Linear(w.shape[1], w.shape[0], bias=False)
            layer.weight.data = w
            layers.append(mkldnn.to_mkldnn(layer))
    x = torch.randn(rows, weights[0].shape[1]).to_mkldnn()

    def work() -> None:
        for layer in layers:
            layer(x)

    return timed_s(work) / len(layers)


def main() -> None:
    """Print the five parts, and write the values to a JSON file when `--out` is given."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rows", type=int, nargs="+", default=[2**i for i in range(12)])
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32])
    parser.add_argument("--sweep-threads", type=int, default=16)
    parser.add_argument("--n", type=int, default=12288)
    parser.add_argument("--k", type=int, default=2048)
    parser.add_argument("--out", type=Path, help="write the measured values to this JSON file")
    args = parser.parse_args()
    n, k = args.n, args.k
    values: dict = {"torch": torch.__version__, "n": n, "k": k, "roofs": {}, "sweep": {}}
    print(
        f"torch {torch.__version__}, {torch.backends.cpu.get_cpu_capability()}, MKL {torch.backends.mkl.is_available()}"
    )

    print("1. roofs per thread count:")
    print(f"{'threads':>7s} {'sum GB/s':>9s} {'copy GB/s':>10s} {'float32 GFLOPS':>15s} {'bfloat16 GFLOPS':>16s}")
    for threads in args.threads:
        torch.set_num_threads(threads)
        read, copy = sum_bandwidth(), copy_bandwidth()
        rates = {name: square_rate(dtype) for name, dtype in DTYPES.items()}
        print(
            f"{threads:>7d} {read / 1e9:>9.1f} {copy / 1e9:>10.1f} {rates['float32'] / 1e9:>15.0f} {rates['bfloat16'] / 1e9:>16.0f}"
        )
        values["roofs"][threads] = {"read": read, "copy": copy, "flops": rates}

    torch.set_num_threads(args.sweep_threads)
    roofs = values["roofs"][args.sweep_threads]
    rings = {name: ring(n, k, dtype, ring_length(n, k, dtype)) for name, dtype in DTYPES.items()}
    for name, dtype in DTYPES.items():
        weights = rings[name]
        passes = [{rows: product_time_s(weights, rows) for rows in args.rows} for _ in range(SWEEP_PASSES)]
        times = {rows: statistics.median(one_pass[rows] for one_pass in passes) for rows in args.rows}
        peak = max(roofs["flops"][name], *(Product(rows, n, k).flops / seconds for rows, seconds in times.items()))
        machine = cost.Machine("Ryzen 9 9950X", peak, roofs["read"], "measured")
        print(
            f"2. sweep, {name}, [{n}, {k}], {args.sweep_threads} threads, ring of {len(weights)}: "
            f"compute roof {peak / 1e9:.0f} GFLOPS, ridge {machine.balance:.0f} FLOP per byte"
        )
        print(
            f"{'rows':>5s} {'FLOP/byte':>9s} {'ms':>9s} {'bound ms':>9s} {'ratio':>6s} {'GB/s':>6s} {'GFLOPS':>7s} {'bound':>8s}"
        )
        for rows, seconds in times.items():
            p = Product(rows, n, k, dtype.itemsize)
            print(
                f"{rows:>5d} {p.intensity:>9.1f} {seconds * 1e3:>9.3f} {bound_s(p, machine) * 1e3:>9.3f} "
                f"{seconds / bound_s(p, machine):>6.2f} {p.bytes / seconds / 1e9:>6.1f} {p.flops / seconds / 1e9:>7.0f} "
                f"{regime(p, machine):>8s}"
            )
        values["sweep"][name] = {"flops_per_s": peak, "seconds": times}

    print("3. the working set: a ring of 8 products over m different matrices, 1 row (ms for one product):")
    print(f"{'m':>5s} {'float32 MiB':>12s} {'ms':>7s} {'GB/s':>6s} {'bfloat16 MiB':>13s} {'ms':>7s} {'GB/s':>6s}")
    values["working_set"] = {}
    for different in (1, 2, 4, 8):
        line = f"{different:>5d}"
        values["working_set"][different] = {}
        for name, dtype in DTYPES.items():
            weights = rings[name] if len(rings[name]) >= different else ring(n, k, dtype, different)
            rings[name] = weights
            seconds = product_time_s((weights[:different] * 8)[:8], 1)
            nbytes = n * k * dtype.itemsize
            line += f" {different * nbytes / 2**20:>12.0f} {seconds * 1e3:>7.3f} {nbytes / seconds / 1e9:>6.1f}"
            values["working_set"][different][name] = seconds
        print(line)

    print("4. the thread count (ms for one product):")
    print(f"{'threads':>7s} {'float32 1 row':>14s} {'256 rows':>9s} {'bfloat16 1 row':>15s} {'256 rows':>9s}")
    values["threads"] = {}
    for threads in args.threads:
        torch.set_num_threads(threads)
        cells = {name: [product_time_s(rings[name], rows) for rows in (1, 256)] for name in DTYPES}
        print(
            f"{threads:>7d} {cells['float32'][0] * 1e3:>14.3f} {cells['float32'][1] * 1e3:>9.3f} "
            f"{cells['bfloat16'][0] * 1e3:>15.3f} {cells['bfloat16'][1] * 1e3:>9.3f}"
        )
        values["threads"][threads] = cells

    torch.set_num_threads(args.sweep_threads)
    print(f"5. float32 through oneDNN, {args.sweep_threads} threads (ms for one product):")
    values["onednn_float32"] = {}
    for rows in (1, 16, 256, 2048):
        seconds = onednn_time_s(rings["float32"], rows)
        p = Product(rows, n, k, 4)
        print(
            f"   {rows:>5d} rows: {seconds * 1e3:8.3f} ms, {p.bytes / seconds / 1e9:5.1f} GB/s, {p.flops / seconds / 1e9:6.0f} GFLOPS"
        )
        values["onednn_float32"][rows] = seconds

    if args.out:
        args.out.write_text(json.dumps(values, indent=1) + "\n")


if __name__ == "__main__":
    main()
