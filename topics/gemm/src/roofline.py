"""The cost of one matrix product `Y = X W^T` and its place on the roofline of a machine.

The module has no tensor and no engine in it. It counts the work and the bytes of one product from its
shape, and it turns the two counts into a lower bound of the time on a machine with two roofs. Run from
the repository root:

    uv run python -m topics.gemm.src.roofline
"""

from dataclasses import dataclass

from topics.inference_basics.src.cost import RTX_4090_DATASHEET, Machine

FLOPS_PER_PRODUCT_TERM = 2
"""One term of a dot product is one multiplication and one addition."""


@dataclass(frozen=True)
class Product:
    """One product of `rows` input rows `[rows, k]` with one weight matrix `[n, k]`."""

    rows: int
    n: int
    k: int
    bytes_per_number: int = 2

    @property
    def flops(self) -> int:
        """Each of the `rows * n` outputs is one dot product of `k` terms."""
        return FLOPS_PER_PRODUCT_TERM * self.rows * self.n * self.k

    @property
    def weight_bytes(self) -> int:
        """The bytes of the weight matrix. The product reads them one time."""
        return self.n * self.k * self.bytes_per_number

    @property
    def input_bytes(self) -> int:
        """The bytes of the input rows."""
        return self.rows * self.k * self.bytes_per_number

    @property
    def output_bytes(self) -> int:
        """The bytes of the output rows. The product writes them one time."""
        return self.rows * self.n * self.bytes_per_number

    @property
    def bytes(self) -> int:
        """The least traffic of the product: each operand moves one time."""
        return self.weight_bytes + self.input_bytes + self.output_bytes

    @property
    def intensity(self) -> float:
        """The work per byte, in FLOP per byte."""
        return self.flops / self.bytes


def compute_floor_s(product: Product, machine: Machine) -> float:
    """The time of the work at the compute roof."""
    return product.flops / machine.flops_per_second


def memory_floor_s(product: Product, machine: Machine) -> float:
    """The time of the traffic at the memory roof."""
    return product.bytes / machine.bytes_per_second


def bound_s(product: Product, machine: Machine) -> float:
    """The lower bound of the time: the larger of the two floors."""
    return max(compute_floor_s(product, machine), memory_floor_s(product, machine))


def regime(product: Product, machine: Machine) -> str:
    """The roof that binds the product: `memory` left of the ridge, `compute` right of it."""
    return "compute" if product.intensity > machine.balance else "memory"


def balance_rows(n: int, k: int, bytes_per_number: int, machine: Machine) -> float:
    """The row count at which the two floors of a product with `[n, k]` weights are equal.

    `2 B n k / P = b (n k + B k + B n) / BW` gives `B = b n k / (2 n k BW / P - b (n + k))`. The result
    is infinite when the output and the input bytes alone keep the product left of the ridge.
    """
    per_row_gap = (
        FLOPS_PER_PRODUCT_TERM * n * k * machine.bytes_per_second / machine.flops_per_second
        - bytes_per_number * (n + k)
    )
    if per_row_gap <= 0:
        return float("inf")
    return bytes_per_number * n * k / per_row_gap


def main() -> None:
    """Print the cost of the running example for some row counts, with the datasheet roofs."""
    machine = RTX_4090_DATASHEET
    n, k = 12288, 2048
    print(f"weights [n, k] = [{n}, {k}], 2 bytes per number, machine: {machine.name} ({machine.source})")
    print(f"ridge: {machine.balance:.1f} FLOP per byte, balance at {balance_rows(n, k, 2, machine):.1f} rows")
    print(
        f"{'rows':>5s} {'FLOP':>16s} {'bytes':>14s} {'FLOP/byte':>10s} {'compute ms':>11s} {'memory ms':>10s} {'bound':>8s}"
    )
    for rows in (1, 2, 16, 64, 128, 256, 2048):
        p = Product(rows, n, k)
        print(
            f"{rows:>5d} {p.flops:>16,d} {p.bytes:>14,d} {p.intensity:>10.2f} "
            f"{compute_floor_s(p, machine) * 1e3:>11.4f} {memory_floor_s(p, machine) * 1e3:>10.4f} {regime(p, machine):>8s}"
        )


if __name__ == "__main__":
    main()
