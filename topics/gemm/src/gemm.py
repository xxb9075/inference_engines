"""The matrix product `Y = X W^T` in plain tensor operations: the definition, and three ways to order its work.

Each function takes the input rows `x [B, k]` and the weights `w [n, k]`, and it returns `y [B, n]`, as
`torch.nn.functional.linear(x, w)` does. The functions show the mechanism on small shapes. They are slow.

1. `product_naive`: the definition, one multiplication and one addition at a time.
2. `product_by_rows`: one matrix-vector product (GEMV) for each input row. It reads `w` one time per row.
3. `product_tiled`: one pass over `w` in tiles. Each tile serves all input rows (GEMM).
4. `product_mixed`: narrow inputs and a wide accumulator, as a `bfloat16` kernel computes.

Run from the repository root:

    uv run python -m topics.gemm.src.gemm
"""

import torch


def product_naive(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """The definition: `y[b, i] = sum over j of x[b, j] * w[i, j]`, with Python numbers."""
    rows, k = x.shape
    n = w.shape[0]
    y = [[0.0] * n for _ in range(rows)]
    for b in range(rows):
        for i in range(n):
            total = 0.0
            for j in range(k):
                total += float(x[b, j]) * float(w[i, j])
            y[b][i] = total
    return torch.tensor(y, dtype=x.dtype)


def product_by_rows(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """One GEMV for each input row: each pass reads all of `w` and contracts `k`."""
    return torch.stack([(w * row).sum(dim=1) for row in x])


def product_tiled(x: torch.Tensor, w: torch.Tensor, tile_n: int = 2, tile_k: int = 2) -> torch.Tensor:
    """One pass over `w` in tiles `[tile_n, tile_k]`: each tile is read one time and serves all rows of `x`."""
    rows, k = x.shape
    n = w.shape[0]
    y = torch.zeros(rows, n, dtype=x.dtype)
    for n0 in range(0, n, tile_n):
        for k0 in range(0, k, tile_k):
            w_tile = w[n0 : n0 + tile_n, k0 : k0 + tile_k]
            x_tile = x[:, k0 : k0 + tile_k]
            y[:, n0 : n0 + tile_n] += (x_tile[:, None, :] * w_tile[None, :, :]).sum(dim=2)
    return y


def product_mixed(
    x: torch.Tensor, w: torch.Tensor, accumulator: torch.dtype = torch.float32, tile_k: int = 8
) -> torch.Tensor:
    """Read the operands in their own data type, add in `accumulator`, and round one time at the end.

    With `accumulator=torch.float32` this is the arithmetic of a `bfloat16` kernel. With the data type
    of the operands as accumulator, each addition rounds, and a long sum stops to grow.
    """
    rows, k = x.shape
    acc = torch.zeros(rows, w.shape[0], dtype=accumulator)
    for k0 in range(0, k, tile_k):
        terms = x[:, None, k0 : k0 + tile_k].to(accumulator) * w[None, :, k0 : k0 + tile_k].to(accumulator)
        for j in range(terms.shape[2]):
            acc += terms[:, :, j]
    return acc.to(x.dtype)


def main() -> None:
    """Print the worked example of the note, and the long sum that a `bfloat16` accumulator stops."""
    x = torch.tensor([[1.0, 2.0, 3.0, 4.0], [0.0, 1.0, 0.0, -1.0]])
    w = torch.tensor([[1.0, 0.0, 1.0, 0.0], [0.5, 0.5, 0.5, 0.5], [-1.0, 2.0, 0.0, 1.0]])
    print("x [2, 4] =", x.tolist())
    print("w [3, 4] =", w.tolist())
    for name, y in (
        ("naive", product_naive(x, w)),
        ("by rows", product_by_rows(x, w)),
        ("tiled", product_tiled(x, w)),
        ("library", torch.nn.functional.linear(x, w)),
    ):
        print(f"y [2, 3] {name:8s} = {y.tolist()}")

    ones_x = torch.ones(1, 2048, dtype=torch.bfloat16)
    ones_w = torch.ones(1, 2048, dtype=torch.bfloat16)
    wide = product_mixed(ones_x, ones_w, torch.float32)
    narrow = product_mixed(ones_x, ones_w, torch.bfloat16)
    print(f"2048 terms of 1.0 x 1.0: float32 accumulator {wide.item():.0f}, bfloat16 accumulator {narrow.item():.0f}")


if __name__ == "__main__":
    main()
