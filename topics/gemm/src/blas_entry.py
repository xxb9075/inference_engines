"""Find the library routine that runs `torch.nn.functional.linear(x, w)` on the CPU or on the GPU.

torch does not say which routine of a library it calls. This script starts a second Python process that
runs some products, and it reads three sources that name the routine.

- `--device cpu`: `MKL_VERBOSE=1` prints each BLAS call with its arguments. `ONEDNN_VERBOSE=1` prints each
  oneDNN primitive with its instruction set. `gdb` stops at the entry of each MKL code path
  (`mkl_blas_{path}_xsgemm`, `mkl_blas_{path}_xsgemv`) and one time at each SGEMM kernel
  (`mkl_blas_{path}_sgemm_kernel...`), so the path that runs is the one that prints `HIT`.
- `--device cuda`: `gdb` stops at `cublasGemmEx`, `cublasSgemm_v2` and `cublasSgemv_v2`, and prints the
  shape arguments of each call.

Run from the repository root (needs `gdb` and `nm`):

    uv run python -m topics.gemm.src.blas_entry --device cpu
    CUDA_VISIBLE_DEVICES=1 uv run python -m topics.gemm.src.blas_entry --device cuda
"""

import argparse
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

CPU_PRODUCTS = """
import torch
F = torch.nn.functional.linear
w = torch.randn(12288, 2048)
for rows in (1, 2, 64):
    print(f"CALL float32, {rows} row(s), [rows, 2048] input", flush=True)
    F(torch.randn(rows, 2048), w)
print("CALL float32, 1 row, [2048] input (a vector)", flush=True)
F(torch.randn(2048), w)
wb = w.to(torch.bfloat16)
for rows in (1, 64):
    print(f"CALL bfloat16, {rows} row(s)", flush=True)
    F(torch.randn(rows, 2048).to(torch.bfloat16), wb)
"""

CUDA_PRODUCTS = """
import torch
F = torch.nn.functional.linear
for name, dtype in (("bfloat16", torch.bfloat16), ("float32", torch.float32)):
    w = torch.randn(12288, 2048, dtype=dtype, device="cuda")
    for rows in (1, 2, 64):
        print(f"CALL {name}, {rows} row(s), [rows, 2048] input", flush=True)
        F(torch.randn(rows, 2048, dtype=dtype, device="cuda"), w)
    print(f"CALL {name}, 1 row, [2048] input (a vector)", flush=True)
    F(torch.randn(2048, dtype=dtype, device="cuda"), w)
torch.cuda.synchronize()
"""

CUBLAS_ENTRIES = {
    "cublasGemmEx": 'printf "HIT cublasGemmEx m=%d n=%d k=%d\\n", $ecx, $r8d, $r9d',
    "cublasSgemm_v2": 'printf "HIT cublasSgemm_v2 m=%d n=%d k=%d\\n", $ecx, $r8d, $r9d',
    "cublasSgemv_v2": 'printf "HIT cublasSgemv_v2 m=%d n=%d\\n", $edx, $ecx',
}


def mkl_symbols(pattern: str) -> list[str]:
    """The symbols of the torch library that match `mkl_blas_{path}_{pattern}`."""
    library = Path(torch.__file__).parent / "lib" / "libtorch_cpu.so"
    symbols = subprocess.run(["nm", str(library)], capture_output=True, text=True, check=True).stdout
    return sorted(set(re.findall(rf"mkl_blas_\w+_{pattern}$", symbols, flags=re.MULTILINE)))


def run_under_gdb(breakpoints: dict[str, str], program: str, one_time: tuple[str, ...] = ()) -> list[str]:
    """Run `program` in a new Python process under gdb, and return its `CALL` lines and the `HIT` lines.

    A symbol of `one_time` prints its name at its first call only, so a hot kernel does not stop the run.
    """
    script = ["set pagination off", "set breakpoint pending on"]
    for symbol, action in breakpoints.items():
        script += [f"break {symbol}", "commands", "silent", action, "continue", "end"]
    for symbol in one_time:
        script += [f"tbreak {symbol}", "commands", "silent", f'printf "HIT {symbol}\\n"', "continue", "end"]
    script.append("run")
    with tempfile.TemporaryDirectory() as directory:
        commands, code = Path(directory) / "commands.gdb", Path(directory) / "products.py"
        commands.write_text("\n".join(script) + "\n")
        code.write_text(program)
        result = subprocess.run(
            ["gdb", "-q", "-batch", "-x", str(commands), "--args", sys.executable, "-u", str(code)],
            capture_output=True,
            text=True,
            env=os.environ,
            check=False,
        )
    return [line for line in result.stdout.splitlines() if line.startswith(("CALL", "HIT"))]


def run_verbose(program: str) -> list[str]:
    """Run `program` with the verbose modes of MKL and oneDNN, and return the lines that name a routine."""
    result = subprocess.run(
        [sys.executable, "-u", "-c", program],
        capture_output=True,
        text=True,
        env=os.environ | {"MKL_VERBOSE": "1", "ONEDNN_VERBOSE": "1"},
        check=True,
    )
    lines = []
    for line in result.stdout.splitlines():
        if line.startswith("CALL"):
            lines.append(line)
        elif line.startswith("MKL_VERBOSE S"):
            lines.append("  " + line.split(")")[0] + ")")
        elif ",exec," in line or "info,cpu,isa" in line:
            lines.append("  " + ",".join(line.split(",")[3:7]))
    return lines


def main() -> None:
    """Print the routine of each product of the test program."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", choices=["cpu", "cuda"], required=True)
    args = parser.parse_args()
    if args.device == "cpu":
        print("verbose modes of MKL and oneDNN:")
        print("\n".join(run_verbose(CPU_PRODUCTS)))
        entries, kernels = mkl_symbols("x(?:sgemm|sgemv)"), mkl_symbols(r"sgemm_kernel\w*")
        print(f"gdb, a breakpoint at each of: {', '.join(entries)}, and at {len(kernels)} SGEMM kernels")
        actions = {symbol: f'printf "HIT {symbol}\\n"' for symbol in entries}
        hits = run_under_gdb(actions, CPU_PRODUCTS, tuple(kernels))
    else:
        print(f"gdb, one breakpoint at each of: {', '.join(CUBLAS_ENTRIES)}")
        hits = run_under_gdb(CUBLAS_ENTRIES, CUDA_PRODUCTS)
    print("\n".join(hits))


if __name__ == "__main__":
    main()
