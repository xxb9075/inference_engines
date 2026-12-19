"""Compare `linear_gelu` on the Apple GPU with numpy, for a small shape that a reader can check by hand."""

import platform
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from topics.apple_gpu_bringup.src.measure import build

pytestmark = pytest.mark.skipif(
    platform.system() != "Darwin" or shutil.which("swift") is None, reason="needs macOS with Xcode and a Metal GPU"
)

M, K, N = 64, 96, 48


def reference(a: np.ndarray, x: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Y = gelu(A X + B) in float64, with the tanh form of GELU."""
    v = a.astype(np.float64) @ x.astype(np.float64) + b.astype(np.float64)[:, None]
    return 0.5 * v * (1 + np.tanh(np.sqrt(2 / np.pi) * (v + 0.044715 * v**3)))


@pytest.mark.parametrize("library", ["source", "metallib"])
def test_linear_gelu_matches_numpy(tmp_path: Path, library: str) -> None:
    rng = np.random.default_rng(0)
    a = (rng.uniform(-1, 1, (M, K)) * np.sqrt(3 / K)).astype(np.float32)
    x = rng.uniform(-1, 1, (K, N)).astype(np.float32)
    b = (rng.uniform(-1, 1, M) * 0.5).astype(np.float32)
    for name, value in {"a": a, "x": x, "b": b}.items():
        value.tofile(tmp_path / f"{name}.f32")
    flags = ["--m", str(M), "--k", str(K), "--n", str(N), "--dir", str(tmp_path), "--library", library]
    subprocess.run([str(build()), "check", *flags], check=True)
    y = np.fromfile(tmp_path / "y.f32", dtype=np.float32).reshape(M, N)
    # The GPU sums K = 96 float32 products in one order, with fused multiply-adds, and the reference sums in
    # float64. On the M5 the largest error was 5.3e-7 (2026-12-18), about 2 float32 units in the last place of
    # max |Y| = 2.0. The tolerance 1e-5 leaves room for another order of the sum, and catches a wrong element.
    np.testing.assert_allclose(y, reference(a, x, b), rtol=0, atol=1e-5)
