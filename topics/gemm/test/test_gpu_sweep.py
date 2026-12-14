"""The helpers of the GPU sweep that need no GPU."""

import torch

from topics.gemm.src.gpu_sweep import RING_BYTES, best_rate, ring_length, short


def test_ring_is_larger_than_the_cache() -> None:
    # 12288 * 2048 * 2 = 50,331,648 bytes for each bfloat16 matrix: 17 of them give 856 MB, 16 give 805 MB.
    assert ring_length(12288, 2048, torch.bfloat16) == 17
    assert 17 * 50_331_648 >= RING_BYTES > 16 * 50_331_648
    assert ring_length(12288, 2048, torch.float32) == 9
    assert ring_length(32, 2048, torch.bfloat16) == 64
    assert ring_length(248320, 2048, torch.bfloat16) == 1


def test_short_kernel_names() -> None:
    gemv = "std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, float>(cublasGemvParams<int>)"
    gemm = "void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_128x2_tn_align8>(Params)"
    assert short([gemv]) == "internal::gemvx::kernel"
    assert short([gemm]) == "cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_128x2_tn_align8"
    assert short(["Memset (Device)", "ampere_sgemm_64x64_tn"]) == "Memset + ampere_sgemm_64x64_tn"


def test_best_rate_is_the_largest_rate_of_a_sweep() -> None:
    # 1 row in 50 us is 1.0 TFLOPS. 1024 rows in 306.05 us are 168.4 TFLOPS.
    times = {1: {"seconds": 50e-6}, 1024: {"seconds": 306.05e-6}}
    assert abs(best_rate(12288, 2048, torch.bfloat16, times) - 168.4e12) < 0.05e12
