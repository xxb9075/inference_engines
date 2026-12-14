"""Print the GPU kernel that runs each matrix product of vLLM for one request: the prompt step and a decode step.

The script starts the in-process engine without CUDA graphs, so each product is a Python call. It replaces
`torch.nn.functional.linear` with a wrapper from outside, and it changes no vLLM code. The wrapper runs the
original function inside the torch profiler and keeps the name of the GPU kernel. The script prints, for
the prompt step and for one decode step, each weight shape with its row count, its count of calls, and its
kernel, and the code lines of vLLM that made the calls. It runs one request, and then two requests in one batch. It also prints the dispatch decisions
that vLLM makes for an unquantized linear layer on this GPU. Run from the repository root:

    CUDA_VISIBLE_DEVICES=1 VLLM_ENABLE_V1_MULTIPROCESSING=0 engines/vllm/env/.venv/bin/python \
        engines/vllm/src/probe_linear_kernels.py 2>&1 | grep PROBE
"""

import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from catalog import model_ref
from torch.profiler import ProfilerActivity, profile
from vllm import LLM, SamplingParams
from vllm.model_executor.kernels.linear.cute_dsl.skinny_gemm import shape_dynamic_skinny_gemm
from vllm.model_executor.kernels.linear.cute_dsl.skinny_gemm_plans import get_skinny_gemm_plan
from vllm.model_executor.layers.utils import dispatch_unquantized_gemm
from vllm.models.qwen3_5.nvidia.model import Qwen3_5Model
from vllm.platforms import current_platform
from vllm.v1.engine.core_client import InprocClient

QUESTIONS = ["In one sentence, what is a KV cache in LLM inference?", "In one sentence, what is a GPU kernel?"]

state: dict[str, Any] = {"armed": False, "step": 0, "calls": Counter(), "sites": Counter()}
original_linear = torch.nn.functional.linear
original_embed = Qwen3_5Model.embed_input_ids


def short(kernel: str) -> str:
    """A kernel name without its template arguments."""
    inner = re.search(r"Kernel2<(\w+)>", kernel)
    if inner:
        return inner.group(1)
    if "gemvx::kernel" in kernel:
        return "internal::gemvx::kernel"
    return re.split(r"[<(]", kernel)[0].removeprefix("void ").strip()


def linear(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
    """Run the original function. In an armed step, run it inside the profiler and keep the kernel name."""
    if not state["armed"] or not weight.is_cuda or weight.dim() != 2:
        return original_linear(x, weight, bias)
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        out = original_linear(x, weight, bias)
        torch.cuda.synchronize()
    kernels = " + ".join(short(e.name) for e in prof.events() or [] if e.device_type.name == "CUDA")
    rows = x.numel() // x.shape[-1]
    caller = sys._getframe(1)
    state["sites"][(state["step"], f"{Path(caller.f_code.co_filename).name}:{caller.f_lineno}")] += 1
    state["calls"][(state["step"], tuple(weight.shape), rows, str(weight.dtype)[6:], kernels)] += 1
    return out


def embed(self: Any, *args: Any, **kwargs: Any) -> Any:
    """Count a step: the model runner embeds the tokens one time at the start of each model call."""
    if state["armed"]:
        state["step"] += 1
    return original_embed(self, *args, **kwargs)


def run(llm: LLM, questions: list[str], label: str) -> None:
    """Run the requests in one batch, and print the products of the first two steps."""
    state.update(armed=True, step=0, calls=Counter(), sites=Counter())
    messages: Any = [[{"role": "user", "content": question}] for question in questions]
    llm.chat(messages, SamplingParams(temperature=0.0, max_tokens=3))
    state["armed"] = False
    for step in (1, 2):
        calls = {key: count for key, count in state["calls"].items() if key[0] == step}
        total = sum(calls.values())
        sites = ", ".join(f"{count} from {site}" for (s, site), count in state["sites"].items() if s == step)
        print(f"PROBE {label}, step {step}: {total} products, {sites}")
        for (_, shape, rows, dtype, kernels), count in calls.items():
            print(f"PROBE   {count:>3d} x weight {list(shape)} {dtype}, {rows} row(s): {kernels}")


def main() -> None:
    """Print the dispatch decisions, then the kernels of one request and of a batch of two requests."""
    torch.nn.functional.linear = linear
    Qwen3_5Model.embed_input_ids = embed  # type: ignore[method-assign]

    repo, revision = model_ref()
    llm = LLM(model=repo, revision=revision, enforce_eager=True)
    client = llm.llm_engine.engine_core
    assert isinstance(client, InprocClient), "set VLLM_ENABLE_V1_MULTIPROCESSING=0"
    runner: Any = client.engine_core.model_executor.driver_worker.worker.model_runner  # type: ignore[attr-defined]
    language: Any = runner.model.language_model

    capability = current_platform.get_device_capability()
    print(f"PROBE torch {torch.__version__}, {torch.cuda.get_device_name()}, capability {capability}")
    print(f"PROBE dispatch_unquantized_gemm('auto') = {dispatch_unquantized_gemm('auto').__name__}")
    shapes = Counter(tuple(p.shape) for p in language.parameters() if p.dim() == 2)
    plans = {shape: get_skinny_gemm_plan(*shape) for shape in shapes}
    print(
        f"PROBE weight shapes {len(shapes)}, shapes with a skinny GEMM plan: {sum(p is not None for p in plans.values())}"
    )
    marked = sum(bool(getattr(m, "use_skinny_gemm", False)) for m in language.modules())
    print(f"PROBE layers with use_skinny_gemm: {marked}")
    try:
        x = torch.randn(1, 2048, dtype=torch.bfloat16, device="cuda")
        shape_dynamic_skinny_gemm(x, torch.randn(12288, 2048, dtype=torch.bfloat16, device="cuda"))
        print("PROBE the skinny GEMM kernel of vLLM compiles and runs on this GPU")
    except Exception as error:  # noqa: BLE001
        text = re.sub(r"\x1b\[[0-9;]*m", "", str(error)).strip().splitlines()
        print(
            f"PROBE the skinny GEMM kernel of vLLM does not compile on this GPU: {type(error).__name__}: {text[0][:160]}"
        )

    run(llm, QUESTIONS[:1], "one request")
    run(llm, QUESTIONS, "two requests")


if __name__ == "__main__":
    main()
