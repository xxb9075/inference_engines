"""Print what one model call of vLLM computes for one request: each stage with its input and output shapes.

The script starts the in-process engine without CUDA graphs, so each stage of a step is a Python call. It
wraps the stage methods of the Qwen3.5 model classes and of the sampler from outside, and it changes no
vLLM code. It prints the stages of the first two steps of one chat request: the step with the prompt and
the first step with one token. It also prints the weight matrices of one layer of each kind, and the bytes
of the weights that vLLM holds. Run from the repository root:

    CUDA_VISIBLE_DEVICES=1 VLLM_ENABLE_V1_MULTIPROCESSING=0 engines/vllm/env/.venv/bin/python \
        engines/vllm/src/probe_decoder_step.py 2>&1 | grep PROBE
"""

import argparse
import functools
from typing import Any

import torch
from catalog import model_ref
from vllm import LLM, SamplingParams
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import QwenGatedDeltaNetAttention
from vllm.model_executor.models.qwen3_moe import Qwen3MoeMLP
from vllm.model_executor.models.qwen3_next import Qwen3NextAttention
from vllm.models.qwen3_5.nvidia.model import (
    Qwen3_5DecoderLayer,
    Qwen3_5ForCausalLMBase,
    Qwen3_5Model,
    Qwen3_5RMSNorm,
)
from vllm.v1.engine.core_client import InprocClient
from vllm.v1.worker.gpu.sample.sampler import Sampler

QUESTION = "In one sentence, what is a KV cache in LLM inference?"
GATED_DELTA_NET_LAYER = "layers.0"
ATTENTION_LAYER = "layers.3"
STEPS_TO_PRINT = 2

state: dict[str, Any] = {"armed": False, "step": 0, "names": {}, "lines": []}


def shapes(value: Any) -> str:
    """Describe the tensors of a call argument or of a result."""
    if isinstance(value, torch.Tensor):
        return f"{list(value.shape)} {str(value.dtype).removeprefix('torch.')}"
    if isinstance(value, (tuple, list)):
        return ", ".join(shapes(item) for item in value)
    if hasattr(value, "sampled_token_ids"):
        return f"token ids {value.sampled_token_ids.tolist()}"
    return type(value).__name__


def first_tensor(args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
    """Return the tensor that a stage gets as its input."""
    for name in ("hidden_states", "inputs_embeds", "input_ids", "x", "logits"):
        if isinstance(kwargs.get(name), torch.Tensor):
            return kwargs[name]
    return next((arg for arg in args if isinstance(arg, torch.Tensor)), None)


def watch(cls: type, method: str, counts_step: bool = False) -> None:
    """Wrap `cls.method` so that a call in the first steps of the request adds one line to the output."""
    original = getattr(cls, method)

    @functools.wraps(original)
    def call(self: Any, *args: Any, **kwargs: Any) -> Any:
        if state["armed"] and counts_step:
            state["step"] += 1
        out = original(self, *args, **kwargs)
        name = state["names"].get(id(self), cls.__name__)
        shown = (
            "layers." not in name or f"{GATED_DELTA_NET_LAYER}." in f"{name}." or f"{ATTENTION_LAYER}." in f"{name}."
        )
        if state["armed"] and state["step"] <= STEPS_TO_PRINT and shown:
            state["lines"].append(
                f"step {state['step']} {name} {cls.__name__}.{method}: "
                f"{shapes(first_tensor(args, kwargs))} -> {shapes(out)}"
            )
        return out

    setattr(cls, method, call)


def print_weights(model: torch.nn.Module, layer: str) -> None:
    """Print the matrices of one layer as vLLM holds them."""
    for name, parameter in model.named_parameters():
        if f".{layer}." in name and parameter.dim() > 1:
            print(f"PROBE weight {name.split('.model.')[-1]} {list(parameter.shape)} {str(parameter.dtype)[6:]}")


def parameter_bytes(module: torch.nn.Module) -> int:
    """The bytes of the parameters of a module. A parameter that two layers share counts one time."""
    seen = {id(p): p.numel() * p.element_size() for p in module.parameters()}
    return sum(seen.values())


def main() -> None:
    """Start the engine, run one request, and print the stages of its first two steps."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-tokens", type=int, default=4)
    args = parser.parse_args()

    # The model runner embeds the tokens first and gives the rows to `forward`, so the embedding starts a step.
    watch(Qwen3_5Model, "embed_input_ids", counts_step=True)
    watch(Qwen3_5Model, "forward")
    watch(Qwen3_5DecoderLayer, "forward")
    watch(Qwen3_5RMSNorm, "forward")
    watch(QwenGatedDeltaNetAttention, "forward_cuda")
    watch(Qwen3NextAttention, "forward")
    watch(Qwen3MoeMLP, "forward")
    watch(Qwen3_5ForCausalLMBase, "compute_logits")
    watch(Sampler, "__call__")

    repo, revision = model_ref()
    llm = LLM(model=repo, revision=revision, enforce_eager=True)
    client = llm.llm_engine.engine_core
    assert isinstance(client, InprocClient), "set VLLM_ENABLE_V1_MULTIPROCESSING=0"
    runner: Any = client.engine_core.model_executor.driver_worker.worker.model_runner  # type: ignore[attr-defined]
    model: torch.nn.Module = runner.model
    language: Any = model.language_model  # type: ignore[attr-defined]
    state["names"] = {id(module): name or "model" for name, module in language.named_modules()}
    state["names"][id(runner.sampler)] = "sampler"

    print(f"PROBE model class {type(model).__name__}, language model {type(language).__name__}")
    print(f"PROBE the output head is the token table: {language.lm_head is language.model.embed_tokens}")
    print(f"PROBE token table {list(language.model.embed_tokens.weight.shape)}")
    print(
        f"PROBE layers {len(language.model.layers)}: "
        + " ".join(layer.layer_type[0] for layer in language.model.layers)
    )
    print_weights(language, GATED_DELTA_NET_LAYER)
    print_weights(language, ATTENTION_LAYER)
    total = parameter_bytes(model)
    text = parameter_bytes(language)
    print(f"PROBE parameter bytes: whole model {total:,}, language model {text:,}, the rest {total - text:,}")

    state["armed"] = True
    outputs = llm.chat(
        [{"role": "user", "content": QUESTION}], SamplingParams(temperature=0.0, max_tokens=args.max_tokens)
    )
    state["armed"] = False
    for line in state["lines"]:
        print("PROBE", line)
    output = outputs[0]
    print(f"PROBE model calls {state['step']}")
    print(
        f"PROBE prompt tokens {len(output.prompt_token_ids or [])}, new token ids {list(output.outputs[0].token_ids)}"
    )
    print(f"PROBE text {output.outputs[0].text!r}, finish reason {output.outputs[0].finish_reason}")


if __name__ == "__main__":
    main()
