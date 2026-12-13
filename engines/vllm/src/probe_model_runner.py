"""Record what the model runner does in one step: the request table, the batch, the graph, the sample.

The probe wraps methods of `GPUModelRunner`, the sampler, the CUDA graph manager, and the async output
from outside, then starts the normal CLI. It changes no vLLM code. Each call writes one JSON line to
``$PROBE_OUT`` (see `probe_lib.py`). With ``PROBE_TENSORS=1`` the events also hold tensor values. A read
of a GPU tensor waits for the GPU, so use the times only from a run without that variable. Run from the
repository root:

    CUDA_VISIBLE_DEVICES=1 PROBE_TENSORS=1 PROBE_OUT=<dir>/model_runner.jsonl \
        engines/vllm/env/.venv/bin/python engines/vllm/src/probe_model_runner.py \
        serve Qwen/Qwen3.5-2B --revision <revision> --port 8000

Then send requests with ``probe_loop_client.py``, stop the server with Ctrl-C, and read the events with
``loop_summary.py``.
"""

import os
from collections import Counter
from typing import Any

import vllm.v1.worker.gpu.model_runner as model_runner_module
from probe_lib import emit, run_cli, safe, wrap
from vllm.v1.worker.gpu.async_utils import AsyncOutput
from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager, ModelCudaGraphManager
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from vllm.v1.worker.gpu.sample.sampler import Sampler

TENSORS = os.environ.get("PROBE_TENSORS") == "1"
_live = False  # True while a step of a real request runs. Warm-up and capture runs are not recorded.
_described = False


def is_dummy(args: tuple, kwargs: dict) -> bool:
    """True for the runs that vLLM makes at startup: the memory profile, the warm-up, the graph capture."""
    return bool(kwargs.get("dummy_run") or (len(args) > 2 and args[2]))


def shape(tensor: Any) -> list[Any] | None:
    """The shape, the data type, and the device of a tensor."""
    if tensor is None:
        return None
    return [list(tensor.shape), str(tensor.dtype).replace("torch.", ""), str(tensor.device)]


def values(tensor: Any) -> Any:
    """The values of a small tensor, only with PROBE_TENSORS=1."""
    return tensor.tolist() if TENSORS and tensor is not None else None


def row_state(runner: Any, idx: Any) -> dict[str, Any]:
    """The rows `idx` of the request table, only with PROBE_TENSORS=1."""
    if not TENSORS:
        return {}
    states = runner.req_states
    # The reads of the GPU tensors come first: each one waits for the kernels that write the table.
    total = states.total_len.gpu[idx].tolist()
    computed = states.num_computed_tokens.gpu[idx].tolist()
    last = states.last_sampled_tokens[idx].flatten().tolist()
    # `all_token_ids` is host memory that the GPU reads through UVA. Read it on the host side.
    uva = getattr(states.all_token_ids, "_uva_buf", None)
    table = states.all_token_ids.gpu if uva is None else uva.np
    tails = [table[int(i), max(0, n - 3) : n].tolist() for i, n in zip(idx.tolist(), total, strict=True)]
    return {
        "num_computed_tokens": computed,
        "last_sampled_tokens": last,
        "total_len": total,
        "all_token_ids_tail": tails,
        "all_token_ids_memory": "host, read by the GPU through UVA" if uva is not None else "GPU",
    }


def describe_runner(runner: Any) -> dict[str, Any]:
    """The sizes that the model runner fixed at startup."""
    states = runner.req_states
    buffers = runner.input_buffers
    manager = runner.cudagraph_manager
    graphs = Counter(str(desc.cg_mode) for desc in manager.graphs)
    full = sorted((d.num_tokens, d.num_reqs, d.uniform_token_count) for d in manager.graphs)
    return {
        "max_num_reqs": runner.max_num_reqs,
        "max_num_tokens": runner.max_num_tokens,
        "max_model_len": runner.max_model_len,
        "vocab_size": runner.vocab_size,
        "decode_query_len": runner.decode_query_len,
        "free_indices": len(states.free_indices),
        "all_token_ids": shape(states.all_token_ids.gpu),
        "all_token_ids_uva": hasattr(states.all_token_ids, "_uva_buf"),
        "num_computed_tokens": shape(states.num_computed_tokens.gpu),
        "last_sampled_tokens": shape(states.last_sampled_tokens),
        "input_ids": shape(buffers.input_ids),
        "positions": shape(buffers.positions),
        "query_start_loc": shape(buffers.query_start_loc),
        "seq_lens": shape(buffers.seq_lens),
        "sampler": type(runner.sampler).__name__,
        "temperature": shape(runner.sampler.sampling_states.temperature.gpu),
        "graphs_by_mode": dict(graphs),
        "full_graphs": full,
        "candidate_keys": sorted(k[0] for k in manager._candidates),
        "decode_desc_keys": [list(k) for k in manager._decode_descs],
        "use_breakable_cg": manager.use_breakable_cg,
        "streams": [str(runner.main_stream), str(runner.output_copy_stream)],
    }


# ---- one step: execute_model ----
def b_execute(self: Any, args: tuple, kwargs: dict) -> dict[str, Any]:
    global _live, _described
    _live = not is_dummy(args, kwargs)
    # vLLM warms its kernels with requests that have an id with a leading underscore. Describe the
    # runner at the first step of a request of a client: the graphs exist by then.
    if _live and not _described and any(not r.startswith("_") for r in args[0].num_scheduled_tokens):
        _described = True
        emit("GPUModelRunner.startup", **safe(describe_runner, self))
    return {"skip": not _live}


def d_execute(self: Any, args: tuple, kwargs: dict, out: Any) -> dict[str, Any]:
    scheduler_output = args[0]
    state = self.execute_model_state
    return {
        "scheduled": dict(scheduler_output.num_scheduled_tokens),
        "new_req_ids": [r.req_id for r in scheduler_output.scheduled_new_reqs],
        "finished_req_ids": sorted(scheduler_output.finished_req_ids),
        "returns": type(out).__name__,
        "hidden_states": None if state is None else shape(state.hidden_states),
    }


def d_add(self: Any, args: tuple, kwargs: dict, out: Any) -> dict[str, Any]:
    new = args[0].scheduled_new_reqs
    states = self.req_states
    rows = [
        {
            "req_id": r.req_id,
            "req_index": states.req_id_to_index[r.req_id],
            "prompt_len": r.prompt_len,
            "num_computed_tokens": r.num_computed_tokens,
            "block_ids": [list(b) for b in r.block_ids],
        }
        for r in new
    ]
    return {"skip": not new, "new": rows, "num_reqs": states.num_reqs, "free_indices": len(states.free_indices)}


def d_update(self: Any, args: tuple, kwargs: dict, out: Any) -> dict[str, Any]:
    cached = args[0].scheduled_cached_reqs
    return {
        "skip": not cached.req_ids,
        "req_ids": list(cached.req_ids),
        "num_computed_tokens": list(cached.num_computed_tokens),
        "new_block_ids": [None if b is None else [list(g) for g in b] for b in cached.new_block_ids],
    }


def d_finish(self: Any, args: tuple, kwargs: dict, out: Any) -> dict[str, Any]:
    finished = sorted(args[0].finished_req_ids)
    return {"skip": not finished, "finished": finished, "free_indices": len(self.req_states.free_indices)}


def d_gather(self: Any, args: tuple, kwargs: dict, out: Any) -> dict[str, Any]:
    batch, uniform = out
    if batch is None:
        return {"skip": True}
    return {
        "req_ids": list(batch.req_ids),
        "num_scheduled_tokens": batch.num_scheduled_tokens.tolist(),
        "idx_mapping": batch.idx_mapping_np.tolist(),
        "is_prefilling": batch.is_prefilling_np.tolist(),
        "decode_graph_eligible": batch.decode_graph_eligible,
        "uniform_token_count": uniform,
    }


_dispatch = model_runner_module.dispatch_cg_and_sync_dp


def dispatch(*args: Any, **kwargs: Any) -> Any:
    """Record the batch shape that goes in and the graph descriptor that comes out."""
    out = _dispatch(*args, **kwargs)
    if _live:
        desc = out[0]
        emit(
            "dispatch_cg",
            num_reqs=args[1],
            num_tokens=args[2],
            uniform_token_count=args[3],
            max_query_len=kwargs.get("max_query_len"),
            cg_mode=str(desc.cg_mode),
            desc_num_tokens=desc.num_tokens,
            desc_num_reqs=desc.num_reqs,
            desc_uniform_token_count=desc.uniform_token_count,
        )
    return out


model_runner_module.dispatch_cg_and_sync_dp = dispatch  # type: ignore[assignment]


def d_prepare_inputs(self: Any, args: tuple, kwargs: dict, out: Any) -> dict[str, Any]:
    n = out.num_tokens
    return {
        "req_ids": list(out.req_ids),
        "num_reqs": out.num_reqs,
        "num_reqs_after_padding": out.num_reqs_after_padding,
        "num_tokens": n,
        "num_tokens_after_padding": out.num_tokens_after_padding,
        "idx_mapping": out.idx_mapping_np.tolist(),
        "query_start_loc_np": out.query_start_loc_np.tolist()[: out.num_reqs + 1],
        "input_ids_shape": shape(out.input_ids),
        "input_ids": values(out.input_ids[:n]),
        "positions": values(out.positions[:n]),
        "seq_lens": values(out.seq_lens[: out.num_reqs]),
        "logits_indices": values(out.logits_indices),
        **({"table": row_state(self, out.idx_mapping)} if TENSORS else {}),
    }


def d_prepare_attn(self: Any, args: tuple, kwargs: dict, out: Any) -> dict[str, Any]:
    block_tables, slot_mappings = out
    batch = args[0]
    return {
        "block_tables": [shape(t) for t in block_tables],
        "block_table_heads": [values(t[: batch.num_reqs, :2]) for t in block_tables],
        "slot_mappings": shape(slot_mappings),
        "slot_mapping_values": values(slot_mappings[:, : batch.num_tokens]),
    }


def d_run_graph(self: Any, args: tuple, kwargs: dict, out: Any) -> dict[str, Any]:
    return {"skip": not _live}


# ---- one step: sample_tokens ----
def d_sample_tokens(self: Any, args: tuple, kwargs: dict, out: Any) -> dict[str, Any]:
    return {"returns": type(out).__name__}


def d_sample(self: Any, args: tuple, kwargs: dict, out: Any) -> dict[str, Any]:
    hidden_states, batch = args[0], args[1]
    sampler_output, num_sampled, _num_rejected = out
    return {
        "hidden_states": shape(hidden_states),
        "logits_rows": int(batch.logits_indices.shape[0]),
        "sampled_token_ids": values(sampler_output.sampled_token_ids),
        "sampled_shape": shape(sampler_output.sampled_token_ids),
        "num_sampled": values(num_sampled),
    }


def d_sampler(self: Any, args: tuple, kwargs: dict, out: Any) -> dict[str, Any]:
    logits, batch = args[0], args[1]
    info: dict[str, Any] = {"logits": shape(logits), "skip": not _live}
    if TENSORS and _live:
        top = logits.float().topk(3, dim=-1)
        idx = batch.idx_mapping_np
        info["top3_ids"] = top.indices.tolist()
        info["top3_logits"] = [[round(x, 3) for x in row] for row in top.values.tolist()]
        info["temperature"] = self.sampling_states.temperature.np[idx].tolist()
        info["seeds_set"] = self.sampling_states.seeds_set[idx].tolist()
        info["needs_logits_processing"] = self.needs_logits_processing[idx].tolist()
    return info


def b_postprocess(self: Any, args: tuple, kwargs: dict) -> dict[str, Any]:
    return {"before": row_state(self, args[0]), "skip": not _live}


def d_postprocess(self: Any, args: tuple, kwargs: dict, out: Any) -> dict[str, Any]:
    return {"idx_mapping": values(args[0]), "sampled": values(args[1]), "after": row_state(self, args[0])}


def d_get_output(self: Any, args: tuple, kwargs: dict, out: Any) -> dict[str, Any]:
    return {"req_ids": list(out.req_ids), "sampled_token_ids": [list(x) for x in out.sampled_token_ids]}


wrap(GPUModelRunner, "execute_model", d_execute, b_execute)
wrap(GPUModelRunner, "finish_requests", d_finish)
wrap(GPUModelRunner, "add_requests", d_add)
wrap(GPUModelRunner, "update_requests", d_update)
wrap(GPUModelRunner, "gather_batch_req_state", d_gather)
wrap(GPUModelRunner, "prepare_inputs", d_prepare_inputs)
wrap(GPUModelRunner, "prepare_attn", d_prepare_attn)
wrap(ModelCudaGraphManager, "run_fullgraph", d_run_graph)
wrap(CudaGraphManager, "run_pw_graph", d_run_graph)
wrap(GPUModelRunner, "sample_tokens", d_sample_tokens)
wrap(GPUModelRunner, "sample", d_sample)
wrap(Sampler, "__call__", d_sampler)
wrap(GPUModelRunner, "postprocess_sampled", d_postprocess, b_postprocess)
wrap(AsyncOutput, "get_output", d_get_output)

if __name__ == "__main__":
    run_cli()
