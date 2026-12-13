"""Trace one chat request through the processes and the modules of the vLLM server.

The probe wraps methods of vLLM classes from outside, then starts the normal CLI. It changes no vLLM
code. The wraps are at module level, so the EngineCore process gets them too (fork copies them, and
spawn runs this file again as ``__mp_main__``). Each wrap appends one JSON line to ``$PROBE_OUT``.
A request with the header ``X-Request-Id: probe-trace`` also records every Python function that
starts while the request is alive (``sys.monitoring``), per process, in ``$PROBE_OUT.files.<proc>``.
Run from the repository root:

    CUDA_VISIBLE_DEVICES=1 PROBE_OUT=<dir>/trace.jsonl engines/vllm/env/.venv/bin/python \
        engines/vllm/src/probe_trace.py serve Qwen/Qwen3.5-2B --revision <revision> --port 8000

Then send the marked request with ``probe_client.py``, stop the server with Ctrl-C, and read the trace
with ``trace_summary.py``.
"""

import functools
import inspect
import json
import multiprocessing
import os
import sys
import threading
import time

from vllm.entrypoints.openai.chat_completion.serving import OpenAIServingChat
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine.async_llm import AsyncLLM
from vllm.v1.engine.core import EngineCore
from vllm.v1.engine.core_client import AsyncMPClient
from vllm.v1.engine.input_processor import InputProcessor
from vllm.v1.engine.output_processor import OutputProcessor, RequestOutputCollector
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from vllm.v1.worker.gpu_worker import Worker

OUT = os.environ.get("PROBE_OUT", "trace.jsonl")
MARK = "probe-trace"
_fd = None


def emit(ev: str, **fields) -> None:
    """Append one event line. O_APPEND keeps the lines of two processes whole."""
    global _fd
    if _fd is None:
        _fd = os.open(OUT, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    fields.setdefault("t", time.time_ns())
    row = {
        "ev": ev,
        "pid": os.getpid(),
        "proc": multiprocessing.current_process().name,
        "thread": threading.current_thread().name,
        **fields,
    }
    os.write(_fd, (json.dumps(row, default=str) + "\n").encode())


# ---- which Python functions run while the marked request is alive ----
_seen: set[tuple[str, str]] = set()
_TOOL = sys.monitoring.PROFILER_ID


def _on_start(code, _offset):
    _seen.add((code.co_filename, code.co_qualname))
    return sys.monitoring.DISABLE


def coverage_start() -> None:
    """Record each function that starts from now on, once."""
    _seen.clear()
    if sys.monitoring.get_tool(_TOOL) is None:
        sys.monitoring.use_tool_id(_TOOL, "probe")
        sys.monitoring.register_callback(_TOOL, sys.monitoring.events.PY_START, _on_start)
    sys.monitoring.restart_events()
    sys.monitoring.set_events(_TOOL, sys.monitoring.events.PY_START)
    emit("coverage_start")


def coverage_stop(tag: str) -> None:
    """Stop the record and write it."""
    if sys.monitoring.get_tool(_TOOL) is None or not sys.monitoring.get_events(_TOOL):
        return
    sys.monitoring.set_events(_TOOL, 0)
    with open(f"{OUT}.files.{tag}", "w") as f:
        json.dump(sorted(_seen), f)
    emit("coverage_stop", functions=len(_seen))


def safe(describe, *args):
    """Run a describe function. A probe error must not break the server."""
    try:
        return describe(*args)
    except Exception as e:  # noqa: BLE001
        return {"probe_error": repr(e)}


def wrap(cls, name: str, describe) -> None:
    """Replace ``cls.name`` by a wrap that logs its start, its end, and ``describe(self, args, kwargs, out)``."""
    original = getattr(cls, name)
    label = f"{cls.__name__}.{name}"

    if inspect.isasyncgenfunction(original):

        @functools.wraps(original)
        async def agen(self, *args, **kwargs):
            t0 = time.time_ns()
            i = 0
            async for item in original(self, *args, **kwargs):
                emit(label + ".yield", t0=t0, i=i, **safe(describe, self, args, kwargs, item))
                i += 1
                yield item
            emit(label + ".end", t0=t0, chunks=i)
            coverage_stop("api")

        setattr(cls, name, agen)
    elif inspect.iscoroutinefunction(original):

        @functools.wraps(original)
        async def acall(self, *args, **kwargs):
            t0 = time.time_ns()
            out = await original(self, *args, **kwargs)
            emit(label, t0=t0, cls=type(self).__name__, **safe(describe, self, args, kwargs, out))
            return out

        setattr(cls, name, acall)
    else:

        @functools.wraps(original)
        def call(self, *args, **kwargs):
            t0 = time.time_ns()
            out = original(self, *args, **kwargs)
            emit(label, t0=t0, cls=type(self).__name__, **safe(describe, self, args, kwargs, out))
            return out

        setattr(cls, name, call)


# ---- API server process ----
def d_create(self, args, kwargs, out):
    request = args[0]
    return {
        "messages": len(request.messages),
        "max_tokens": request.max_tokens,
        "stream": request.stream,
        "returns": type(out).__name__,
    }


_create = OpenAIServingChat.create_chat_completion


@functools.wraps(_create)
async def create_chat_completion(self, request, raw_request=None):
    """Start the function record for the marked request, then call vLLM."""
    if raw_request is not None and raw_request.headers.get("X-Request-Id") == MARK:
        coverage_start()
    emit("OpenAIServingChat.create_chat_completion.enter")
    return await _create(self, request, raw_request)


OpenAIServingChat.create_chat_completion = create_chat_completion


def d_render(self, args, kwargs, out):
    _conversation, engine_inputs = out
    ids = self._extract_prompt_components(engine_inputs[0]).token_ids
    return {
        "engine_inputs": len(engine_inputs),
        "input_type": engine_inputs[0].get("type"),
        "prompt_tokens": len(ids),
        "first_ids": list(ids[:6]),
    }


def d_stream(self, args, kwargs, item):
    return {"bytes": len(item), "head": item[:160]}


def d_process_inputs(self, args, kwargs, out):
    p = out.sampling_params
    return {
        "request_id": out.request_id,
        "returns": type(out).__name__,
        "prompt_tokens": len(out.prompt_token_ids),
        "max_tokens": p.max_tokens,
        "temperature": p.temperature,
        "output_kind": str(p.output_kind),
    }


def d_generate_add(self, args, kwargs, out):
    return {
        "request_id": args[0] if args else kwargs.get("request_id"),
        "returns": type(out).__name__,
        "engine_core": type(self.engine_core).__name__,
    }


def d_send(self, args, kwargs, out):
    return {"request_id": args[0].request_id}


def d_get_output(self, args, kwargs, out):
    return {"outputs": [(o.request_id, list(o.new_token_ids), str(o.finish_reason)) for o in out.outputs]}


def d_process_outputs(self, args, kwargs, out):
    return {"num": len(args[0])}


def d_put(self, args, kwargs, out):
    o = args[0]
    c = o.outputs[0]
    return {"request_id": o.request_id, "text": c.text, "token_ids": list(c.token_ids), "finished": o.finished}


wrap(OpenAIServingChat, "render_chat_request", d_render)
wrap(OpenAIServingChat, "chat_completion_stream_generator", d_stream)
wrap(InputProcessor, "process_inputs", d_process_inputs)
wrap(AsyncLLM, "add_request", d_generate_add)
wrap(AsyncMPClient, "add_request_async", d_send)
wrap(AsyncMPClient, "get_output_async", d_get_output)
wrap(OutputProcessor, "process_outputs", d_process_outputs)
wrap(RequestOutputCollector, "put", d_put)


# ---- EngineCore process ----
def d_preprocess(self, args, kwargs, out):
    request, _wave = out
    return {
        "request_id": request.request_id,
        "returns": type(request).__name__,
        "status": str(request.status),
        "prompt_tokens": request.num_prompt_tokens,
    }


def d_core_add(self, args, kwargs, out):
    request = args[0]
    if MARK in request.request_id:
        coverage_start()
    return {
        "request_id": request.request_id,
        "waiting": len(self.scheduler.waiting),
        "running": len(self.scheduler.running),
    }


def d_schedule(self, args, kwargs, out):
    new = [
        {
            "req_id": r.req_id,
            "prompt_tokens": len(r.prompt_token_ids or []),
            "blocks_per_group": [len(b) for b in r.block_ids],
            "block_ids": [list(b) for b in r.block_ids],
            "num_computed_tokens": r.num_computed_tokens,
        }
        for r in out.scheduled_new_reqs
    ]
    cached = out.scheduled_cached_reqs
    return {
        "num_scheduled_tokens": dict(out.num_scheduled_tokens),
        "total": out.total_num_scheduled_tokens,
        "new_reqs": new,
        "cached_req_ids": list(cached.req_ids),
        "cached_num_computed_tokens": list(cached.num_computed_tokens),
        "finished_req_ids": sorted(out.finished_req_ids),
        "waiting": len(self.waiting),
        "running": len(self.running),
    }


def d_step(self, args, kwargs, out):
    return {
        "executed": out[1],
        "has_outputs": bool(out[0]),
        "executor": type(self.model_executor).__name__,
        "scheduler": type(self.scheduler).__name__,
        "batch_queue_size": self.batch_queue_size,
    }


def d_worker(self, args, kwargs, out):
    return {"returns": type(out).__name__, "runner": type(self.model_runner).__name__}


def d_execute(self, args, kwargs, out):
    state = self.execute_model_state
    info: dict = {"returns": type(out).__name__}
    if state is not None:
        info["hidden_states"] = (
            None if state.hidden_states is None else [list(state.hidden_states.shape), str(state.hidden_states.dtype)]
        )
        info["cudagraph_stats"] = repr(state.cudagraph_stats)
        b = state.input_batch
        info["num_reqs"] = getattr(b, "num_reqs", None)
        info["num_tokens"] = getattr(b, "num_tokens", None)
        info["num_tokens_after_padding"] = getattr(b, "num_tokens_after_padding", None)
    return info


def d_sample(self, args, kwargs, out):
    return {"returns": type(out).__name__}


def d_update(self, args, kwargs, out):
    mro = args[1]
    rows = [(o.request_id, list(o.new_token_ids), str(o.finish_reason)) for eco in out.values() for o in eco.outputs]
    info = {
        "model_output": type(mro).__name__,
        "req_ids": list(mro.req_ids),
        "sampled_token_ids": [list(x) for x in mro.sampled_token_ids],
        "outputs": rows,
        "running": len(self.running),
    }
    if any(MARK in r[0] and r[2] != "None" for r in rows):
        coverage_stop("core")
    return info


wrap(EngineCore, "preprocess_add_request", d_preprocess)
wrap(EngineCore, "add_request", d_core_add)
wrap(EngineCore, "step", d_step)
wrap(EngineCore, "step_with_batch_queue", d_step)
wrap(Scheduler, "schedule", d_schedule)
wrap(Scheduler, "update_from_output", d_update)
wrap(Worker, "execute_model", d_worker)
wrap(GPUModelRunner, "execute_model", d_execute)
wrap(GPUModelRunner, "sample_tokens", d_sample)

if __name__ == "__main__":
    from vllm.entrypoints.cli.main import main

    sys.argv[0] = "vllm"
    emit("probe_main", argv=sys.argv)
    main()
