"""Record what the busy loop of EngineCore does for each request: the queues, the steps, and the waits.

The probe wraps methods of `EngineCore`, `EngineCoreProc`, the scheduler, and the two msgpack coders
from outside, then starts the normal CLI. It changes no vLLM code. Each call writes one JSON line to
``$PROBE_OUT`` (see `probe_lib.py`). Run from the repository root:

    CUDA_VISIBLE_DEVICES=1 PROBE_OUT=<dir>/engine_core.jsonl engines/vllm/env/.venv/bin/python \
        engines/vllm/src/probe_engine_core.py serve Qwen/Qwen3.5-2B --revision <revision> --port 8000

Then send requests with ``probe_loop_client.py``, stop the server with Ctrl-C, and read the events with
``loop_summary.py``.
"""

from typing import Any

from probe_lib import run_cli, wrap
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine.core import EngineCore, EngineCoreProc
from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder

REQUEST_FIELDS = (
    "status",
    "num_prompt_tokens",
    "num_tokens",
    "num_output_tokens",
    "num_computed_tokens",
    "num_output_placeholders",
    "max_tokens",
    "priority",
    "client_index",
)


def request_state(request: Any) -> dict[str, Any]:
    """The counters of one `Request` that the scheduler changes."""
    return {
        name: str(getattr(request, name)) if name == "status" else getattr(request, name) for name in REQUEST_FIELDS
    }


def states(scheduler: Any, req_ids: Any) -> dict[str, Any]:
    """The counters of each request of `req_ids` that the scheduler still holds."""
    return {r: request_state(scheduler.requests[r]) for r in req_ids if r in scheduler.requests}


# ---- the input thread: bytes -> EngineCoreRequest -> Request ----
def d_decode(self: Any, args: tuple, kwargs: dict, out: Any) -> dict[str, Any]:
    bufs = args[0]
    frames = [bufs] if isinstance(bufs, (bytes, bytearray, memoryview)) else list(bufs)
    sizes = [len(getattr(f, "buffer", f)) for f in frames]
    return {"returns": type(out).__name__, "frames": len(frames), "bytes": sum(sizes)}


def d_preprocess(self: Any, args: tuple, kwargs: dict, out: Any) -> dict[str, Any]:
    message = args[0]
    request, _wave = out
    ids = message.prompt_token_ids
    params = message.sampling_params
    return {
        "message": type(message).__name__,
        "message_fields": len(type(message).__struct_fields__),
        "message_ids_type": f"{type(ids).__name__}[{getattr(ids, 'dtype', '')}]",
        "message_prompt_tokens": len(ids),
        "message_max_tokens": params.max_tokens,
        "message_temperature": params.temperature,
        "request_id": request.request_id,
        "returns": type(request).__name__,
        "request_attributes": len(vars(request)),
        "request_ids_type": type(request.prompt_token_ids).__name__,
        "block_hashes": len(request.block_hashes),
        "has_block_hasher": self.request_block_hasher is not None,
        **request_state(request),
    }


# ---- the main thread: the busy loop ----
def b_input_queue(self: Any, args: tuple, kwargs: dict) -> dict[str, Any]:
    return {"has_work": self.has_work(), "queued": self.input_queue.qsize()}


def d_client_request(self: Any, args: tuple, kwargs: dict, out: Any) -> dict[str, Any]:
    request_type, request = args
    info: dict[str, Any] = {"type": request_type.name}
    if request_type.name == "ADD":
        info["request_id"] = request[0].request_id
    elif request_type.name == "ABORT":
        info["request_ids"] = list(request)
    elif request_type.name == "UTILITY":
        info["method"] = request[2]
    return info


def d_core_add(self: Any, args: tuple, kwargs: dict, out: Any) -> dict[str, Any]:
    scheduler = self.scheduler
    return {"request_id": args[0].request_id, "waiting": len(scheduler.waiting), "running": len(scheduler.running)}


def b_step(self: Any, args: tuple, kwargs: dict) -> dict[str, Any]:
    queue = self.batch_queue
    return {"queue_before": None if queue is None else len(queue)}


def d_step(self: Any, args: tuple, kwargs: dict, out: Any) -> dict[str, Any]:
    outputs, executed = out
    queue = self.batch_queue
    return {
        "queue_after": None if queue is None else len(queue),
        "queue_size": self.batch_queue_size,
        "executed": executed,
        "has_outputs": bool(outputs),
        "async_scheduling": self.async_scheduling,
        "scheduler": type(self.scheduler).__name__,
    }


def d_wait(self: Any, args: tuple, kwargs: dict, out: Any) -> dict[str, Any]:
    return {"future": type(args[0]).__name__, "returns": type(out).__name__}


def d_engine_step(self: Any, args: tuple, kwargs: dict, out: Any) -> dict[str, Any]:
    return {"executed": out, "output_queue": self.output_queue.qsize()}


def b_aborts(self: Any, args: tuple, kwargs: dict) -> dict[str, Any]:
    size = self.aborts_queue.qsize()
    return {"aborts_queued": size, "skip": size == 0}


# ---- the scheduler, as the loop sees it ----
def d_schedule(self: Any, args: tuple, kwargs: dict, out: Any) -> dict[str, Any]:
    cached = out.scheduled_cached_reqs
    return {
        "num_scheduled_tokens": dict(out.num_scheduled_tokens),
        "total": out.total_num_scheduled_tokens,
        "new_req_ids": [r.req_id for r in out.scheduled_new_reqs],
        "cached_req_ids": list(cached.req_ids),
        "cached_num_computed_tokens": list(cached.num_computed_tokens),
        "finished_req_ids": sorted(out.finished_req_ids),
        "waiting": len(self.waiting),
        "running": len(self.running),
        "requests": states(self, out.num_scheduled_tokens),
    }


def d_update(self: Any, args: tuple, kwargs: dict, out: Any) -> dict[str, Any]:
    scheduler_output, model_output = args
    rows = [(o.request_id, list(o.new_token_ids), str(o.finish_reason)) for eco in out.values() for o in eco.outputs]
    return {
        "scheduled": dict(scheduler_output.num_scheduled_tokens),
        "req_ids": list(model_output.req_ids),
        "sampled_token_ids": [list(x) for x in model_output.sampled_token_ids],
        "outputs": rows,
        "running": len(self.running),
        "requests": states(self, model_output.req_ids),
    }


def d_finish(self: Any, args: tuple, kwargs: dict, out: Any) -> dict[str, Any]:
    request_ids = args[0] if args else kwargs.get("request_ids")
    status = args[1] if len(args) > 1 else kwargs.get("finished_status")
    ids = [request_ids] if isinstance(request_ids, str) else list(request_ids or [])
    return {"request_ids": ids, "status": str(status), "running": len(self.running), "waiting": len(self.waiting)}


# ---- the output thread: EngineCoreOutputs -> bytes ----
def d_encode(self: Any, args: tuple, kwargs: dict, out: Any) -> dict[str, Any]:
    message = args[0]
    outputs = getattr(message, "outputs", None) or []
    return {
        "message": type(message).__name__,
        "outputs": [(o.request_id, list(o.new_token_ids), str(o.finish_reason)) for o in outputs],
        "frames": len(out),
        "bytes": sum(len(frame) for frame in out),
    }


wrap(MsgpackDecoder, "decode", d_decode)
wrap(EngineCore, "preprocess_add_request", d_preprocess)
wrap(EngineCoreProc, "_process_input_queue", before=b_input_queue)
wrap(EngineCoreProc, "_handle_client_request", d_client_request)
wrap(EngineCore, "add_request", d_core_add)
wrap(EngineCoreProc, "_process_engine_step", d_engine_step)
wrap(EngineCore, "step", d_step, b_step)
wrap(EngineCore, "step_with_batch_queue", d_step, b_step)
wrap(EngineCore, "_wait_for_output", d_wait)
wrap(EngineCore, "_process_aborts_queue", before=b_aborts)
wrap(Scheduler, "schedule", d_schedule)
wrap(Scheduler, "update_from_output", d_update)
wrap(Scheduler, "finish_requests", d_finish)
wrap(MsgpackEncoder, "encode_into", d_encode)

if __name__ == "__main__":
    run_cli()
