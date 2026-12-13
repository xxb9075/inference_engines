"""Shared parts of the probes that wrap vLLM from outside: one event file, one wrap function, one CLI start.

A probe imports this module, wraps methods of vLLM classes at module level, and then calls `run_cli`.
The wraps are at module level, so the EngineCore process gets them too (fork copies them, and spawn
runs the probe again as ``__mp_main__``). Each wrap appends one JSON line to ``$PROBE_OUT``. No vLLM
code changes. This module is not a script.
"""

import functools
import json
import multiprocessing
import os
import sys
import threading
import time
from collections.abc import Callable
from typing import Any

OUT = os.environ.get("PROBE_OUT", "probe.jsonl")
_fd: int | None = None

Describe = Callable[..., dict[str, Any]]


def emit(ev: str, **fields: Any) -> None:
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


def safe(describe: Describe | None, *args: Any) -> dict[str, Any]:
    """Run a describe function. A probe error must not break the server."""
    if describe is None:
        return {}
    try:
        return describe(*args)
    except Exception as e:  # noqa: BLE001
        return {"probe_error": repr(e)}


def wrap(cls: type, name: str, after: Describe | None = None, before: Describe | None = None) -> None:
    """Replace ``cls.name`` by a wrap that logs one event per call.

    The event has the start time ``t0``, the end time ``t``, the fields of ``before(self, args, kwargs)``
    from the state before the call, and the fields of ``after(self, args, kwargs, out)`` from the state
    after it. A describe function that returns ``{"skip": True}`` drops the event.
    """
    original = getattr(cls, name)
    label = f"{cls.__name__}.{name}"

    @functools.wraps(original)
    def call(self: Any, *args: Any, **kwargs: Any) -> Any:
        pre = safe(before, self, args, kwargs)
        t0 = time.time_ns()
        out = original(self, *args, **kwargs)
        t1 = time.time_ns()
        post = safe(after, self, args, kwargs, out)
        if not (pre.get("skip") or post.get("skip")):
            emit(label, t0=t0, t=t1, **pre, **post)
        return out

    setattr(cls, name, call)


def run_cli() -> None:
    """Start the normal vLLM CLI with the arguments of this process."""
    from vllm.entrypoints.cli.main import main

    sys.argv[0] = "vllm"
    emit("probe_main", argv=sys.argv)
    main()
