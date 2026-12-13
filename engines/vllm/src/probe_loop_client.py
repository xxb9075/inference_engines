"""Send the requests of one scenario to a running vLLM server, and log the time of each chunk.

Each scenario shows one behavior of the engine loop or of the model runner. The script uses only the
standard library, and it appends its events to ``$PROBE_OUT``, the file of the server probe. Run from
the repository root while the server of ``probe_engine_core.py`` or ``probe_model_runner.py`` is up:

    PROBE_OUT=<dir>/engine_core.jsonl python3 engines/vllm/src/probe_loop_client.py single

Scenarios: ``single`` (two warm-up requests, then the request of the notes), ``two`` (a second request
starts while the first one decodes), ``abort`` (the client closes the stream after 5 text chunks),
``seed`` (three sampled requests: seed 7 two times, then seed 8).
"""

import argparse
import http.client
import json
import os
import threading
import time
from typing import Any

OUT = os.environ.get("PROBE_OUT", "probe.jsonl")
PORT = int(os.environ.get("PROBE_PORT", "8000"))
QUESTION = "In one sentence, what is a KV cache in LLM inference?"
SECOND = "List three reasons why an inference server puts several requests into one batch."
_lock = threading.Lock()


def emit(ev: str, **fields: Any) -> None:
    """Append one event line to the event file."""
    row = {"ev": ev, "pid": os.getpid(), "proc": "client", "thread": threading.current_thread().name}
    with _lock, open(OUT, "a") as f:
        f.write(json.dumps({**row, "t": time.time_ns(), **fields}) + "\n")


def chat(question: str, tag: str, stream: bool = True, stop_after: int | None = None, **params: Any) -> str:
    """Send one chat request with the header ``X-Request-Id: <tag>``. Return the reply text.

    With ``stop_after`` the function closes the connection after that many text chunks.
    """
    body: dict[str, Any] = {
        "model": "Qwen/Qwen3.5-2B",
        "messages": [{"role": "user", "content": question}],
        "max_tokens": 64,
        "temperature": 0,
        "stream": stream,
        **params,
    }
    if stream:
        body["stream_options"] = {"include_usage": True}
    payload = json.dumps(body)
    conn = http.client.HTTPConnection("127.0.0.1", PORT)
    emit("client.send", tag=tag, bytes=len(payload))
    conn.request("POST", "/v1/chat/completions", payload, {"Content-Type": "application/json", "X-Request-Id": tag})
    resp = conn.getresponse()
    emit("client.headers", tag=tag, status=resp.status)
    if not stream:
        data = json.loads(resp.read())
        text = data["choices"][0]["message"]["content"]
        emit("client.reply", tag=tag, usage=data.get("usage"), text=text)
        return text
    text = ""
    i = 0
    text_chunks = 0
    for raw in resp:
        line = raw.decode().strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            emit("client.done", tag=tag, chunks=i)
            break
        chunk = json.loads(data)
        choice = chunk["choices"][0] if chunk["choices"] else {}
        delta = choice.get("delta", {}).get("content")
        emit("client.chunk", tag=tag, i=i, delta=delta, usage=chunk.get("usage"), finish=choice.get("finish_reason"))
        text += delta or ""
        i += 1
        text_chunks += bool(delta)
        if stop_after is not None and text_chunks >= stop_after:
            conn.close()
            emit("client.close", tag=tag, chunks=i, text_chunks=text_chunks)
            break
    return text


def warm_up() -> None:
    """Send two requests that the notes do not use, so that the first step of the marked request is warm."""
    chat("Name one planet of the solar system.", "warmup-1", stream=False)
    time.sleep(1.0)
    chat("Why is the sky blue? Answer in one sentence.", "warmup-2")
    time.sleep(1.0)


def single() -> None:
    """The request of the notes, alone on the server."""
    print("single:", chat(QUESTION, "probe-single"))


def two(delay_s: float) -> None:
    """Request A, then request B after ``delay_s`` seconds, while A decodes."""
    replies: dict[str, str] = {}
    a = threading.Thread(target=lambda: replies.update(a=chat(QUESTION, "probe-a")), name="client-a")
    b = threading.Thread(target=lambda: replies.update(b=chat(SECOND, "probe-b")), name="client-b")
    a.start()
    time.sleep(delay_s)
    b.start()
    a.join()
    b.join()
    print("two, a:", replies["a"])
    print("two, b:", replies["b"])


def abort() -> None:
    """The client closes the stream after 5 text chunks."""
    print("abort:", chat(QUESTION, "probe-abort", stop_after=5))
    time.sleep(1.0)
    print("after:", chat("Name one planet of the solar system.", "probe-after", stream=False))


def seed() -> None:
    """Three sampled requests: the same seed two times, then another seed."""
    for tag, value in (("probe-seed7a", 7), ("probe-seed7b", 7), ("probe-seed8", 8)):
        print(f"{tag}:", chat(QUESTION, tag, stream=False, temperature=0.8, seed=value, max_tokens=24))
        time.sleep(0.5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Send the requests of one scenario to a running vLLM server.")
    parser.add_argument("scenario", choices=["single", "two", "abort", "seed"])
    parser.add_argument(
        "--delay-ms", type=float, default=60.0, help="the start of request B after request A, for `two`"
    )
    parser.add_argument("--no-warm-up", action="store_true", help="send no warm-up request first")
    args = parser.parse_args()
    emit("scenario.start", scenario=args.scenario)
    if not args.no_warm_up:
        warm_up()
    {"single": single, "abort": abort, "seed": seed, "two": lambda: two(args.delay_ms / 1000)}[args.scenario]()
    emit("scenario.end", scenario=args.scenario)
