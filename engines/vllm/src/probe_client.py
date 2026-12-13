"""Send one warm-up chat request, then the marked request as a stream, and log the time of each chunk.

Uses only the standard library. Run from the repository root while the server of probe_trace.py is up:

    PROBE_OUT=<dir>/trace.jsonl python3 engines/vllm/src/probe_client.py
"""

import http.client
import json
import os
import time

OUT = os.environ.get("PROBE_OUT", "trace.jsonl")
QUESTION = "In one sentence, what is a KV cache in LLM inference?"


def emit(ev: str, **fields) -> None:
    """Append one event line to the trace file."""
    with open(OUT, "a") as f:
        f.write(
            json.dumps(
                {"ev": ev, "pid": os.getpid(), "proc": "client", "thread": "MainThread", "t": time.time_ns(), **fields}
            )
            + "\n"
        )


def chat(question: str, stream: bool, mark: str | None) -> str:
    """Send one chat request with max_tokens 64 and temperature 0. Return the reply text."""
    body = json.dumps(
        {
            "model": "Qwen/Qwen3.5-2B",
            "messages": [{"role": "user", "content": question}],
            "max_tokens": 64,
            "temperature": 0,
            "stream": stream,
            "stream_options": {"include_usage": True} if stream else None,
        }
    )
    headers = {"Content-Type": "application/json"}
    if mark:
        headers["X-Request-Id"] = mark
    conn = http.client.HTTPConnection("127.0.0.1", 8000)
    tag = mark or "warmup"
    emit("client.send", tag=tag, bytes=len(body))
    conn.request("POST", "/v1/chat/completions", body, headers)
    resp = conn.getresponse()
    emit("client.headers", tag=tag, status=resp.status)
    if not stream:
        data = json.loads(resp.read())
        emit("client.reply", tag=tag, usage=data.get("usage"))
        return data["choices"][0]["message"]["content"]
    text = ""
    i = 0
    for raw in resp:
        line = raw.decode().strip()
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            emit("client.done", tag=tag, chunks=i)
            break
        chunk = json.loads(payload)
        delta = chunk["choices"][0]["delta"].get("content") if chunk["choices"] else None
        emit(
            "client.chunk",
            tag=tag,
            i=i,
            delta=delta,
            usage=chunk.get("usage"),
            finish=chunk["choices"][0].get("finish_reason") if chunk["choices"] else None,
        )
        text += delta or ""
        i += 1
    return text


if __name__ == "__main__":
    print("warm-up:", chat("Name one planet of the solar system.", stream=False, mark=None))
    time.sleep(1.0)
    print("warm-up 2:", chat("Why is the sky blue? Answer in one sentence.", stream=True, mark=None))
    time.sleep(1.0)
    print("traced:", chat(QUESTION, stream=True, mark="probe-trace"))
