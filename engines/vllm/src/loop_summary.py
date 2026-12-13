"""Read an event file of the engine loop probes and print its tables as Markdown.

Uses only the standard library. Run from the repository root:

    python3 engines/vllm/src/loop_summary.py core <dir>/engine_core.jsonl
    python3 engines/vllm/src/loop_summary.py runner <dir>/model_runner.jsonl
    python3 engines/vllm/src/loop_summary.py client <dir>/plain.jsonl

``core`` reads a file of ``probe_engine_core.py``, ``runner`` reads a file of ``probe_model_runner.py``,
and ``client`` reads only the client events (the time to the first text and the gap between chunks).
"""

import argparse
import functools
import itertools
import json
import statistics
from typing import Any

Row = dict[str, Any]


def load(path: str) -> list[Row]:
    """Read the events, give each one a start time, and sort them by it."""
    with open(path) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    for row in rows:
        row.setdefault("t0", row["t"])
    return sorted(rows, key=lambda r: r["t0"])


def dur(row: Row) -> float:
    """The duration of one call in ms."""
    return (row["t"] - row["t0"]) / 1e6


def med(values: list[float]) -> str:
    """The median of a list, or a dash for an empty list."""
    return f"{statistics.median(values):.3f}" if values else "-"


def table(header: list[str], lines: list[list[Any]]) -> None:
    """Print one Markdown table."""
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for line in lines:
        print("| " + " | ".join(str(x) for x in line) + " |")
    print()


def scenarios(rows: list[Row]) -> list[tuple[str, int, int]]:
    """The name, the start, and the end of each scenario that the client ran."""
    starts = [r for r in rows if r["ev"] == "scenario.start"]
    ends = [r for r in rows if r["ev"] == "scenario.end"]
    return [(s["scenario"], s["t"], e["t"] + 500_000_000) for s, e in zip(starts, ends, strict=True)]


def short(req_id: str) -> str:
    """The tag of a request id: `chatcmpl-probe-a-1234abcd` gives `a`."""
    parts = req_id.split("-")
    return parts[2] if len(parts) > 3 and parts[1] == "probe" else req_id


def tagged(tokens: dict[str, int]) -> str:
    """A token count per request, by tag."""
    return ", ".join(f"{short(k)}: {v}" for k, v in tokens.items()) or "none"


def first_send(rows: list[Row], tag: str) -> int:
    """The time when the client sent the request with this tag."""
    return next(r["t"] for r in rows if r["ev"] == "client.send" and r.get("tag") == tag)


def first_named(events: list[Row], name: str) -> Row | None:
    """The first event with this name, or None."""
    return next((r for r in events if r["ev"] == name), None)


def steps_of(rows: list[Row], begin: int, end: int) -> list[Row]:
    """One record per call of the step function, with the scheduler calls and the wait inside it."""
    core = [r for r in rows if r["proc"] == "EngineCore" and begin <= r["t0"] <= end]
    # The stop of the server sends WAKEUP, and the loop then makes one more call. It is not a call of a request.
    wake = next((r["t0"] for r in core if r.get("type") == "WAKEUP"), end)
    core = [r for r in core if r["t0"] < wake]
    calls = [r for r in core if r["ev"] in ("EngineCore.step_with_batch_queue", "EngineCore.step")]
    out = []
    for call in calls:
        inside = [r for r in core if call["t0"] <= r["t0"] and r["t"] <= call["t"] and r is not call]
        get = functools.partial(first_named, inside)
        out.append(
            {
                "call": call,
                "schedule": get("Scheduler.schedule"),
                "wait": get("EngineCore._wait_for_output"),
                "update": get("Scheduler.update_from_output"),
                "aborts": get("EngineCore._process_aborts_queue"),
            }
        )
    return out


def step_line(i: int, step: Row, zero: int) -> list[Any]:
    """One line of the step table."""
    call, schedule, wait, update = step["call"], step["schedule"], step["wait"], step["update"]
    sampled = "-"
    if update is not None:
        pairs = zip(update["req_ids"], update["sampled_token_ids"], strict=True)
        sampled = ", ".join(f"{short(r)}: {ids}" for r, ids in pairs) or "none"
    return [
        i,
        f"{(call['t0'] - zero) / 1e6:.3f}",
        f"{dur(call):.3f}",
        "-" if call["queue_before"] is None else f"{call['queue_before']} to {call['queue_after']}",
        "-" if schedule is None else tagged(schedule["num_scheduled_tokens"]),
        "-" if wait is None else f"{dur(wait):.3f}",
        sampled,
        "-" if update is None else sum(len(o[1]) for o in update["outputs"]),
    ]


STEP_HEADER = ["Call", "Start ms", "Duration ms", "Batch queue", "Scheduled tokens", "Wait ms", "Sampled", "Tokens out"]


def core_single(rows: list[Row], begin: int, end: int) -> None:
    """The request of the notes, alone: the way in, the steps, the way out."""
    zero = first_send(rows, "probe-single")
    core = [r for r in rows if r["proc"] == "EngineCore" and zero <= r["t"] <= end]
    pre = next(r for r in core if r["ev"] == "EngineCore.preprocess_add_request")
    decode = next(r for r in core if r["ev"] == "MsgpackDecoder.decode" and r["t"] <= pre["t0"])
    idle = next(r for r in core if r["ev"] == "EngineCoreProc._process_input_queue" and r["t"] >= pre["t"])
    handle = next(r for r in core if r["ev"] == "EngineCoreProc._handle_client_request")
    add = next(r for r in core if r["ev"] == "EngineCore.add_request")
    print("### single: the way in\n")
    at = lambda r: f"{(r['t0'] - zero) / 1e6:.3f}"
    table(
        ["ms", "Thread", "Call", "Value"],
        [
            [at(decode), decode["thread"], "MsgpackDecoder.decode", f"{decode['bytes']} bytes, {decode['returns']}"],
            [
                at(pre),
                pre["thread"],
                "preprocess_add_request",
                (
                    f"{pre['message']} with {pre['message_fields']} fields, ids {pre['message_ids_type']} of "
                    f"{pre['message_prompt_tokens']} tokens. Returns {pre['returns']} with {pre['request_attributes']} "
                    f"attributes, ids {pre['request_ids_type']}, status {pre['status']}, num_computed_tokens "
                    f"{pre['num_computed_tokens']}, max_tokens {pre['max_tokens']}, block_hashes {pre['block_hashes']}"
                ),
            ],
            [
                f"{(idle['t'] - zero) / 1e6:.3f}",
                idle["thread"],
                "_process_input_queue returns",
                f"it waited {dur(idle):.1f} ms, has_work at its start: {idle['has_work']}",
            ],
            [at(handle), handle["thread"], "_handle_client_request", handle["type"]],
            [at(add), add["thread"], "add_request", f"waiting {add['waiting']}, running {add['running']}"],
        ],
    )
    print(
        f"Request id in EngineCore: `{pre['request_id']}`. Duration of `preprocess_add_request`: {dur(pre):.3f} ms.\n"
    )

    steps = steps_of(rows, zero, end)
    print("### single: the calls of the step function\n")
    shown = [*range(6), *range(len(steps) - 4, len(steps))]
    table(STEP_HEADER, [step_line(i + 1, steps[i], zero) for i in shown])
    decode_steps = [s for s in steps if s["schedule"] and s["schedule"]["total"] == 1 and s["wait"]]
    starts = [s["call"]["t0"] for s in decode_steps]
    table(
        ["Quantity", "Value"],
        [
            ["calls of the step function", len(steps)],
            ["calls of `schedule`", sum(s["schedule"] is not None for s in steps)],
            ["calls of `_wait_for_output`", sum(s["wait"] is not None for s in steps)],
            ["decode steps (1 token scheduled, then a wait)", len(decode_steps)],
            ["one decode call, median ms", med([dur(s["call"]) for s in decode_steps])],
            [
                "from one decode call to the next, median ms",
                med([(b - a) / 1e6 for a, b in itertools.pairwise(starts)]),
            ],
            ["`schedule` in a decode call, median ms", med([dur(s["schedule"]) for s in decode_steps])],
            [
                "from the end of `schedule` to the start of the wait, median ms",
                med([(s["wait"]["t0"] - s["schedule"]["t"]) / 1e6 for s in decode_steps]),
            ],
            ["`_wait_for_output` in a decode call, median ms", med([dur(s["wait"]) for s in decode_steps])],
            ["`update_from_output` in a decode call, median ms", med([dur(s["update"]) for s in decode_steps])],
        ],
    )

    print("### single: the counters of the request\n")
    lines = []
    for i, step in enumerate(steps[:4]):
        for name in ("schedule", "update"):
            event = step[name]
            if event is None:
                continue
            state = next(iter(event["requests"].values()), None)
            if state is None:
                continue
            lines.append(
                [
                    i + 1,
                    name,
                    state["status"],
                    state["num_tokens"],
                    state["num_computed_tokens"],
                    state["num_output_placeholders"],
                    state["num_output_tokens"],
                ]
            )
    table(
        [
            "Call",
            "After",
            "status",
            "num_tokens",
            "num_computed_tokens",
            "num_output_placeholders",
            "num_output_tokens",
        ],
        lines,
    )

    sent = [r for r in core if r["ev"] == "MsgpackEncoder.encode_into" and r["outputs"]]
    sizes = [r["bytes"] for r in sent]
    print("### single: the way out\n")
    table(
        ["Quantity", "Value"],
        [
            ["messages with an output of the request", len(sent)],
            ["thread of the encoder", sent[0]["thread"]],
            ["bytes of the first message", sizes[0]],
            ["bytes of a later message, median", med([float(x) for x in sizes[1:]])],
            [
                "tokens sampled (all `update_from_output` calls)",
                sum(len(s["update"]["req_ids"]) for s in steps if s["update"]),
            ],
            ["tokens sent to the frontend", sum(len(o[1]) for r in sent for o in r["outputs"])],
        ],
    )


def core_two(rows: list[Row], begin: int, end: int) -> None:
    """Two requests: B starts while A decodes."""
    zero = first_send(rows, "probe-a")
    send_b = first_send(rows, "probe-b")
    core = [r for r in rows if r["proc"] == "EngineCore" and zero <= r["t0"] <= end]
    adds = [r for r in core if r["ev"] == "EngineCore.add_request"]
    steps = steps_of(rows, zero, end)
    print("### two: the batch of each step\n")
    print(f"The client sent B {(send_b - zero) / 1e6:.3f} ms after A.")
    for add in adds:
        tag = short(add["request_id"])
        print(
            f"`add_request` of {tag}: {(add['t0'] - zero) / 1e6:.3f} ms, waiting {add['waiting']}, running {add['running']}."
        )
    print()
    groups: list[dict[str, Any]] = []
    for i, step in enumerate(steps):
        schedule = step["schedule"]
        if schedule is None:
            continue
        key = tagged(schedule["num_scheduled_tokens"])
        if groups and groups[-1]["key"] == key:
            groups[-1]["last"] = i + 1
            groups[-1]["durs"].append(dur(step["call"]))
            groups[-1]["waits"].append(dur(step["wait"]) if step["wait"] else 0.0)
        else:
            groups.append(
                {
                    "key": key,
                    "first": i + 1,
                    "last": i + 1,
                    "start": (step["call"]["t0"] - zero) / 1e6,
                    "durs": [dur(step["call"])],
                    "waits": [dur(step["wait"]) if step["wait"] else 0.0],
                    "new": [short(x) for x in schedule["new_req_ids"]],
                    "finished": [short(x) for x in schedule["finished_req_ids"]],
                }
            )
    table(
        ["Calls", "Start ms", "Scheduled tokens", "New", "Finished", "Call ms, median", "Wait ms, median"],
        [
            [
                f"{g['first']} to {g['last']}" if g["last"] > g["first"] else g["first"],
                f"{g['start']:.3f}",
                g["key"],
                ", ".join(g["new"]) or "-",
                ", ".join(g["finished"]) or "-",
                med(g["durs"]),
                med(g["waits"]),
            ]
            for g in groups
        ],
    )
    for tag in ("probe-a", "probe-b"):
        chunks = [r for r in rows if r["ev"] == "client.chunk" and r.get("tag") == tag and r.get("delta")]
        usage = next(
            (r["usage"] for r in rows if r["ev"] == "client.chunk" and r.get("tag") == tag and r.get("usage")), None
        )
        gaps = [(b["t"] - a["t"]) / 1e6 for a, b in itertools.pairwise(chunks)]
        send = first_send(rows, tag)
        print(
            f"Client, {tag}: first text after {(chunks[0]['t'] - send) / 1e6:.3f} ms, {len(chunks)} text chunks, "
            f"median gap {med(gaps)} ms, usage {usage}."
        )
    print()


def core_abort(rows: list[Row], begin: int, end: int) -> None:
    """The client closes the stream after 5 text chunks."""
    zero = first_send(rows, "probe-abort")
    stop = first_send(rows, "probe-after")
    close = next(r for r in rows if r["ev"] == "client.close")
    core = [r for r in rows if r["proc"] == "EngineCore" and zero <= r["t0"] <= stop]
    steps = steps_of(rows, zero, stop)
    events = []
    for r in core:
        name = r["ev"].split(".")[-1]
        if r["ev"] == "MsgpackDecoder.decode" and r["returns"] != "EngineCoreRequest":
            events.append((r["t0"], r["thread"], "decode", f"{r['bytes']} bytes"))
        elif r["ev"] == "EngineCoreProc._handle_client_request" and r["type"] == "ABORT":
            events.append(
                (r["t0"], r["thread"], "_handle_client_request", f"ABORT {[short(x) for x in r['request_ids']]}")
            )
        elif r["ev"] == "EngineCore._process_aborts_queue":
            events.append((r["t0"], r["thread"], name, f"{r['aborts_queued']} entry in aborts_queue"))
        elif r["ev"] == "Scheduler.finish_requests":
            status = r["status"]
            events.append(
                (r["t0"], r["thread"], name, f"{[short(x) for x in r['request_ids']]} {status}, running {r['running']}")
            )
    events.append(
        (close["t"], "client", "the client closes the connection", f"after {close['text_chunks']} text chunks")
    )
    print("### abort: the events\n")
    table(
        ["ms", "Thread", "Event", "Value"],
        [[f"{(t - zero) / 1e6:.3f}", th, ev, val] for t, th, ev, val in sorted(events)],
    )
    print("### abort: the last calls of the step function\n")
    table(STEP_HEADER, [step_line(i + 1, steps[i], zero) for i in range(max(0, len(steps) - 6), len(steps))])
    sampled = sum(len(s["update"]["req_ids"]) for s in steps if s["update"])
    sent = [r for r in core if r["ev"] == "MsgpackEncoder.encode_into" and r["outputs"]]
    table(
        ["Quantity", "Value"],
        [
            ["calls of the step function", len(steps)],
            ["tokens sampled", sampled],
            ["tokens sent to the frontend", sum(len(o[1]) for r in sent for o in r["outputs"])],
            ["finish reasons sent", sorted({o[2] for r in sent for o in r["outputs"]})],
        ],
    )


def core(rows: list[Row]) -> None:
    """The tables of a file of probe_engine_core.py."""
    for name, begin, end in scenarios(rows):
        {"single": core_single, "two": core_two, "abort": core_abort}[name](rows, begin, end)


def client(rows: list[Row]) -> None:
    """The time to the first text and the gap between text chunks, for each request with the tag probe-single."""
    sends = [r for r in rows if r["ev"] == "client.send" and r.get("tag") == "probe-single"]
    lines = []
    for i, send in enumerate(sends):
        end = sends[i + 1]["t"] if i + 1 < len(sends) else float("inf")
        chunks = [
            r
            for r in rows
            if r["ev"] == "client.chunk"
            and r.get("tag") == "probe-single"
            and send["t"] <= r["t"] < end
            and r.get("delta")
        ]
        gaps = [(b["t"] - a["t"]) / 1e6 for a, b in itertools.pairwise(chunks)]
        lines.append(
            [
                i + 1,
                f"{(chunks[0]['t'] - send['t']) / 1e6:.3f}",
                len(chunks),
                f"{statistics.mean(gaps):.3f}",
                med(gaps),
                f"{(chunks[-1]['t'] - chunks[0]['t']) / 1e6:.3f}",
            ]
        )
    table(["Request", "First text ms", "Text chunks", "Gap ms, mean", "Gap ms, median", "First to last text ms"], lines)


def runner_startup(rows: list[Row]) -> None:
    """The sizes that the model runner fixed at startup."""
    start = next(r for r in rows if r["ev"] == "GPUModelRunner.startup")
    skip = {"ev", "pid", "proc", "thread", "t", "t0", "full_graphs", "candidate_keys"}
    print("### startup\n")
    table(["Name", "Value"], [[k, v] for k, v in start.items() if k not in skip])
    graphs = start["full_graphs"]
    print(f"Graphs as (num_tokens, num_reqs, uniform_token_count): {len(graphs)} in total.")
    print(f"First 6: {graphs[:6]}. Last 3: {graphs[-3:]}.")
    print(
        f"Token counts with a candidate graph: {len(start['candidate_keys'])}, from {start['candidate_keys'][:8]} to {start['candidate_keys'][-1]}.\n"
    )


def runner_steps(rows: list[Row], begin: int, end: int) -> list[Row]:
    """One record per live call of execute_model, with the events until the next one."""
    live = [r for r in rows if r["proc"] == "EngineCore" and begin <= r["t0"] <= end]
    calls = [r for r in live if r["ev"] == "GPUModelRunner.execute_model"]
    out = []
    for i, call in enumerate(calls):
        stop = calls[i + 1]["t0"] if i + 1 < len(calls) else end
        inside = [r for r in live if call["t0"] <= r["t0"] < stop and r is not call]
        out.append({"call": call, **{r["ev"].split(".")[-1]: r for r in reversed(inside)}})
    return out


def runner_stage_values(step: Row) -> list[list[Any]]:
    """The value of each stage of one step, in the order of the code."""
    lines: list[list[Any]] = []
    add, update, gather = step.get("add_requests"), step.get("update_requests"), step.get("gather_batch_req_state")
    dispatch, inputs, attn = step.get("dispatch_cg"), step.get("prepare_inputs"), step.get("prepare_attn")
    sample, sampler, post = step.get("sample"), step.get("__call__"), step.get("postprocess_sampled")
    if add:
        new = [(short(n["req_id"]), n["req_index"], n["prompt_len"], n["block_ids"]) for n in add["new"]]
        lines.append(
            ["add_requests", f"(tag, row, prompt_len, block_ids): {new}. Free rows left: {add['free_indices']}"]
        )
    if update:
        lines.append(
            [
                "update_requests",
                f"num_computed_tokens {update['num_computed_tokens']}, new blocks {update['new_block_ids']}",
            ]
        )
    if gather:
        lines.append(
            [
                "gather_batch_req_state",
                (
                    f"order {[short(r) for r in gather['req_ids']]}, tokens {gather['num_scheduled_tokens']}, idx_mapping "
                    f"{gather['idx_mapping']}, is_prefilling {gather['is_prefilling']}, uniform_token_count "
                    f"{gather['uniform_token_count']}"
                ),
            ]
        )
    if dispatch:
        lines.append(
            [
                "dispatch_cg_and_sync_dp",
                (
                    f"in: {dispatch['num_reqs']} requests, {dispatch['num_tokens']} tokens, uniform {dispatch['uniform_token_count']}. "
                    f"Out: {dispatch['cg_mode']}, num_tokens {dispatch['desc_num_tokens']}, num_reqs {dispatch['desc_num_reqs']}"
                ),
            ]
        )
    if inputs:
        ids = inputs["input_ids"]
        ids_text = ids if ids is None or len(ids) <= 8 else f"{ids[:4]} … {ids[-3:]}"
        pos = inputs["positions"]
        pos_text = pos if pos is None or len(pos) <= 8 else f"{pos[:3]} … {pos[-2:]}"
        lines.append(
            [
                "prepare_inputs",
                (
                    f"num_tokens {inputs['num_tokens']} padded to {inputs['num_tokens_after_padding']}, num_reqs "
                    f"{inputs['num_reqs']} padded to {inputs['num_reqs_after_padding']}, query_start_loc "
                    f"{inputs['query_start_loc_np']}, input_ids {ids_text}, positions {pos_text}, seq_lens "
                    f"{inputs['seq_lens']}, logits_indices {inputs['logits_indices']}"
                ),
            ]
        )
    if attn:
        slots = attn["slot_mapping_values"]
        slot_text = None if slots is None else [row if len(row) <= 4 else f"{row[:2]} … {row[-1:]}" for row in slots]
        lines.append(
            [
                "prepare_attn",
                (
                    f"{len(attn['block_tables'])} block tables of {attn['block_tables'][0][0]}, first columns "
                    f"{attn['block_table_heads']}, slot_mappings {attn['slot_mappings'][0]}: {slot_text}"
                ),
            ]
        )
    branch = "run_fullgraph" if "run_fullgraph" in step else "run_pw_graph" if "run_pw_graph" in step else "eager"
    lines.append(["forward", f"{branch}, hidden states {step['call']['hidden_states']}"])
    if sampler:
        lines.append(
            [
                "Sampler.__call__",
                (
                    f"logits {sampler['logits']}, top 3 ids {sampler.get('top3_ids')}, top 3 logits "
                    f"{sampler.get('top3_logits')}, temperature {sampler.get('temperature')}"
                ),
            ]
        )
    if sample:
        lines.append(
            [
                "sample",
                f"hidden states {sample['hidden_states']}, sampled {sample['sampled_token_ids']} {sample['sampled_shape'][0]}",
            ]
        )
    if post:
        lines.append(["postprocess_sampled", f"before {post['before']}, after {post['after']}"])
    out = step.get("get_output")
    if out:
        lines.append(
            ["AsyncOutput.get_output", f"sampled_token_ids {out['sampled_token_ids']}, thread {out['thread']}"]
        )
    return lines


def runner(rows: list[Row]) -> None:
    """The tables of a file of probe_model_runner.py."""
    runner_startup(rows)
    names = (
        "execute_model",
        "prepare_inputs",
        "prepare_attn",
        "run_pw_graph",
        "run_fullgraph",
        "sample_tokens",
        "sample",
        "postprocess_sampled",
        "get_output",
    )
    for name, _begin, end in scenarios(rows):
        tag = {"single": "probe-single", "two": "probe-a", "seed": "probe-seed7a"}[name]
        zero = first_send(rows, tag)
        steps = runner_steps(rows, zero, end)
        if name == "single":
            for i in (0, 1, 2):
                print(f"### single: step {i + 1}, the value of each stage\n")
                table(["Stage", "Value"], runner_stage_values(steps[i]))
            print("### single: the time of each stage (ms)\n")
            first, decode = steps[0], [s for s in steps[1:] if "run_fullgraph" in s or "run_pw_graph" in s]
            table(
                ["Stage", "First step", "Decode step, median"],
                [
                    [
                        n,
                        f"{dur(first[n] if n != 'execute_model' else first['call']):.3f}"
                        if (n in first or n == "execute_model")
                        else "-",
                        med(
                            [
                                dur(s[n] if n != "execute_model" else s["call"])
                                for s in decode
                                if n in s or n == "execute_model"
                            ]
                        ),
                    ]
                    for n in names
                ],
            )
            modes = [s["dispatch_cg"]["cg_mode"] for s in steps if "dispatch_cg" in s]
            print(
                f"Graph mode of each step: first {modes[0]}, then {sorted(set(modes[1:]))} for {len(modes) - 1} steps. Steps with a forward pass: {len(modes)}.\n"
            )
        elif name == "two":
            print("### two: the batch of each step\n")
            groups: list[dict[str, Any]] = []
            for i, step in enumerate(steps):
                gather, dispatch, inputs = (
                    step.get("gather_batch_req_state"),
                    step.get("dispatch_cg"),
                    step.get("prepare_inputs"),
                )
                if not (gather and dispatch and inputs):
                    continue
                key = (
                    str([short(r) for r in gather["req_ids"]]),
                    str(gather["num_scheduled_tokens"]),
                    str(gather["idx_mapping"]),
                    str(inputs["query_start_loc_np"]),
                    f"{inputs['num_tokens']} to {inputs['num_tokens_after_padding']}",
                    f"{inputs['num_reqs']} to {inputs['num_reqs_after_padding']}",
                    dispatch["cg_mode"],
                    str(inputs["logits_indices"]),
                )
                if groups and groups[-1]["key"] == key:
                    groups[-1]["last"] = i + 1
                else:
                    groups.append({"key": key, "first": i + 1, "last": i + 1})
            table(
                [
                    "Steps",
                    "Order",
                    "Tokens",
                    "idx_mapping",
                    "query_start_loc",
                    "Tokens padded",
                    "Requests padded",
                    "Graph",
                    "logits_indices",
                ],
                [[f"{g['first']} to {g['last']}" if g["last"] > g["first"] else g["first"], *g["key"]] for g in groups],
            )
            finish = [
                (short(x), s["finish_requests"]["free_indices"])
                for s in steps
                if "finish_requests" in s
                for x in s["finish_requests"]["finished"]
            ]
            print(f"Finished requests as (tag, free rows after): {finish}.\n")
        else:
            print("### seed: three sampled requests\n")
            lines = []
            for seed_tag in ("probe-seed7a", "probe-seed7b", "probe-seed8"):
                reply = next(r for r in rows if r["ev"] == "client.reply" and r.get("tag") == seed_tag)
                mine = [s for s in steps if seed_tag in str(s["call"]["scheduled"])]
                tokens = [s["get_output"]["sampled_token_ids"][0][0] for s in mine if "get_output" in s]
                sampler = next(s["__call__"] for s in mine if "__call__" in s)
                lines.append(
                    [
                        seed_tag,
                        sampler.get("temperature"),
                        sampler.get("top3_ids"),
                        tokens[:8],
                        reply["text"][:60].replace("\n", " "),
                    ]
                )
            table(
                ["Request", "Temperature", "Top 3 ids of step 1", "First 8 sampled tokens", "Text (60 characters)"],
                lines,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Print the tables of one event file of the engine loop probes.")
    parser.add_argument("kind", choices=["core", "runner", "client"])
    parser.add_argument("path")
    args = parser.parse_args()
    {"core": core, "runner": runner, "client": client}[args.kind](load(args.path))
