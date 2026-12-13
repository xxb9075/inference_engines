# vLLM EngineCore - How one message becomes a `Request`, and how the busy loop moves it one step at a time

**Last Updated**: 2026-12-13
**Commit**: `vllm` at `4cc0dd4cb9` (`v0.35.0`)

`EngineCore` is the process that owns the scheduler and the GPU worker. The API server sends it one message per request, and it sends back one message per step with the new tokens. Between the two sockets there is one loop on one thread. Each turn of the loop asks the scheduler which requests run and starts one forward pass for all of them. It then gives the sampled tokens back to the scheduler. This loop is the reason why many requests share one GPU. A request never owns the model. It only takes part in steps.

This note follows the chat request of the [architecture note](architecture.md). The question is "In one sentence, what is a KV cache in LLM inference?", and the model is `Qwen/Qwen3.5-2B`, with `max_tokens` 64 and `temperature` 0. The prompt has 26 tokens and the reply has 43. The note explains two things: how the message becomes a `Request` object, and what one turn of the loop does with it. What happens inside the forward pass is in [model_runner.md](model_runner.md). How the scheduler selects requests and blocks is a later study. Paths of vLLM code start at `engines/vllm/vllm/`.

## Architecture

`EngineCore` is the third box of the request path in [architecture.md](architecture.md) (Core Modules, EngineCore). It has three threads and three queues. The two IO threads only move messages between a socket and a queue. The main thread is the only one that touches the scheduler and the model.

```mermaid
flowchart LR
    IS([input socket]) --> T2
    subgraph EC[EngineCore process]
        T2["Thread-2<br/>process_input_sockets<br/>decode, preprocess_add_request"]
        T2 -->|"(ADD, Request)"| IQ[(input_queue)]
        T2 -->|abort ids| AQ[(aborts_queue)]
        subgraph MT[MainThread: run_busy_loop]
            PIQ[_process_input_queue] --> PES["_process_engine_step<br/>step_fn()"]
            PES --> PIQ
        end
        IQ --> PIQ
        AQ --> PES
        PES -->|EngineCoreOutputs| OQ[(output_queue)]
        OQ --> T3["Thread-3<br/>process_output_sockets<br/>encode"]
    end
    T3 --> OS([output socket])
    PES <--> SCH[Scheduler]
    PES <--> MR[Executor and model runner]
```

| Side | Object | In the run |
|---|---|---|
| input | `EngineCoreRequest`, a msgpack message with the token ids and the sampling parameters | 489 bytes for 26 prompt tokens |
| inside | `Request`, the object that the scheduler changes at each step | 52 attributes, status `WAITING` at first |
| output | `EngineCoreOutputs`, a msgpack message with the new token ids of each request of one step | 835 bytes for the first token, then 646 bytes |

The module is separate from the API server for one reason: the loop must never wait for HTTP or for the tokenizer. It is separate from the scheduler and from the model runner because it only joins them. It has no policy of its own.

## Structure

```
engines/vllm/vllm/vllm/v1/
├── engine/
│   ├── core.py              # EngineCore (:132): the step functions. EngineCoreProc (:1372): sockets, threads, busy loop
│   └── __init__.py          # EngineCoreRequest (:186), EngineCoreOutput (:286), EngineCoreOutputs (:354), EngineCoreRequestType (:388)
├── request.py               # Request (:63) and RequestStatus (:427)
├── core/sched/
│   ├── scheduler.py         # add_request (:3203), schedule (:735), update_from_output (:2397), finish_requests (:3242)
│   └── async_scheduler.py   # AsyncScheduler (:10): counts a token before the GPU returns it
├── executor/
│   └── uniproc_executor.py  # UniProcExecutor (:51): calls the worker in the same thread. AsyncOutputFuture (:32)
└── worker/gpu/async_utils.py # AsyncOutput (:117): the result of one step that is still on the GPU

engines/vllm/src/
├── probe_lib.py             # the helpers of the probes: one JSON line per call of a wrapped method
├── probe_engine_core.py     # starts the server with wraps around 14 methods of the loop
├── probe_loop_client.py     # sends the requests of one scenario: single, two, abort, seed
└── loop_summary.py          # reads an event file and prints the tables of this note
```

## From a message to a `Request`

The input thread does all work that needs no scheduler state. `process_input_sockets` (`core.py:2251`) receives the frames (`:2310`) and decodes them into an `EngineCoreRequest` (`:2321`). It then calls `preprocess_add_request` (`:2323`) and puts the pair `(ADD, (Request, wave))` on `input_queue` (`:2356`). The docstring of `preprocess_add_request` gives the reason (`core.py:1298`). The input thread builds the request, so this work runs in parallel with the forward pass of the main thread. In the run, the decode started 1.795 ms after the client sent the HTTP request, and `preprocess_add_request` took 0.030 ms in `Thread-2 (process_input_sockets)`.

The two objects have different jobs, so they are two classes:

| | `EngineCoreRequest` | `Request` |
|---|---|---|
| Defined | `v1/engine/__init__.py:186` | `v1/request.py:63` |
| Kind | a `msgspec.Struct` with `array_like`, `omit_defaults`, `gc=False` | a plain Python class |
| Job | the wire format between two processes | the state of one request inside the scheduler |
| Changes after creation | no | at each step |
| In the run | 23 fields, `prompt_token_ids` is an `int32` array of 26 tokens | 52 attributes, the token ids are in a `TokenBuffer` |

`array_like` means that msgpack writes the 23 fields as a list with no field names, so a field that is not set costs one byte. For a struct that is written as a list, `omit_defaults` removes no entry. The sampling parameters are a second struct inside the message (`vllm/sampling_params.py:271`). It has `omit_defaults` and no `array_like`, so msgpack writes it as a map that holds only the fields that differ from their default. This is why 26 tokens and all sampling parameters fit in 489 bytes. `Request.from_engine_core_request` (`request.py:262`) copies 19 fields of the message and adds the block hasher of the prefix cache. The constructor then adds the fields that only the scheduler needs. The run printed these values just after the creation:

| Attribute of `Request` | Set at | Value | Meaning |
|---|---|---|---|
| `status` | `request.py:104` | `WAITING` | the place of the request in the life cycle of `RequestStatus` (`:427`) |
| `num_prompt_tokens` | | 26 | the length of the prompt |
| `num_tokens` | `:338` | 26 | the prompt tokens plus the output tokens so far |
| `num_computed_tokens` | `:196` | 0 | how many tokens have their keys and values in the KV cache |
| `num_output_placeholders` | `:172` | 0 | how many tokens are on the GPU and not yet known to the scheduler |
| `max_tokens` | | 64 | the stop length |
| `block_hashes` | | 0 entries | the hashes of the full KV blocks. The prompt is shorter than one block of 576 tokens. |

`RequestStatus` has four waiting states, then `RUNNING` and `PREEMPTED`, then six finished states. The comment at `request.py:436` states the rule: each status after `PREEMPTED` is a finished status. The request of the run goes `WAITING`, `RUNNING`, `FINISHED_STOPPED`.

## The busy loop

`run_busy_loop` (`core.py:1860`) has two calls per turn: `_process_input_queue` (`:1864`) and `_process_engine_step` (`:1868`).

**`_process_input_queue` (`core.py:1886`).** The loop is busy only while there is work. `has_work` (`:1847`) is true when the scheduler has requests or the batch queue is not empty. While it is false, the main thread blocks in `input_queue.get()` (`:1906`) and uses no CPU. When a message comes, `_handle_client_request` (`:2036`) handles it, and a last `while` (`:1917`) takes the other messages that are in the queue without a wait. In the run, the call that received the request had waited 998.1 ms, the pause of the client after its warm-up request.

**`_handle_client_request` (`core.py:2036`)** dispatches on the message type:

| Type | Action | Code |
|---|---|---|
| `ADD` | `add_request` (`core.py:561`) checks the request and calls `scheduler.add_request` (`core.py:601`, `scheduler.py:3203`). The scheduler puts the request in its waiting queue. | `:2042` |
| `ABORT` | `abort_requests` (`:607`) calls `scheduler.finish_requests` with `FINISHED_ABORTED` | `:2047` |
| `UTILITY` | calls a method of the engine by name and sends its result back (e.g. a health check) | `:2049` |
| `WAKEUP` | nothing. The message only ends the blocked `get`, e.g. at shutdown. | `:2040` |

In the run, `add_request` ran in `MainThread` 1.938 ms after the client sent the request, and the scheduler then had 1 waiting and 0 running requests.

**`_process_engine_step` (`core.py:1928`)** calls `self.step_fn()` (`:1933`) and puts each `EngineCoreOutputs` on `output_queue` (`:1936`). When no model ran and the scheduler still has requests, it sleeps 1 ms (`:1943`). A request that waits for something else then does not make the loop spin. The output thread `process_output_sockets` (`core.py:2358`) takes each entry (`:2393`), encodes it (`:2416`), and sends it. In the run, the encoder ran in `Thread-3 (process_output_sockets)`.

## The step function

`EngineCore` has two step functions, and the constructor selects one (`core.py:274`). The choice depends on `batch_queue_size`, which is `max_concurrent_batches` (`core.py:233`). With async scheduling (on by default) it is `pipeline_parallel_size + async_scheduling_depth - 1 = 1 + 2 - 1 = 2` (`config/vllm.py:655`, `config/scheduler.py:280`). So the default is `step_with_batch_queue`, and `--no-async-scheduling` selects `step`.

**`step` (`core.py:710`), the simple form.** One call is one complete step: `schedule` (`:720`), `execute_model` (`:723`), `sample_tokens` (`:728`), `update_from_output` (`:734`). The scheduler learns the new token before it schedules the next step. The GPU does nothing while the CPU schedules and builds the next inputs.

**`step_with_batch_queue` (`core.py:772`), the default.** The function keeps one step on the GPU while the CPU prepares the next one. `batch_queue` is a deque of the steps in flight. One call has two halves:

1. **Start a step.** It calls `schedule` (`core.py:799`), then `execute_model` (`:801`) and `sample_tokens` (`:825`), both with `non_block=True`. It puts the future of the result at the left end of the queue (`:835`). If the queue still has room, it returns with no output (`:841`).
2. **Finish the oldest step.** It takes the entry at the right end (`core.py:854`) and waits for its output (`:856`). It then handles the aborts that came in the meantime (`:866`) and calls `update_from_output` (`:867`).

The run shows the pattern. The table gives the calls for the request (file `core_summary.md`):

| Call | Start ms | Batch queue | `schedule` gives | Wait ms | Output of the finished step | Tokens out |
|---|---|---|---|---|---|---|
| 1 | 1.996 | 0 to 1 | 26 tokens (the prompt) | none | none: the call returns at `:841` | 0 |
| 2 | 8.692 | 1 to 1 | 1 token | 0.477 | token 32 ("A"), from the step of call 1 | 1 |
| 3 | 10.053 | 1 to 1 | 1 token | 3.638 | token 81726 (" KV") | 1 |
| 4 to 43 | | 1 to 1 | 1 token | 3.7 | one token each | 1 |
| 44 | 197.933 | 1 to 1 | 1 token | 3.710 | token 248046, the end token. The request finishes with `stop`. | 1 |
| 45 | 202.547 | 1 to 1 | nothing | 4.361 | token 198, from the step of call 44. The scheduler drops it. | 0 |
| 46 | 207.051 | 1 to 0 | no call of `schedule` | 0.001 | the empty step of call 45 | 0 |

Each call from 2 to 44 starts step N+1 and then finishes step N. So the scheduler must schedule a token that it does not know yet. `AsyncScheduler` (`async_scheduler.py:10`) solves this with a count. After each `schedule` it adds 1 to `num_output_placeholders` of the request (`async_scheduler.py:45`), and the request then counts as one token longer. The CPU does not need the token id itself. The model runner keeps the last sampled token of each request in a GPU table and reads it there ([model_runner.md](model_runner.md), The request table). The counters of the request in the run:

| Call | After | `num_tokens` | `num_computed_tokens` | `num_output_placeholders` | Output tokens |
|---|---|---|---|---|---|
| 1 | `schedule` | 26 | 26 | 1 | 0 |
| 2 | `schedule` | 26 | 27 | 2 | 0 |
| 2 | `update_from_output` | 27 | 27 | 1 | 1 |
| 3 | `schedule` | 27 | 28 | 2 | 1 |
| 3 | `update_from_output` | 28 | 28 | 1 | 2 |

After the `schedule` of call 2, `num_computed_tokens` is 27 and `num_tokens` is 26. The scheduler has given 27 tokens to the GPU, and it knows the ids of only 26. With `--no-async-scheduling` the same table has `num_output_placeholders` 0 in each row.

The price of this method is one step too many per request. The engine learns that token 43 is the end token only in call 44, after it started the step for token 44. That step runs, and `update_from_output` drops its result. The run counted 44 sampled tokens and 43 tokens sent. The same happens at an abort (see the experiment below).

**The wait.** `_wait_for_output` (`core.py:751`) calls `future.result()`. With one GPU the executor is `UniProcExecutor`, which calls the worker in the main thread. So `execute_model` and `sample_tokens` return when their GPU work is in the queue of the GPU, and the GPU finishes it later. The future is an `AsyncOutputFuture` (`uniproc_executor.py:32`). Its `result` calls `AsyncOutput.get_output`, which blocks in `copy_event.synchronize()` (`worker/gpu/async_utils.py:196`) until the GPU has copied the token ids to host memory. This is the only place where the main thread waits for the GPU. `EngineCoreProc` can handle new messages during this wait (`_handle_inputs_while_waiting`, `core.py:2001`), but only when the future has the methods `poll` and `wait_briefly` (`:2005`). `AsyncOutputFuture` has neither, so with `UniProcExecutor` a new request waits in `input_queue` until the step ends. This last statement is read in the code. The run agrees with it: the second request of the experiment below entered the scheduler between two calls of the step function.

## Experiment

The environment is the same for all experiments of this note:

| Item | Value |
|---|---|
| Date of the runs | 2026-12-13 |
| Machine and device | the machine of [architecture.md](architecture.md) (Setup), GPU 1 (`CUDA_VISIBLE_DEVICES=1`), no other process on it |
| vLLM | `v0.35.0` at `4cc0dd4cb9`, Python 3.12.13, torch 2.14.0+cu130 |
| Model | `Qwen/Qwen3.5-2B` at revision `15852e8c16360a2fea060d615a32b45270f8a8fc` |
| Server | `serve Qwen/Qwen3.5-2B --revision <revision> --port 8000`, default flags. One experiment adds `--no-async-scheduling`. |
| Request | "In one sentence, what is a KV cache in LLM inference?", `max_tokens` 64, `temperature` 0, `stream` true, `stream_options.include_usage` true |
| Protocol | one server start per run. Two warm-up requests come before the first marked request. Read each time as one run. |

The raw output of each run is in `engines/vllm/doc/videos/engine_loop/artifacts/`, with the commands in `commands.md` of that directory. Git ignores that directory, so the values are in this note.

`src/probe_engine_core.py` wraps 14 methods of the loop at class level and then starts the normal CLI. It changes no vLLM code. Each call writes one line to `$PROBE_OUT` with its start, its end, its process, and its thread. The wraps cost time: with them, one decode call takes 4.556 ms. The times of the third experiment come from a server without the probe.

### What does the loop do for one request?

**Purpose.** In which thread does each part run? How many calls of the step function does one request of 43 tokens need, and what does each call do? The sections "From a message to a `Request`", "The busy loop", and "The step function" need the answer.

**Command.**

```bash
mkdir -p archive/engine_loop
CUDA_VISIBLE_DEVICES=1 PROBE_OUT=archive/engine_loop/core.jsonl engines/vllm/env/.venv/bin/python \
  engines/vllm/src/probe_engine_core.py serve Qwen/Qwen3.5-2B \
  --revision 15852e8c16360a2fea060d615a32b45270f8a8fc --port 8000
```

When `curl http://127.0.0.1:8000/health` returns status 200, run the three scenarios in a second terminal. Then stop the server with Ctrl-C, and make the summary.

```bash
export PROBE_OUT=archive/engine_loop/core.jsonl
python3 engines/vllm/src/probe_loop_client.py single
python3 engines/vllm/src/probe_loop_client.py two --no-warm-up
python3 engines/vllm/src/probe_loop_client.py abort --no-warm-up
python3 engines/vllm/src/loop_summary.py core archive/engine_loop/core.jsonl > archive/engine_loop/core_summary.md
```

**Outcome.** The scenario `single` gave the tables of the sections above (raw: `core.jsonl`, `core_summary.md`). The counts and the times:

| Quantity | Value |
|---|---|
| calls of `step_with_batch_queue` for the request | 46 = 1 (start) + 43 (one token each) + 2 (empty the queue) |
| calls of `schedule` | 45 |
| tokens sampled, tokens sent to the frontend | 44, 43 |
| output messages, bytes of the first, bytes of a later one | 43, 835, 646 |
| one decode call, median | 4.556 ms |
| of which `schedule` | 0.046 ms |
| of which `execute_model` and `sample_tokens`, until the wait starts | 0.709 ms |
| of which `_wait_for_output` | 3.735 ms |
| of which `update_from_output` | 0.024 ms |
| first text chunk at the client | 10.5 ms after the send |

The CPU part of one decode call is 0.8 ms, and the wait for the GPU is 3.7 ms. The loop itself is not the bottleneck for one request. Stop of the server adds one more call of the step function, because the stop signal sends `WAKEUP`. The trace of [architecture.md](architecture.md) counted this call and reports 47.

The scenario `two` sends a second request (B, "List three reasons why an inference server puts several requests into one batch.") 60 ms after the first (A):

| Calls | Start ms after the send of A | `schedule` gives | Call, median ms | Wait, median ms |
|---|---|---|---|---|
| 1 | 2.728 | A: 26 tokens | 7.224 | none |
| 2 to 13 | 9.991 | A: 1 | 4.605 | 3.754 |
| 14 | 62.407 | A: 1 and B: 26, in one step | 7.419 | 0.008 |
| 15 to 44 | 69.852 | A: 1, B: 1 | 5.025 | 4.140 |
| 45 to 77 | 220.072 | B: 1. A is finished. | 4.552 | 3.733 |

`add_request` of B ran at 62.385 ms, and the next call of the step function, 0.022 ms later, had B in its batch. A new request does not wait for a running request to end. It joins the next step, and its prompt runs in the same forward pass as the decode token of A. With two requests, one step takes 5.025 ms and gives 2 tokens. One step with one request takes 4.605 ms. So the second request costs 0.42 ms per step. With the probe in the server, the token rate goes from 217 to 398 tokens per second (`1 / 4.605 ms`, `2 / 5.025 ms`). The first text of B came 13.2 ms after its send. The reply of A was the same text as in the scenario `single`. From call 15, one output message holds the tokens of both requests (688 to 694 bytes).

The scenario `abort` closes the HTTP connection after 5 text chunks:

| ms after the send | Thread | Event |
|---|---|---|
| 30.137 | client | closes the connection |
| 30.332 | Thread-2 | decodes an `ABORT` message of 31 bytes and puts it on `aborts_queue` and on `input_queue` (`core.py:2353`, `:2356`) |
| 34.370 | MainThread | `_process_aborts_queue` (`core.py:903`) runs after the wait of call 7. `finish_requests` sets `FINISHED_ABORTED`. The token of call 7 is dropped. |
| 34.488 | MainThread | `_handle_client_request` handles the same `ABORT` from `input_queue`. The request is gone, so nothing changes. |
| 34.508 | MainThread | call 8: `schedule` gives nothing. The call waits for the step that call 7 started, and drops its token. |
| 39.035 | MainThread | call 9 empties the queue. The loop then blocks in `input_queue.get()`. |

The engine removed the request 4.2 ms after the client closed, which is one step. It sampled 7 tokens and sent 5. The abort is in two queues because the main thread reads `aborts_queue` inside a step, just before `update_from_output`, and reads `input_queue` only between steps. The comment at `core.py:2349` says that the second copy keeps the order with the other messages, and that an abort of an unknown request does nothing. The next request ("after") got a normal reply.

### Does `--no-async-scheduling` select the other step function, and does the pattern change?

**Purpose.** The section "The step function" says that the flag selects `step`, and that each call is then one complete step with no placeholder.

**Command.** The server command of the first experiment with `PROBE_OUT=archive/engine_loop/core_sync.jsonl` and the flag `--no-async-scheduling` at its end. Then the scenario `single` and the summary:

```bash
PROBE_OUT=archive/engine_loop/core_sync.jsonl python3 engines/vllm/src/probe_loop_client.py single
python3 engines/vllm/src/loop_summary.py core archive/engine_loop/core_sync.jsonl > archive/engine_loop/core_sync_summary.md
```

**Outcome.** The scheduler class was `Scheduler`, and all calls were calls of `step` (raw: `core_sync.jsonl`, `core_sync_summary.md`).

| Quantity | `step_with_batch_queue` (default) | `step` (`--no-async-scheduling`) |
|---|---|---|
| calls for the request | 46 | 44 = 43 (one token each) + 1 (remove the request from the runner) |
| output of call 1 | none | token 32 |
| tokens sampled, tokens sent | 44, 43 | 43, 43 |
| `num_output_placeholders` after `schedule` | 1, then 2 | 0 |
| one decode call, median | 4.556 ms | 5.130 ms |

The simple form does no work that it drops, and each of its calls takes 0.57 ms more.

### How much time per token does the batch queue save?

**Purpose.** The design gives up one step per request to overlap the CPU work with the GPU work. The gain must be larger than the loss. This run measures the gain at the client, with no probe in the server.

**Command.** Start the plain server, with and then without `--no-async-scheduling`:

```bash
CUDA_VISIBLE_DEVICES=1 engines/vllm/env/.venv/bin/vllm serve Qwen/Qwen3.5-2B \
  --revision 15852e8c16360a2fea060d615a32b45270f8a8fc --port 8000
```

For each server, run the scenario `single` three times, and print the times of the client:

```bash
for i in 1 2 3; do PROBE_OUT=archive/engine_loop/plain_async.jsonl python3 engines/vllm/src/probe_loop_client.py single; sleep 1; done
python3 engines/vllm/src/loop_summary.py client archive/engine_loop/plain_async.jsonl
```

**Outcome.** Each line is one request of 43 tokens in 42 text chunks (raw: `plain_async.jsonl`, `plain_sync.jsonl`):

| Server | First text ms | Gap between text chunks, median ms | First to last text ms |
|---|---|---|---|
| default | 10.969, 10.656, 10.833 | 4.583, 4.582, 4.575 | 187.7, 187.6, 187.5 |
| `--no-async-scheduling` | 9.777, 10.339, 10.918 | 5.062, 5.085, 5.061 | 208.6, 209.2, 207.9 |

The batch queue saves 0.49 ms per token, which is 10 % of the time per token, and 21 ms over the reply. The first text does not come earlier. The loss is one decode step at the end of each request. We did not measure its cost. From the code, the step cannot delay the reply of its own request, because the engine sends the last token before it waits for that step. In a batch with other requests the step runs for them in each case, so the extra work is only one row of the batch. The values are from three requests on one server start, so read the 10 % as one measurement, not as a rule for other models.

## Takeaways

- **One thread owns the engine.** The scheduler and the model runner need no lock, because only the main thread calls them. The two IO threads touch only queues. The next study of the scheduler can read its code as single-threaded code.
- **A request is a row of counters.** `num_computed_tokens`, `num_tokens`, and `num_output_placeholders` say where a request is. The [KV cache note](../../../topics/kv_cache/doc/kv_cache.md) uses `num_computed_tokens` to find the cached part of a request. With async scheduling this counter runs one step ahead of the known tokens.
- **Async scheduling moves the sync point, and it does not remove it.** The main thread still blocks once per step, in `copy_event.synchronize()`. It blocks for step N after it has queued step N+1. Whether a deeper queue (`--async-scheduling-depth`) helps on this machine is not measured.
- **A new request joins the next step.** The batch of a step is a new decision each time. The study of the scheduler must explain how it orders the waiting requests and what it does when the KV cache has no free block.
- **With one GPU, a new request waits for the end of the current step.** `AsyncOutputFuture` has no `poll`. The future of the executor for several workers has both methods (`executor/multiproc_executor.py:124`, `:133`), so that executor can handle inputs during a step. We did not run it.
- **Compare in llama.cpp.** The task loop of `llama-server` has slots in place of a free batch per step. The note `server.md` of llama.cpp must answer the same three questions. Which thread owns the model? When can a new request join? What does an abort cost?
