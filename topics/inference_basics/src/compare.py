"""Compare the times that `latency.py` measured with the floors of `cost.py`.

The script reads the JSON files of a prompt sweep and of a batch sweep. It prints the tables of the
inference basics note: TTFT against the prompt length, TPOT against the memory floor, and the time of one
step against the batch size. Run from the repository root:

    uv run python -m topics.inference_basics.src.compare --prompt prompt.json --batch batch.json --roofs roofs.json

With `--roofs`, it also splits each time into the matrix products that `roofs.py` measured, the state of the
requests, and the rest.
"""

import argparse
import json
import statistics
from pathlib import Path

from topics.inference_basics.src import cost


def medians(requests: list[dict], key: str) -> float:
    """The median of one time of a list of requests, in seconds."""
    return statistics.median(request[key] for request in requests)


def slopes(xs: list[int], ys: list[float]) -> list[float | None]:
    """The growth of `ys` for each unit of `xs`, from one point to the next. The first point has none."""
    steps: list[float | None] = [None]
    for i in range(1, len(xs)):
        steps.append((ys[i] - ys[i - 1]) / (xs[i] - xs[i - 1]))
    return steps


def effective_rate(flops_per_unit: float, seconds_per_unit: float) -> float:
    """The FLOP per second that a measured slope gives for a known work per unit."""
    return flops_per_unit / seconds_per_unit


def prompt_table(rows: list[dict], c: cost.TextConfig, machine: cost.Machine) -> None:
    """Print TTFT and TPOT of each prompt length next to the estimate and the memory floor.

    The estimate is the larger of the memory floor and the matrix work of the whole prompt at the FLOP rate
    of the machine. It is a floor only when that rate is the true peak rate of the device.
    """
    lengths = [row["requests"][0]["prompt_tokens"] for row in rows]
    ttft = [medians(row["requests"], "ttft") for row in rows]
    tpot = [medians(row["requests"], "tpot") for row in rows]
    t_mem = cost.memory_floor_s(cost.call_weight_bytes(c), machine)
    print(
        f"{'P':>6s} {'TTFT ms':>9s} {'est. ms':>9s} {'us per added token':>19s} {'TFLOPS':>7s} {'TPOT ms':>8s} {'TPOT / t_mem':>13s}"
    )
    for length, first, step, slope in zip(lengths, ttft, tpot, slopes(lengths, ttft), strict=True):
        floor = cost.call_floor_s(c, machine, length)
        rate = "" if slope is None else f"{effective_rate(cost.flops_per_token(c), slope) / 1e12:7.0f}"
        added = "" if slope is None else f"{slope * 1e6:19.2f}"
        print(
            f"{length:>6d} {first * 1e3:>9.2f} {floor * 1e3:>9.2f} {added:>19s} {rate:>7s} {step * 1e3:>8.3f} {step / t_mem:>13.3f}"
        )
    read = cost.call_weight_bytes(c)
    print(
        f"t_mem {t_mem * 1e3:.3f} ms for {read:,} bytes at {machine.bytes_per_second / 1e9:.0f} GB/s ({machine.source})"
    )
    print(f"the shortest TPOT reads the weights at {read / min(tpot) / 1e9:.0f} GB/s")


def batch_table(rows: list[dict], c: cost.TextConfig, machine: cost.Machine) -> None:
    """Print the time of one step and the tokens per second of each batch size.

    The floor holds the weights one time and the state of each request, at the mean context of the sweep.
    """
    batches = [row["batch"] for row in rows]
    steps = [statistics.median(medians(run["requests"], "tpot") for run in row["runs"]) for row in rows]
    first = rows[0]["runs"][0]["requests"][0]
    context = first["prompt_tokens"] + first["new_tokens"] // 2
    print(
        f"{'B':>4s} {'step ms':>8s} {'floor ms':>9s} {'step / step(1)':>15s} {'tokens/s':>9s} {'rate / rate(1)':>15s} {'us per added request':>21s}"
    )
    for batch, step, slope in zip(batches, steps, slopes(batches, steps), strict=True):
        floor = cost.step_floor_s(c, machine, batch, context)
        rate = cost.throughput_tokens_per_s(batch, step)
        added = "" if slope is None else f"{slope * 1e6:21.1f}"
        print(
            f"{batch:>4d} {step * 1e3:>8.2f} {floor * 1e3:>9.2f} {step / steps[0]:>15.2f} {rate:>9.0f} "
            f"{rate / cost.throughput_tokens_per_s(batches[0], steps[0]):>15.1f} {added:>21s}"
        )


def roofs_tables(
    roofs: dict, prompt_rows: list[dict] | None, batch_rows: list[dict] | None, c: cost.TextConfig
) -> None:
    """Split the measured times into the matrix products of `roofs.py`, the state of the requests, and the rest.

    `rest` is the part of a step that is neither a matrix product nor the state traffic: norms, the mixers
    without their state, sampling, and the gaps between kernels. It is fitted at `B = 1` and then held fixed.
    """
    read = roofs["read_bytes_per_s"]
    decode = {int(b): s for b, s in roofs["decode_s"].items()}
    prefill = {int(p): s for p, s in roofs["prefill_s"].items()}
    print(
        f"measured roofs: sum bandwidth {read / 1e9:.0f} GB/s, bfloat16 product {roofs['matmul_flops_per_s'] / 1e12:.1f} TFLOPS"
    )
    if prompt_rows:
        print(f"{'P':>6s} {'TTFT ms':>9s} {'matrices ms':>12s} {'TTFT - matrices':>16s}")
        for row in prompt_rows:
            length = row["requests"][0]["prompt_tokens"]
            if length in prefill:
                first = medians(row["requests"], "ttft")
                print(
                    f"{length:>6d} {first * 1e3:>9.2f} {prefill[length] * 1e3:>12.3f} {(first - prefill[length]) * 1e3:>16.2f}"
                )
        first_row = prompt_rows[0]["requests"]
        context = first_row[0]["prompt_tokens"] + first_row[0]["new_tokens"] // 2
        tpot = medians(first_row, "tpot")
        state = cost.decode_state_bytes(c, context) / read
        print(
            f"TPOT {tpot * 1e3:.3f} ms = matrices {decode[1] * 1e3:.3f} + state {state * 1e3:.3f} "
            f"+ rest {(tpot - decode[1] - state) * 1e3:.3f} ms ({context} tokens of context)"
        )
    if batch_rows:
        first_run = batch_rows[0]["runs"][0]["requests"][0]
        context = first_run["prompt_tokens"] + first_run["new_tokens"] // 2
        per_request = cost.decode_state_bytes(c, context) / read
        steps = [statistics.median(medians(run["requests"], "tpot") for run in row["runs"]) for row in batch_rows]
        rest = steps[0] - decode[1] - per_request
        print(
            f"state per request and step: {cost.decode_state_bytes(c, context):,} bytes, {per_request * 1e6:.1f} us ({context} tokens of context)"
        )
        print(f"rest, fitted at B = 1: {rest * 1e3:.3f} ms")
        print(f"{'B':>4s} {'step ms':>8s} {'matrices ms':>12s} {'state ms':>9s} {'model ms':>9s} {'step / model':>13s}")
        for row, step in zip(batch_rows, steps, strict=True):
            batch = row["batch"]
            if batch not in decode:
                continue
            model = decode[batch] + batch * per_request + rest
            print(
                f"{batch:>4d} {step * 1e3:>8.2f} {decode[batch] * 1e3:>12.3f} {batch * per_request * 1e3:>9.3f} "
                f"{model * 1e3:>9.2f} {step / model:>13.3f}"
            )


def main() -> None:
    """Print the tables for the sweep files that the command line names."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", type=Path, help="the JSON file of `latency.py prompt`")
    parser.add_argument("--batch", type=Path, help="the JSON file of `latency.py batch`")
    parser.add_argument("--roofs", type=Path, help="the JSON file of `roofs.py`: split the times into their parts")
    args = parser.parse_args()
    c = cost.TextConfig()
    machine = cost.RTX_4090_DATASHEET
    prompt_rows = json.loads(args.prompt.read_text())["rows"] if args.prompt else None
    batch_rows = json.loads(args.batch.read_text())["rows"] if args.batch else None
    if prompt_rows:
        prompt_table(prompt_rows, c, machine)
    if batch_rows:
        batch_table(batch_rows, c, machine)
    if args.roofs:
        roofs_tables(json.loads(args.roofs.read_text()), prompt_rows, batch_rows, c)


if __name__ == "__main__":
    main()
