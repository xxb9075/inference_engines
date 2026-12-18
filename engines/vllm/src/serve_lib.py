"""Start and stop one `vllm serve` process on GPU 1, and read the numbers of its startup log.

The scripts of the context-length study import this module. It starts the CLI of the vLLM environment
with the pinned model, waits for ``/health``, and stops the whole process group at the end. It also
parses the startup lines that say how vLLM planned the memory. This module is not a script.
"""

import os
import re
import signal
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from types import TracebackType
from typing import Any, Self

from catalog import model_ref

ROOT = Path(__file__).resolve().parents[3]
VLLM = ROOT / "engines" / "vllm" / "env" / ".venv" / "bin" / "vllm"

# One pattern per startup line, with the file:line of the pin that prints it.
LOG_PATTERNS: dict[str, str] = {
    "model_memory_gib": r"Model loading took ([\d.]+) GiB",  # v1/worker/gpu/model_runner.py:462
    "kv_available_gib": r"Available KV cache memory: ([\d.]+) GiB",  # v1/worker/gpu_worker.py:867
    "kv_cache_tokens": r"KV cache size: ([\d,]+) tokens",  # v1/core/kv_cache_utils.py:1219
    "max_model_len": r"Maximum concurrency for ([\d,]+) tokens",  # v1/core/kv_cache_utils.py:1220
    "max_concurrency": r"tokens per request: ([\d.]+)x",  # v1/core/kv_cache_utils.py:1220
    "kv_blocks": r"Extended KV cache to (\d+) blocks",  # v1/core/extensible_kv_cache.py:546
    "kv_cache_gib": r"Extended KV cache to \d+ blocks \(([\d.]+) GiB\)",  # v1/core/extensible_kv_cache.py:546
    "block_size": r"Setting attention block size to (\d+) tokens",  # platforms/interface.py:1206
    "graph_memory_gib": r"Graph capturing finished in \d+ secs, took ([\d.]+) GiB",  # model_runner.py:1248
    "init_engine_s": r"init engine \(profile, create kv cache, warmup model\) took ([\d.]+) s",  # core.py:453
}


def parse_log(text: str) -> dict[str, float]:
    """Read the memory plan of one start from its log.

    Args:
        text: The complete log of one `vllm serve` start.

    Returns:
        One number per pattern of `LOG_PATTERNS` that the log has. Absent lines are absent keys.
    """
    found: dict[str, float] = {}
    for key, pattern in LOG_PATTERNS.items():
        match = re.search(pattern, text)
        if match:
            found[key] = float(match.group(1).replace(",", ""))
    return found


def gpu_memory_used_mib(index: int = 1) -> int:
    """Return the memory in use on one GPU, as `nvidia-smi` reports it."""
    out = subprocess.run(
        ["nvidia-smi", f"--id={index}", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=True,
    )
    return int(out.stdout.strip())


class VllmServer:
    """One `vllm serve` process of the pinned model on GPU 1, as a context manager.

    Example::

        with VllmServer(["--max-model-len", "32768"], log=Path("serve.log")) as server:
            print(server.url, server.ready_s)
    """

    def __init__(
        self,
        flags: list[str],
        log: Path,
        port: int = 8000,
        timeout_s: float = 600.0,
        prefix: list[str] | None = None,
        env: dict[str, str] | None = None,
    ) -> None:
        """Keep the settings of the start.

        Args:
            flags: Extra flags of `vllm serve`, after the model and its revision.
            log: The file that receives the output of the server.
            port: The port of the API server.
            timeout_s: The longest wait for a healthy server.
            prefix: An optional command before the CLI (e.g. `nsys profile ...`).
            env: Extra environment variables of the server.
        """
        repo, revision = model_ref()
        self.command = [
            *(prefix or []),
            str(VLLM),
            "serve",
            repo,
            "--revision",
            revision,
            "--port",
            str(port),
            *flags,
        ]
        self.log = log
        self.url = f"http://127.0.0.1:{port}"
        self.timeout_s = timeout_s
        self.env = env or {}
        self.ready_s: float | None = None
        self.exit_code: int | None = None
        self._process: subprocess.Popen[bytes] | None = None

    def __enter__(self) -> Self:
        """Start the server and wait until it is healthy or until it exits."""
        self.log.parent.mkdir(parents=True, exist_ok=True)
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": "1", **self.env}
        with self.log.open("wb") as sink:
            start = time.monotonic()
            self._process = subprocess.Popen(
                self.command, stdout=sink, stderr=subprocess.STDOUT, env=env, cwd=ROOT, start_new_session=True
            )
        while time.monotonic() - start < self.timeout_s:
            self.exit_code = self._process.poll()
            if self.exit_code is not None:
                return self
            try:
                with urllib.request.urlopen(f"{self.url}/health", timeout=2) as reply:
                    if reply.status == 200:
                        self.ready_s = time.monotonic() - start
                        return self
            except (urllib.error.URLError, ConnectionError, TimeoutError):
                pass
            time.sleep(1.0)
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        """Stop the process group of the server and wait for it."""
        self.stop()

    def stop(self) -> None:
        """Send SIGINT to the process group, then SIGKILL after 300 s (a profiler may still write its report)."""
        if self._process is None or self._process.poll() is not None:
            return
        os.killpg(self._process.pid, signal.SIGINT)
        try:
            self._process.wait(timeout=300)
        except subprocess.TimeoutExpired:
            os.killpg(self._process.pid, signal.SIGKILL)
            self._process.wait()

    @property
    def healthy(self) -> bool:
        """True when the server answered `/health` with status 200."""
        return self.ready_s is not None

    def plan(self) -> dict[str, Any]:
        """Return the memory plan that the log printed, the readiness time, and the GPU memory in use."""
        result: dict[str, Any] = parse_log(self.log.read_text(errors="replace"))
        result["ready_s"] = self.ready_s
        result["exit_code"] = self.exit_code
        if self.healthy:
            result["gpu_memory_used_mib"] = gpu_memory_used_mib()
        return result
