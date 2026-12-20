import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from pycodemode.runtime.sandbox import SandboxResult
from pycodemode.runtime.sync import SyncBoundTools

DEFAULT_MAX_MEMORY_BYTES = 512 * 1024 * 1024
DEFAULT_MAX_TOOL_CALLS = 50
MAX_MESSAGE_BYTES = 4 * 1024 * 1024
_TERMINATE_GRACE_SECONDS = 0.5


def _minimal_env() -> dict[str, str]:
    """
    Build a minimal environment for the isolated child interpreter.

    Includes only basic OS paths needed for CPython startup and
    ``PYCODEMODE_WORKER_PATH`` so the ``-I`` child can locate ``pycodemode``
    both when installed via pip and when running from a ``src`` layout.

    Returns:
        Dictionary of environment variables without host credentials.
    """
    package_root = str(Path(__file__).resolve().parents[2])
    env: dict[str, str] = {"PYCODEMODE_WORKER_PATH": package_root}
    if os.name == "nt":
        for key in ("SYSTEMROOT", "PATH"):
            if key in os.environ:
                env[key] = os.environ[key]
    else:
        env["PATH"] = os.environ.get("PATH", "/usr/bin:/bin")
    return env


def _terminate_process(proc: subprocess.Popen[bytes]) -> None:
    """
    Terminate a subprocess gracefully, escalating to kill and reaping it.

    Args:
        proc: Running or already exited subprocess handle.
    """
    if proc.poll() is not None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=_TERMINATE_GRACE_SECONDS)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
    except OSError:
        return


def _read_bounded_line(stream: Any) -> tuple[bytes | None, bool]:
    """
    Read one line from the worker pipe enforcing ``MAX_MESSAGE_BYTES``.

    Args:
        stream: Binary stdout pipe of the worker process.

    Returns:
        Tuple of ``(raw_line, oversized)``. ``raw_line`` is ``None`` on EOF.
    """
    raw = stream.readline(MAX_MESSAGE_BYTES + 1)
    if not raw:
        return None, False
    if len(raw) > MAX_MESSAGE_BYTES:
        return None, True
    return raw, False


def _write_json(stream: Any, payload: dict[str, Any]) -> None:
    """
    Write one UTF-8 NDJSON message to the worker stdin pipe.

    Args:
        stream: Binary stdin pipe of the worker process.
        payload: JSON-serializable dictionary message.
    """
    stream.write((json.dumps(payload) + "\n").encode("utf-8"))
    stream.flush()


class SubprocessExecutor:
    """
    Executor running each snippet in a fresh, disposable CPython subprocess.

    Tool invocations cross back to the host process via NDJSON over stdio so
    MCP connections and credentials never enter the child process.

    Security boundary notice: this backend isolates model code in a disposable
    CPython subprocess with ``-I``, a minimal environment, a temporary working
    directory and host-side tool brokering. It does NOT apply OS-level syscall
    confinement (such as seccomp, namespaces or AppArmor), so the child still
    runs with the host user's OS privileges.

    Resource limits by platform:
        - Wall-clock timeout: enforced by the parent on all platforms
          (``terminate``, then ``kill``), stopping Python loops and blocking
          C extensions alike.
        - Memory (``RLIMIT_AS``) and CPU time (``RLIMIT_CPU``): applied in the
          worker on Linux only. On macOS ``RLIMIT_AS``/``RLIMIT_DATA`` are
          skipped because CPython raises ``ValueError``; on Windows
          ``resource`` is unavailable.

    Data crossing the RPC boundary (tool arguments, tool results and final
    ``value``) must be JSON-serializable.

    Attributes:
        _max_memory_bytes: Memory limit requested for the worker on Linux.
        _max_tool_calls: Maximum tool invocations allowed per execution.
    """

    def __init__(
        self,
        *,
        max_memory_bytes: int = DEFAULT_MAX_MEMORY_BYTES,
        max_tool_calls: int = DEFAULT_MAX_TOOL_CALLS,
    ) -> None:
        """
        Validate resource settings for spawned worker processes.

        Args:
            max_memory_bytes: Maximum memory in bytes (Linux ``RLIMIT_AS``).
                Defaults to 512 MiB and must be strictly positive.
            max_tool_calls: Maximum RPC tool calls allowed per ``run``.
                Defaults to 50 and must be strictly positive.

        Raises:
            ValueError: If either limit is less than or equal to zero.
        """
        if max_memory_bytes <= 0:
            raise ValueError("max_memory_bytes must be greater than 0.")
        if max_tool_calls <= 0:
            raise ValueError("max_tool_calls must be greater than 0.")
        self._max_memory_bytes = max_memory_bytes
        self._max_tool_calls = max_tool_calls


    def _handle_tool_call(
        self,
        message: dict[str, Any],
        allowed: set[str],
        tools: SyncBoundTools,
        calls_made: int,
        deadline: float,
    ) -> dict[str, Any]:
        """
        Validate and execute a single ``tool_call`` message on the host.

        Args:
            message: Decoded ``tool_call`` request from the worker.
            allowed: Set of tool names permitted for this execution.
            tools: Host-side ``SyncBoundTools`` namespace.
            calls_made: Number of tool calls already processed (including this).
            deadline: ``time.monotonic()`` timestamp for the execution deadline.

        Returns:
            JSON-serializable ``tool_result`` message for the worker.
        """
        call_id = message.get("id")
        name = message.get("name")
        arguments = message.get("arguments") or {}

        if time.monotonic() >= deadline:
            return {
                "type": "tool_result",
                "id": call_id,
                "ok": False,
                "error_type": "SandboxTimeoutError",
                "error": "Execution deadline exceeded before tool call.",
            }
        if name not in allowed:
            return {
                "type": "tool_result",
                "id": call_id,
                "ok": False,
                "error_type": "PermissionError",
                "error": f"Tool {name!r} is not allowed in this execution.",
            }
        if calls_made > self._max_tool_calls:
            return {
                "type": "tool_result",
                "id": call_id,
                "ok": False,
                "error_type": "RuntimeError",
                "error": f"Maximum tool calls ({self._max_tool_calls}) exceeded.",
            }

        try:
            value = tools[name](**arguments)
            json.dumps(value)
        except Exception as error:
            return {
                "type": "tool_result",
                "id": call_id,
                "ok": False,
                "error_type": type(error).__name__,
                "error": str(error),
            }

        return {
            "type": "tool_result",
            "id": call_id,
            "ok": True,
            "value": value,
        }


    def run(
        self,
        code: str,
        tools: SyncBoundTools,
        *,
        timeout: float = 30.0,
        max_stdout_chars: int = 10000,
    ) -> SandboxResult:
        """
        Execute Python code in an isolated disposable subprocess.

        Args:
            code: Python source code to execute with full Python semantics.
            tools: Host-side ``SyncBoundTools`` exposed via RPC proxies.
            timeout: Wall-clock limit in seconds (must be positive).
            max_stdout_chars: Maximum captured stdout/stderr characters (must
                be non-negative).

        Returns:
            Structured ``SandboxResult`` for the execution.

        Raises:
            ValueError: If ``timeout <= 0`` or ``max_stdout_chars < 0``.
        """
        if timeout <= 0:
            raise ValueError("timeout must be greater than 0.")
        if max_stdout_chars < 0:
            raise ValueError("max_stdout_chars must be non-negative.")

        temp_dir = tempfile.mkdtemp(prefix="pycodemode-")
        proc: subprocess.Popen[bytes] | None = None
        timed_out = threading.Event()
        timer: threading.Timer | None = None
        deadline = time.monotonic() + timeout
        allowed = set(tools.names())
        calls_made = 0

        try:
            proc = subprocess.Popen(
                [sys.executable, "-I", "-u", "-m", "pycodemode.runtime._worker"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=temp_dir,
                env=_minimal_env(),
            )

            def _on_timeout() -> None:
                timed_out.set()
                _terminate_process(proc)

            timer = threading.Timer(timeout, _on_timeout)
            timer.daemon = True
            timer.start()

            assert proc.stdin is not None
            assert proc.stdout is not None
            _write_json(
                proc.stdin,
                {
                    "type": "execute",
                    "code": code,
                    "tools": list(tools.names()),
                    "timeout": timeout,
                    "max_stdout_chars": max_stdout_chars,
                    "max_memory_bytes": self._max_memory_bytes,
                },
            )

            while True:
                raw, oversized = _read_bounded_line(proc.stdout)
                if oversized:
                    return SandboxResult(
                        ok=False,
                        value=None,
                        stdout="",
                        error="SandboxError: Worker message exceeded maximum allowed size.",
                    )
                if raw is None:
                    if timed_out.is_set():
                        return SandboxResult(
                            ok=False,
                            value=None,
                            stdout="",
                            error="SandboxTimeoutError: Sandbox execution timed out.",
                        )
                    return SandboxResult(
                        ok=False,
                        value=None,
                        stdout="",
                        error="SandboxError: Worker exited without returning a result.",
                    )

                message = json.loads(raw.decode("utf-8"))
                msg_type = message.get("type")
                if msg_type == "tool_call":
                    calls_made += 1
                    response = self._handle_tool_call(
                        message, allowed, tools, calls_made, deadline
                    )
                    _write_json(proc.stdin, response)
                elif msg_type == "result":
                    return SandboxResult(
                        ok=bool(message.get("ok")),
                        value=message.get("value"),
                        stdout=str(message.get("stdout", "")),
                        error=message.get("error"),
                    )
                else:
                    return SandboxResult(
                        ok=False,
                        value=None,
                        stdout="",
                        error=f"SandboxError: Unknown worker message type {msg_type!r}.",
                    )
        finally:
            if timer is not None:
                timer.cancel()
            if proc is not None:
                _terminate_process(proc)
            shutil.rmtree(temp_dir, ignore_errors=True)
