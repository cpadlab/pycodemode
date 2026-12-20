import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pycodemode.runtime.confine import (
    VALID_CONFINEMENT_MODES,
    close_windows_job,
    create_and_assign_windows_job,
    prepare_confinement,
)
from pycodemode.runtime.redact import redact_text, redact_value
from pycodemode.runtime.sandbox import SandboxResult
from pycodemode.runtime.sync import SyncBoundTools

DEFAULT_MAX_MEMORY_BYTES = 512 * 1024 * 1024
DEFAULT_MAX_TOOL_CALLS = 50
DEFAULT_MAX_RESULT_BYTES = 4 * 1024 * 1024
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
    directory and host-side tool brokering. Optional OS-level confinement is
    controlled via ``confinement``:
        - ``"auto"`` (default): apply the platform mechanism when available,
          otherwise run unconfined and record ``"none"`` in
          ``last_confinement``.
        - ``"none"``: run without OS-level confinement.
        - ``"required"``: refuse to execute code (returning
          ``SandboxResult(ok=False, ...)``) when OS confinement is
          unavailable or fails to apply.

    Platform confinement guarantees and limitations:
        - Linux (``bubblewrap``): isolates network, PID and IPC namespaces,
          mounts the host filesystem read-only, masks ``/home`` and ``/tmp``,
          exposes only the temporary ``cwd`` as writable, and terminates the
          child if the parent dies. The Linux kernel is still shared.
        - macOS (``sandbox-exec``): declarative Seatbelt profile denying
          network access, writes outside ``cwd``, and reads of ``~/.ssh``,
          ``~/.aws`` and ``~/.gnupg``. Apple marks ``sandbox-exec`` as
          deprecated even though it still functions, and the kernel is shared.
        - Windows (Job Object): enforces kill-on-close, process memory and
          CPU time limits via ``ctypes``. It does not isolate the filesystem
          or network, and the kernel is shared.

    Resource limits by platform:
        - Wall-clock timeout: enforced by the parent on all platforms
          (``terminate``, then ``kill``), stopping Python loops and blocking
          C extensions alike. Host-side ``approval_hook`` and tool calls run
          in a daemon thread bounded by the remaining deadline; if a call
          blocks past the deadline, ``run`` kills the child and returns a
          timeout result immediately, leaving the daemon thread detached
          until it returns or the process exits.
        - Memory and CPU time:
            - Linux: ``RLIMIT_AS`` and ``RLIMIT_CPU`` are applied in the
              worker process.
            - macOS: **no** memory limit is applied (``RLIMIT_AS`` and
              ``RLIMIT_DATA`` are skipped because CPython raises
              ``ValueError``); only the parent wall-clock timeout applies.
            - Windows: memory and CPU limits are enforced **only** when the
              Job Object is successfully created and assigned. Under
              ``confinement="auto"``, falling back to ``"none"`` means no
              memory limit is active.

    Broker controls:
        - ``approval_hook``: optional host callback invoked before each tool
          call under the execution deadline. Returning falsy or raising
          denies the call with ``PermissionError``.
        - ``redact_secrets``: best-effort pattern-based redaction of obvious
          secrets (PEM private keys, ``sk-`` keys, Bearer tokens, common
          key/value secrets) in tool results, tool and hook error messages,
          final ``value``, captured ``stdout`` and final ``error``. This is a
          basic safety net, not a guarantee against all credential formats.
        - ``max_result_bytes``: cumulative UTF-8 byte budget for all JSON
          tool results returned during a single ``run``.

    Data crossing the RPC boundary (tool arguments, tool results and final
    ``value``) must be JSON-serializable.
    """

    def __init__(
        self,
        *,
        max_memory_bytes: int = DEFAULT_MAX_MEMORY_BYTES,
        max_tool_calls: int = DEFAULT_MAX_TOOL_CALLS,
        confinement: str = "auto",
        approval_hook: Callable[[str, dict[str, Any]], bool] | None = None,
        redact_secrets: bool = True,
        max_result_bytes: int = DEFAULT_MAX_RESULT_BYTES,
    ) -> None:
        """
        Validate resource, confinement and broker settings for workers.

        Args:
            max_memory_bytes: Maximum memory in bytes (Linux ``RLIMIT_AS`` and
                Windows Job Object). Defaults to 512 MiB and must be positive.
            max_tool_calls: Maximum RPC tool calls allowed per ``run``.
                Defaults to 50 and must be strictly positive.
            confinement: OS confinement mode (``"auto"``, ``"none"`` or
                ``"required"``). Defaults to ``"auto"``.
            approval_hook: Optional callable ``(name, arguments) -> bool``
                invoked before each tool call.
            redact_secrets: Whether to run best-effort secret redaction on
                tool results and the final returned value.
            max_result_bytes: Cumulative UTF-8 byte limit for tool results
                per ``run``. Defaults to 4 MiB and must be strictly positive.

        Raises:
            ValueError: If any numeric limit is invalid or ``confinement`` is
                not one of ``"auto"``, ``"none"`` or ``"required"``.
        """
        if max_memory_bytes <= 0:
            raise ValueError("max_memory_bytes must be greater than 0.")
        if max_tool_calls <= 0:
            raise ValueError("max_tool_calls must be greater than 0.")
        if confinement not in VALID_CONFINEMENT_MODES:
            raise ValueError(
                f"confinement must be one of {VALID_CONFINEMENT_MODES!r}."
            )
        if max_result_bytes <= 0:
            raise ValueError("max_result_bytes must be greater than 0.")
        self._max_memory_bytes = max_memory_bytes
        self._max_tool_calls = max_tool_calls
        self._confinement = confinement
        self._approval_hook = approval_hook
        self._redact_secrets = redact_secrets
        self._max_result_bytes = max_result_bytes
        self._last_confinement: str | None = None


    @property
    def last_confinement(self) -> str | None:
        """
        Return the effective confinement mechanism used by the last ``run``.

        Returns:
            One of ``"bubblewrap"``, ``"sandbox-exec"``, ``"windows-job"``,
            ``"none"``, or ``None`` if no run has succeeded in launching yet.
        """
        return self._last_confinement


    def _redact_error_text(self, text: str) -> str:
        """
        Redact credential patterns from error text when ``redact_secrets`` is on.

        Args:
            text: Error message string.

        Returns:
            Redacted or original error string.
        """
        return redact_text(text) if self._redact_secrets else text


    def _invoke_with_deadline(
        self,
        func: Callable[[], Any],
        deadline: float,
    ) -> tuple[bool, Any, Exception | None]:
        """
        Run a synchronous host callback in a daemon thread bounded by deadline.

        Synchronous Python calls cannot be forcibly cancelled. If ``deadline``
        expires before ``func`` returns, this method returns immediately and
        leaves the daemon thread detached until it completes or the process
        exits.

        Args:
            func: Zero-argument callable to run on the daemon thread.
            deadline: ``time.monotonic()`` timestamp for the execution deadline.

        Returns:
            Tuple of ``(timed_out, value, error)``.
        """
        done = threading.Event()
        outcome: list[Any] = [None, None]

        def _runner() -> None:
            try:
                outcome[0] = func()
            except Exception as error:
                outcome[1] = error
            finally:
                done.set()

        thread = threading.Thread(target=_runner, daemon=True)
        thread.start()
        remaining = max(0.0, deadline - time.monotonic())
        if not done.wait(timeout=remaining):
            return True, None, None
        return False, outcome[0], outcome[1]


    def _handle_tool_call(
        self,
        message: dict[str, Any],
        allowed: set[str],
        tools: SyncBoundTools,
        calls_made: int,
        deadline: float,
        result_bytes_used: int,
    ) -> tuple[dict[str, Any], int]:
        """
        Validate and execute a single ``tool_call`` message on the host.

        Args:
            message: Decoded ``tool_call`` request from the worker.
            allowed: Set of tool names permitted for this execution.
            tools: Host-side ``SyncBoundTools`` namespace.
            calls_made: Number of tool calls already processed (including this).
            deadline: ``time.monotonic()`` timestamp for the execution deadline.
            result_bytes_used: Cumulative bytes of tool results returned so far.

        Returns:
            Tuple of ``(tool_result_message, result_bytes_added)``.
        """
        call_id = message.get("id")
        name = message.get("name")
        arguments = message.get("arguments") or {}

        if time.monotonic() >= deadline:
            return (
                {
                    "type": "tool_result",
                    "id": call_id,
                    "ok": False,
                    "error_type": "SandboxTimeoutError",
                    "error": "Execution deadline exceeded before tool call.",
                },
                0,
            )
        if name not in allowed:
            return (
                {
                    "type": "tool_result",
                    "id": call_id,
                    "ok": False,
                    "error_type": "PermissionError",
                    "error": f"Tool {name!r} is not allowed in this execution.",
                },
                0,
            )
        if calls_made > self._max_tool_calls:
            return (
                {
                    "type": "tool_result",
                    "id": call_id,
                    "ok": False,
                    "error_type": "RuntimeError",
                    "error": f"Maximum tool calls ({self._max_tool_calls}) exceeded.",
                },
                0,
            )
        if self._approval_hook is not None:
            hook = self._approval_hook
            hook_timed_out, approved, hook_error = self._invoke_with_deadline(
                lambda: bool(hook(name, arguments)),
                deadline,
            )
            if hook_timed_out:
                return (
                    {
                        "type": "tool_result",
                        "id": call_id,
                        "ok": False,
                        "error_type": "SandboxTimeoutError",
                        "error": "Execution deadline exceeded during approval_hook.",
                    },
                    0,
                )
            if hook_error is not None:
                return (
                    {
                        "type": "tool_result",
                        "id": call_id,
                        "ok": False,
                        "error_type": "PermissionError",
                        "error": self._redact_error_text(
                            f"Tool {name!r} denied because approval_hook "
                            f"failed: {hook_error}"
                        ),
                    },
                    0,
                )
            if not approved:
                return (
                    {
                        "type": "tool_result",
                        "id": call_id,
                        "ok": False,
                        "error_type": "PermissionError",
                        "error": f"Tool {name!r} was denied by approval_hook.",
                    },
                    0,
                )

        call_timed_out, value, call_error = self._invoke_with_deadline(
            lambda: tools[name](**arguments),
            deadline,
        )
        if call_timed_out:
            return (
                {
                    "type": "tool_result",
                    "id": call_id,
                    "ok": False,
                    "error_type": "SandboxTimeoutError",
                    "error": "Execution deadline exceeded during tool call.",
                },
                0,
            )
        if call_error is not None:
            return (
                {
                    "type": "tool_result",
                    "id": call_id,
                    "ok": False,
                    "error_type": type(call_error).__name__,
                    "error": self._redact_error_text(str(call_error)),
                },
                0,
            )

        try:
            if self._redact_secrets:
                value = redact_value(value)
            encoded_len = len(json.dumps(value).encode("utf-8"))
        except Exception as error:
            return (
                {
                    "type": "tool_result",
                    "id": call_id,
                    "ok": False,
                    "error_type": type(error).__name__,
                    "error": self._redact_error_text(str(error)),
                },
                0,
            )

        if result_bytes_used + encoded_len > self._max_result_bytes:
            return (
                {
                    "type": "tool_result",
                    "id": call_id,
                    "ok": False,
                    "error_type": "RuntimeError",
                    "error": (
                        f"Maximum cumulative result size "
                        f"({self._max_result_bytes} bytes) exceeded."
                    ),
                },
                0,
            )

        return (
            {
                "type": "tool_result",
                "id": call_id,
                "ok": True,
                "value": value,
            },
            encoded_len,
        )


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
            Structured ``SandboxResult`` for the execution. Any runtime,
            confinement startup, pipe or protocol error is returned with
            ``ok=False`` instead of raising.

        Raises:
            ValueError: If ``timeout <= 0`` or ``max_stdout_chars < 0``.
        """
        if timeout <= 0:
            raise ValueError("timeout must be greater than 0.")
        if max_stdout_chars < 0:
            raise ValueError("max_stdout_chars must be non-negative.")

        execute_payload: dict[str, Any] = {
            "type": "execute",
            "code": code,
            "tools": list(tools.names()),
            "timeout": timeout,
            "max_stdout_chars": max_stdout_chars,
            "max_memory_bytes": self._max_memory_bytes,
        }
        encoded_request = (json.dumps(execute_payload) + "\n").encode("utf-8")
        if len(encoded_request) > MAX_MESSAGE_BYTES:
            return SandboxResult(
                ok=False,
                value=None,
                stdout="",
                error="SandboxError: Execute request exceeded maximum allowed size.",
            )

        temp_dir = tempfile.mkdtemp(prefix="pycodemode-")
        proc: subprocess.Popen[bytes] | None = None
        job: Any | None = None
        timed_out = threading.Event()
        timer: threading.Timer | None = None
        deadline = time.monotonic() + timeout
        allowed = set(tools.names())
        calls_made = 0
        result_bytes_used = 0
        env = _minimal_env()
        worker_cmd = [sys.executable, "-I", "-u", "-m", "pycodemode.runtime._worker"]

        try:
            prepared = prepare_confinement(
                self._confinement,
                worker_cmd,
                temp_dir,
                env,
                env["PYCODEMODE_WORKER_PATH"],
            )
            if prepared is None:
                self._last_confinement = None
                return SandboxResult(
                    ok=False,
                    value=None,
                    stdout="",
                    error=(
                        "SandboxError: Required OS confinement is unavailable "
                        "on this platform."
                    ),
                )

            launch_cmd, effective_confinement = prepared
            self._last_confinement = effective_confinement

            try:
                proc = subprocess.Popen(
                    launch_cmd,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    cwd=temp_dir,
                    env=env,
                )
            except OSError as error:
                self._last_confinement = None
                return SandboxResult(
                    ok=False,
                    value=None,
                    stdout="",
                    error=self._redact_error_text(
                        f"SandboxError: Failed to launch worker: {error}"
                    ),
                )

            if effective_confinement == "windows-job":
                job = create_and_assign_windows_job(
                    proc.pid, self._max_memory_bytes, timeout
                )
                if job is None:
                    if self._confinement == "required":
                        self._last_confinement = None
                        return SandboxResult(
                            ok=False,
                            value=None,
                            stdout="",
                            error=(
                                "SandboxError: Failed to apply Windows Job "
                                "Object confinement."
                            ),
                        )
                    self._last_confinement = "none"

            def _on_timeout() -> None:
                timed_out.set()
                _terminate_process(proc)

            timer = threading.Timer(timeout, _on_timeout)
            timer.daemon = True
            timer.start()

            assert proc.stdin is not None
            assert proc.stdout is not None
            try:
                proc.stdin.write(encoded_request)
                proc.stdin.flush()
            except OSError as error:
                return SandboxResult(
                    ok=False,
                    value=None,
                    stdout="",
                    error=self._redact_error_text(
                        f"SandboxError: Failed to send execute request: {error}"
                    ),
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

                try:
                    message = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as error:
                    return SandboxResult(
                        ok=False,
                        value=None,
                        stdout="",
                        error=self._redact_error_text(
                            f"SandboxError: Malformed worker message: {error}"
                        ),
                    )

                msg_type = message.get("type")
                if msg_type == "tool_call":
                    calls_made += 1
                    response, added_bytes = self._handle_tool_call(
                        message,
                        allowed,
                        tools,
                        calls_made,
                        deadline,
                        result_bytes_used,
                    )
                    if response.get("error_type") == "SandboxTimeoutError":
                        return SandboxResult(
                            ok=False,
                            value=None,
                            stdout="",
                            error=(
                                "SandboxTimeoutError: "
                                f"{response.get('error', 'Sandbox execution timed out.')}"
                            ),
                        )
                    result_bytes_used += added_bytes
                    try:
                        _write_json(proc.stdin, response)
                    except OSError as error:
                        return SandboxResult(
                            ok=False,
                            value=None,
                            stdout="",
                            error=self._redact_error_text(
                                f"SandboxError: Failed to send tool result: {error}"
                            ),
                        )
                elif msg_type == "result":
                    value = (
                        redact_value(message.get("value"))
                        if self._redact_secrets
                        else message.get("value")
                    )
                    stdout_text = str(message.get("stdout", ""))
                    if self._redact_secrets:
                        stdout_text = redact_text(stdout_text)
                    error_value = message.get("error")
                    if error_value is not None and self._redact_secrets:
                        error_value = redact_text(str(error_value))
                    return SandboxResult(
                        ok=bool(message.get("ok")),
                        value=value,
                        stdout=stdout_text,
                        error=error_value,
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
            if job is not None:
                close_windows_job(job)
            shutil.rmtree(temp_dir, ignore_errors=True)
