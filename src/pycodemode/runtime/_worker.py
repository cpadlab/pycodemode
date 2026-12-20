import ast
import contextlib
import io
import json
import math
import os
import sys
import textwrap
import traceback
from collections.abc import Callable
from typing import Any, TextIO

_WORKER_PATH = os.environ.get("PYCODEMODE_WORKER_PATH")
if _WORKER_PATH and _WORKER_PATH not in sys.path:
    sys.path.insert(0, _WORKER_PATH)

from pycodemode.exceptions import ConnectionFailedError, ToolCallError

_SANDBOX_FILENAME = "<sandbox>"
_TRUNCATION_MARKER = "\n... [truncated]"
MAX_MESSAGE_BYTES = 4 * 1024 * 1024


def _apply_resource_limits(max_memory_bytes: int, timeout: float) -> None:
    """
    Apply platform-supported OS resource limits before executing user code.

    On Linux, sets ``RLIMIT_AS`` (address space) and ``RLIMIT_CPU`` (CPU
    seconds). On macOS, ``RLIMIT_AS`` and ``RLIMIT_DATA`` are skipped because
    CPython raises ``ValueError`` when setting them. On Windows, ``resource``
    is unavailable. Wall-clock timeout is enforced by the parent on all
    platforms.

    Args:
        max_memory_bytes: Address-space limit in bytes (applied on Linux).
        timeout: Execution timeout in seconds used to derive ``RLIMIT_CPU``.
    """
    if not sys.platform.startswith("linux"):
        return
    import resource

    resource.setrlimit(resource.RLIMIT_AS, (max_memory_bytes, max_memory_bytes))
    cpu_limit = max(1, math.ceil(timeout))
    resource.setrlimit(resource.RLIMIT_CPU, (cpu_limit, cpu_limit))


def _truncate_output(text: str, max_stdout_chars: int) -> str:
    """
    Truncate captured stdout/stderr preserving the prefix.

    Args:
        text: Combined captured output text.
        max_stdout_chars: Maximum characters to retain before truncating.

    Returns:
        Original text or truncated prefix plus ``_TRUNCATION_MARKER``.
    """
    if len(text) <= max_stdout_chars:
        return text
    return text[:max_stdout_chars] + _TRUNCATION_MARKER


def _format_error(error: BaseException) -> str:
    """
    Format an exception concisely with the failing ``<sandbox>`` line number.

    Args:
        error: Exception raised while compiling or executing model code.

    Returns:
        Single-line error string without host or worker traceback frames.
    """
    frames = traceback.extract_tb(error.__traceback__)
    sandbox_line: int | None = None
    for frame in frames:
        if frame.filename == _SANDBOX_FILENAME:
            sandbox_line = frame.lineno
    name = type(error).__name__
    if sandbox_line is not None:
        return f"{name} on line {sandbox_line}: {error}"
    return f"{name}: {error}"


def _send_message(channel: TextIO, payload: dict[str, Any]) -> None:
    """
    Write one NDJSON message to the RPC channel and flush immediately.

    Args:
        channel: Output stream connected to the parent process.
        payload: JSON-serializable dictionary message.
    """
    channel.write(json.dumps(payload) + "\n")
    channel.flush()


def _raise_tool_error(response: dict[str, Any]) -> None:
    """
    Reconstruct a tool error returned by the host broker.

    Args:
        response: Error ``tool_result`` message from the parent process.

    Raises:
        ToolCallError: When the host reported ``ToolCallError``.
        ConnectionFailedError: When the host reported ``ConnectionFailedError``.
        RuntimeError: For any other host-side error type.
    """
    error_type = response.get("error_type", "RuntimeError")
    message = response.get("error", "")
    if error_type == "ToolCallError":
        raise ToolCallError(message)
    if error_type == "ConnectionFailedError":
        raise ConnectionFailedError(message)
    raise RuntimeError(f"{error_type}: {message}")


def _make_tool_proxy(
    name: str,
    rpc_in: TextIO,
    rpc_out: TextIO,
    counter: list[int],
) -> Callable[..., Any]:
    """
    Build a synchronous proxy calling back into the host broker over NDJSON.

    Args:
        name: Allowed tool name.
        rpc_in: Input stream reading responses from the parent process.
        rpc_out: Output stream writing requests to the parent process.
        counter: Single-element mutable list assigning sequential call IDs.

    Returns:
        Callable forwarding keyword arguments as a JSON RPC ``tool_call``.
    """
    def proxy(**kwargs: Any) -> Any:
        call_id = counter[0]
        counter[0] += 1
        try:
            _send_message(
                rpc_out,
                {
                    "type": "tool_call",
                    "id": call_id,
                    "name": name,
                    "arguments": kwargs,
                },
            )
        except TypeError as error:
            raise TypeError(
                f"Arguments for tool {name!r} are not JSON-serializable: {error}"
            ) from error

        raw = rpc_in.readline()
        if not raw:
            raise RuntimeError("Host RPC channel closed unexpectedly.")
        response = json.loads(raw)
        if not response.get("ok"):
            _raise_tool_error(response)
        return response.get("value")

    proxy.__name__ = name
    return proxy


def _execute_request(
    request: dict[str, Any],
    rpc_in: TextIO,
    rpc_out: TextIO,
) -> dict[str, Any]:
    """
    Execute an ``execute`` RPC message and build the ``result`` payload.

    Args:
        request: Decoded ``execute`` request from the parent process.
        rpc_in: Input stream reading RPC responses from the parent process.
        rpc_out: Output stream writing RPC requests to the parent process.

    Returns:
        JSON-serializable ``result`` dictionary ready to send back.
    """
    code = textwrap.dedent(request["code"])
    tool_names: list[str] = request["tools"]
    max_stdout_chars: int = request["max_stdout_chars"]
    max_memory_bytes: int = request["max_memory_bytes"]
    timeout: float = request["timeout"]

    _apply_resource_limits(max_memory_bytes, timeout)

    counter = [1]
    namespace: dict[str, Any] = {
        "__name__": "__sandbox__",
        "ToolCallError": ToolCallError,
        "ConnectionFailedError": ConnectionFailedError,
    }
    for name in tool_names:
        namespace[name] = _make_tool_proxy(name, rpc_in, rpc_out, counter)

    stdout_buffer = io.StringIO()
    stderr_buffer = io.StringIO()
    try:
        tree = ast.parse(code, filename=_SANDBOX_FILENAME, mode="exec")
        trailing_expr: ast.Expression | None = None
        if tree.body and isinstance(tree.body[-1], ast.Expr):
            expr_node = tree.body.pop()
            trailing_expr = ast.Expression(body=expr_node.value)
        exec_code = compile(tree, _SANDBOX_FILENAME, "exec")
        eval_code = (
            compile(trailing_expr, _SANDBOX_FILENAME, "eval")
            if trailing_expr is not None
            else None
        )
        with (
            contextlib.redirect_stdout(stdout_buffer),
            contextlib.redirect_stderr(stderr_buffer),
        ):
            exec(exec_code, namespace)
            expr_value: Any = None
            if eval_code is not None:
                expr_value = eval(eval_code, namespace)
    except Exception as error:
        combined = _truncate_output(
            stdout_buffer.getvalue() + stderr_buffer.getvalue(),
            max_stdout_chars,
        )
        return {
            "type": "result",
            "ok": False,
            "value": None,
            "stdout": combined,
            "error": _format_error(error),
        }

    if "result" in namespace:
        value = namespace["result"]
    elif eval_code is not None:
        value = expr_value
    else:
        value = None

    combined = _truncate_output(
        stdout_buffer.getvalue() + stderr_buffer.getvalue(),
        max_stdout_chars,
    )
    payload: dict[str, Any] = {
        "type": "result",
        "ok": True,
        "value": value,
        "stdout": combined,
        "error": None,
    }
    try:
        json.dumps(payload)
    except TypeError as error:
        return {
            "type": "result",
            "ok": False,
            "value": None,
            "stdout": combined,
            "error": f"TypeError: Result is not JSON-serializable: {error}",
        }
    return payload


def main(
    rpc_in: TextIO | None = None,
    rpc_out: TextIO | None = None,
) -> int:
    """
    Read one ``execute`` message, run the code and emit one ``result`` message.

    Args:
        rpc_in: Optional input stream (defaults to ``sys.stdin``).
        rpc_out: Optional output stream (defaults to ``sys.stdout``).

    Returns:
        Exit code ``0`` when a response was sent, ``1`` on empty input.
    """
    input_stream = sys.stdin if rpc_in is None else rpc_in
    output_stream = sys.stdout if rpc_out is None else rpc_out
    raw = input_stream.readline(MAX_MESSAGE_BYTES + 1)
    if not raw:
        return 1
    if len(raw.encode("utf-8")) > MAX_MESSAGE_BYTES:
        _send_message(
            output_stream,
            {
                "type": "result",
                "ok": False,
                "value": None,
                "stdout": "",
                "error": "SandboxError: Execute request exceeded maximum allowed size.",
            },
        )
        return 1
    request = json.loads(raw)
    result = _execute_request(request, input_stream, output_stream)
    _send_message(output_stream, result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
