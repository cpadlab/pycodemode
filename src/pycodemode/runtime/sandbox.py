import ast
import sys
import textwrap
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from pycodemode.exceptions import (
    SandboxTimeoutError,
    SandboxValidationError,
)
from pycodemode.runtime.sync import SyncBoundTools

if TYPE_CHECKING:
    from pycodemode.runtime.executor import Executor

_SANDBOX_FILENAME = "<sandbox>"
_TRUNCATION_MARKER = "\n... [truncated]"
_SAFE_BUILTINS: dict[str, Any] = {
    "abs": abs,
    "bool": bool,
    "dict": dict,
    "enumerate": enumerate,
    "float": float,
    "IndexError": IndexError,
    "int": int,
    "isinstance": isinstance,
    "KeyError": KeyError,
    "len": len,
    "list": list,
    "max": max,
    "min": min,
    "range": range,
    "reversed": reversed,
    "round": round,
    "set": set,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "TypeError": TypeError,
    "ValueError": ValueError,
    "zip": zip,
}


@dataclass(frozen=True)
class SandboxResult:
    """
    Structured outcome of executing code inside the sandbox.

    Attributes:
        ok: True when execution completed without validation, timeout or
            runtime errors.
        value: Value assigned to ``result``, or the value of a trailing
            expression when ``result`` was not assigned, or ``None``.
        stdout: Captured output written via ``print``, truncated cleanly
            when exceeding ``max_stdout_chars``.
        error: Concise error message including exception type (and model
            code line number when available) when ``ok`` is False.
    """

    ok: bool
    value: Any = None
    stdout: str = ""
    error: str | None = None


class _StdoutCapture:
    """
    Bounded in-memory buffer backing the sandbox's captured ``print``.
    """

    def __init__(self, max_chars: int) -> None:
        self._max_chars = max_chars
        self._chunks: list[str] = []
        self._length = 0
        self._truncated = False


    def write(
        self,
        *values: Any,
        sep: str = " ",
        end: str = "\n",
    ) -> None:
        """
        Append formatted ``print`` arguments while enforcing ``max_chars``.
        """
        text = sep.join(str(value) for value in values) + end
        if self._length >= self._max_chars:
            self._truncated = True
            return
        remaining = self._max_chars - self._length
        if len(text) > remaining:
            self._chunks.append(text[:remaining])
            self._length = self._max_chars
            self._truncated = True
        else:
            self._chunks.append(text)
            self._length += len(text)


    def getvalue(self) -> str:
        """
        Return captured text, appending a truncation marker when capped.
        """
        output = "".join(self._chunks)
        if self._truncated:
            return output + _TRUNCATION_MARKER
        return output


def _validate_ast(tree: ast.Module) -> None:
    """
    Reject disallowed syntax constructs before executing sandbox code.

    Args:
        tree: Parsed AST of the model-supplied source code.

    Raises:
        SandboxValidationError: If the code contains imports, class
            definitions, dunder names or dunder attribute access.
    """
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            raise SandboxValidationError(
                "Imports are not allowed in sandbox code."
            )
        if isinstance(node, ast.ClassDef):
            raise SandboxValidationError(
                "Class definitions are not allowed in sandbox code."
            )
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            raise SandboxValidationError(
                f"Access to dunder attribute {node.attr!r} is not allowed."
            )
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            raise SandboxValidationError(
                f"Use of dunder name {node.id!r} is not allowed."
            )


def _format_error(error: BaseException) -> str:
    """
    Format an execution failure concisely with the failing sandbox line.

    Args:
        error: Exception raised while running sandbox code.

    Returns:
        Single-line error description including exception type and line
        number when a ``<sandbox>`` frame is present.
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


def _make_tracer(
    deadline: float,
    previous_trace: Callable[..., Any] | None = None,
) -> Callable[..., Any]:
    """
    Build a ``sys.settrace`` callback enforcing a monotonic deadline.

    Forwards trace events to ``previous_trace`` when present so debuggers,
    profilers and trace-based coverage tools remain active inside the sandbox.

    Args:
        deadline: ``time.monotonic()`` timestamp after which execution aborts.
        previous_trace: Existing trace hook returned by ``sys.gettrace()``.

    Returns:
        Trace function that raises ``SandboxTimeoutError`` inside sandbox
        frames once the deadline has elapsed.
    """
    def trace(frame: Any, event: str, arg: Any) -> Any:
        if (
            event in ("line", "call")
            and frame.f_code.co_filename == _SANDBOX_FILENAME
            and time.monotonic() >= deadline
        ):
            raise SandboxTimeoutError("Sandbox execution timed out.")
        if (
            previous_trace is not None
            and frame.f_code.co_filename != _SANDBOX_FILENAME
        ):
            previous_trace(frame, event, arg)
        return trace

    return trace


def _run_in_process(
    code: str,
    tools: SyncBoundTools,
    *,
    timeout: float = 30.0,
    max_stdout_chars: int = 10000,
) -> SandboxResult:
    """
    Execute Python code in-process with AST validation and tracing timeout.

    Args:
        code: Python source code to execute.
        tools: Live ``SyncBoundTools`` namespace exposed as globals.
        timeout: Maximum execution time in seconds (must be positive).
        max_stdout_chars: Maximum captured ``print`` characters (must be
            non-negative).

    Returns:
        Structured ``SandboxResult`` for the execution.

    Raises:
        ValueError: If ``timeout <= 0`` or ``max_stdout_chars < 0``.
    """
    if timeout <= 0:
        raise ValueError("timeout must be greater than 0.")
    if max_stdout_chars < 0:
        raise ValueError("max_stdout_chars must be non-negative.")

    source = textwrap.dedent(code)
    try:
        tree = ast.parse(source, filename=_SANDBOX_FILENAME, mode="exec")
        _validate_ast(tree)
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
    except (SyntaxError, SandboxValidationError) as error:
        return SandboxResult(
            ok=False,
            value=None,
            stdout="",
            error=_format_error(error),
        )

    capture = _StdoutCapture(max_stdout_chars)
    safe_builtins = dict(_SAFE_BUILTINS)
    safe_builtins["print"] = capture.write

    namespace: dict[str, Any] = {"__builtins__": safe_builtins}
    namespace.update(tools.as_dict())

    deadline = time.monotonic() + timeout
    error: Exception | None = None
    expr_value: Any = None
    previous_trace = sys.gettrace()
    sys.settrace(_make_tracer(deadline, previous_trace))
    try:
        exec(exec_code, namespace)
        if eval_code is not None:
            expr_value = eval(eval_code, namespace)
    except Exception as exc:
        error = exc
    finally:
        sys.settrace(previous_trace)

    if error is not None:
        return SandboxResult(
            ok=False,
            value=None,
            stdout=capture.getvalue(),
            error=_format_error(error),
        )

    if "result" in namespace:
        value = namespace["result"]
    elif eval_code is not None:
        value = expr_value
    else:
        value = None

    return SandboxResult(
        ok=True,
        value=value,
        stdout=capture.getvalue(),
        error=None,
    )


def run_code(
    code: str,
    tools: SyncBoundTools,
    *,
    timeout: float = 30.0,
    max_stdout_chars: int = 10000,
    executor: "Executor | None" = None,
) -> SandboxResult:
    """
    Execute Python code against synchronous bound tools using an executor.

    Without an explicit ``executor``, runs in-process with AST validation,
    restricted builtins and line-level ``sys.settrace`` timeout enforcement.
    That default backend is lightweight containment for cooperative or
    careless code, NOT a security boundary against hostile code; pass
    ``MontyExecutor`` for isolated execution.

    Validation, timeout and runtime errors from the executed code are all
    returned as ``SandboxResult(ok=False, ...)`` so callers can feed errors
    back into a model loop uniformly.

    Args:
        code: Python source code to execute.
        tools: Live ``SyncBoundTools`` namespace exposed to the code.
        timeout: Maximum execution time in seconds (must be positive).
        max_stdout_chars: Maximum captured ``print`` characters (must be
            non-negative).
        executor: Optional executor backend implementing ``Executor``.
            Defaults to in-process execution when omitted.

    Returns:
        Structured ``SandboxResult`` containing status, return value,
        captured stdout and optional concise error message.

    Raises:
        ValueError: If ``timeout <= 0`` or ``max_stdout_chars < 0``.
    """
    if executor is not None:
        return executor.run(
            code,
            tools,
            timeout=timeout,
            max_stdout_chars=max_stdout_chars,
        )
    return _run_in_process(
        code,
        tools,
        timeout=timeout,
        max_stdout_chars=max_stdout_chars,
    )
