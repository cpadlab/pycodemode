import ast
import sys
import textwrap
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pycodemode.exceptions import (
    SandboxTimeoutError,
    SandboxValidationError,
)
from pycodemode.runtime.sync import SyncBoundTools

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


def _make_tracer(deadline: float) -> Callable[..., Any]:
    """
    Build a ``sys.settrace`` callback enforcing a monotonic deadline.

    Args:
        deadline: ``time.monotonic()`` timestamp after which execution aborts.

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
        return trace

    return trace


def run_code(
    code: str,
    tools: SyncBoundTools,
    *,
    timeout: float = 30.0,
    max_stdout_chars: int = 10000,
) -> SandboxResult:
    """
    Execute Python code against synchronous bound tools with basic containment.

    This runner executes in-process using AST validation, restricted builtins
    and line-level ``sys.settrace`` timeout enforcement. It is intended for
    cooperative or careless model-generated code, NOT untrusted hostile code;
    use a separate subprocess or container for a true security boundary.

    Validation, timeout and runtime errors from the executed code are all
    returned as ``SandboxResult(ok=False, ...)`` so callers can feed errors
    back into a model loop uniformly.

    The timeout stops Python loops cleanly without leaving zombie threads,
    but cannot interrupt a single blocking C call or slow MCP tool call until
    that call returns.

    Args:
        code: Python source code to execute. Common leading indentation is
            stripped with ``textwrap.dedent``.
        tools: Live ``SyncBoundTools`` namespace exposed as globals.
        timeout: Maximum execution time in seconds (must be positive).
        max_stdout_chars: Maximum captured ``print`` characters (must be
            non-negative).

    Returns:
        Structured ``SandboxResult`` containing status, return value,
        captured stdout and optional concise error message.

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
    previous_trace = sys.gettrace()
    sys.settrace(_make_tracer(deadline))
    try:
        exec(exec_code, namespace)
        expr_value: Any = None
        if eval_code is not None:
            expr_value = eval(eval_code, namespace)
    except Exception as error:
        return SandboxResult(
            ok=False,
            value=None,
            stdout=capture.getvalue(),
            error=_format_error(error),
        )
    finally:
        sys.settrace(previous_trace)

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
