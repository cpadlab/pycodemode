"""
Sandboxed execution backend powered by Pydantic Monty (Rust Python interpreter).

Each ``run`` checks out a fresh isolated REPL session from a reusable worker
subprocess pool with mandatory time and memory limits and no filesystem,
network or environment access beyond the explicitly bound host tools.
"""

import textwrap
from types import ModuleType, TracebackType
from typing import Any

from pycodemode.exceptions import SandboxError
from pycodemode.runtime.sandbox import _TRUNCATION_MARKER, SandboxResult
from pycodemode.runtime.sync import SyncBoundTools

DEFAULT_MAX_MEMORY_BYTES = 64 * 1024 * 1024
_INSTALL_HINT = (
    'pydantic-monty is not installed. Install it with: '
    'pip install "pycodemode[monty]"'
)


def _load_monty() -> ModuleType:
    """
    Lazily import ``pydantic_monty`` when a ``MontyExecutor`` is instantiated.

    Returns:
        The imported ``pydantic_monty`` module.

    Raises:
        SandboxError: If ``pydantic-monty`` is not installed.
    """
    try:
        import pydantic_monty
    except ImportError as error:
        raise SandboxError(_INSTALL_HINT) from error
    return pydantic_monty


def _truncate_output(output: str, max_stdout_chars: int) -> str:
    """
    Truncate captured stdout to ``max_stdout_chars`` preserving the prefix.

    Args:
        output: Captured output string from the Monty print collector.
        max_stdout_chars: Maximum characters to keep before truncating.

    Returns:
        Original output or truncated prefix followed by the truncation marker.
    """
    if len(output) <= max_stdout_chars:
        return output
    return output[:max_stdout_chars] + _TRUNCATION_MARKER


def _format_monty_error(error: BaseException) -> str:
    """
    Format a Monty or host tool error into a concise single-line message.

    Args:
        error: Exception raised during Monty execution or by a host tool.

    Returns:
        Error message including the exception type name.
    """
    text = str(error)
    name = type(error).__name__
    if text:
        return f"{name}: {text}"
    return name


def _is_missing_result_error(
    error: BaseException,
    runtime_error_type: type[BaseException],
) -> bool:
    """
    Check whether a Monty error indicates only that ``result`` is undefined.

    Args:
        error: Exception raised by ``session.feed_run("result")``.
        runtime_error_type: ``pydantic_monty.MontyRuntimeError`` class.

    Returns:
        ``True`` only when ``error`` is a ``MontyRuntimeError`` wrapping
        ``NameError`` for ``result``.
    """
    if not isinstance(error, runtime_error_type):
        return False
    inner = error.exception() if hasattr(error, "exception") else None
    return (
        isinstance(inner, NameError)
        and "name 'result' is not defined" in str(inner)
    )


class MontyExecutor:
    """
    Reusable executor running code inside isolated Pydantic Monty sessions.

    Use as a context manager (``with MontyExecutor() as executor:``) or call
    ``close()`` when done to shut down the underlying worker subprocess pool.

    Attributes:
        _max_memory_bytes: Memory ceiling imposed on every checked-out session.
        _collect_string: ``CollectString`` class from ``pydantic_monty``.
        _runtime_error_type: ``MontyRuntimeError`` class from ``pydantic_monty``.
        _pool: Reusable ``Monty`` worker subprocess pool.
        _closed: Whether the pool has already been closed.
    """

    def __init__(
        self,
        *,
        max_memory_bytes: int = DEFAULT_MAX_MEMORY_BYTES,
    ) -> None:
        """
        Validate resource settings, lazily import Monty and create its pool.

        Args:
            max_memory_bytes: Maximum heap memory per session in bytes.
                Defaults to 64 MiB and must be strictly positive.

        Raises:
            ValueError: If ``max_memory_bytes <= 0``.
            SandboxError: If ``pydantic-monty`` is not installed.
        """
        if max_memory_bytes <= 0:
            raise ValueError("max_memory_bytes must be greater than 0.")
        monty_mod = _load_monty()
        self._max_memory_bytes = max_memory_bytes
        self._collect_string = monty_mod.CollectString
        self._runtime_error_type: type[BaseException] = getattr(
            monty_mod, "MontyRuntimeError", RuntimeError
        )
        self._pool_manager = monty_mod.Monty()
        self._pool = self._pool_manager.__enter__()
        self._closed = False


    def __enter__(self) -> "MontyExecutor":
        """
        Return this executor for context-managed pool lifecycle.
        """
        return self


    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """
        Close the underlying Monty worker pool on context exit.
        """
        self.close()


    def close(self) -> None:
        """
        Shut down the underlying Monty worker pool. Safe to call repeatedly.
        """
        if self._closed:
            return
        self._closed = True
        self._pool_manager.__exit__(None, None, None)


    def run(
        self,
        code: str,
        tools: SyncBoundTools,
        *,
        timeout: float = 30.0,
        max_stdout_chars: int = 10000,
    ) -> SandboxResult:
        """
        Execute Python code in a fresh isolated Monty session with hard limits.

        Follows the same return-value convention as ``run_code``: returns the
        ``result`` variable if assigned, otherwise the trailing expression
        value, otherwise ``None``.

        Args:
            code: Python source code to execute. Common leading indentation is
                stripped with ``textwrap.dedent``.
            tools: Live ``SyncBoundTools`` exposed as external host functions.
            timeout: Maximum session duration in seconds (must be positive).
            max_stdout_chars: Maximum captured ``print`` characters (must be
                non-negative).

        Returns:
            Structured ``SandboxResult`` for the execution.

        Raises:
            ValueError: If ``timeout <= 0`` or ``max_stdout_chars < 0``.
            SandboxError: If the executor has already been closed.
        """
        if timeout <= 0:
            raise ValueError("timeout must be greater than 0.")
        if max_stdout_chars < 0:
            raise ValueError("max_stdout_chars must be non-negative.")
        if self._closed:
            raise SandboxError("MontyExecutor is closed.")

        source = textwrap.dedent(code)
        limits: dict[str, Any] = {
            "max_memory": self._max_memory_bytes,
            "max_feed_duration_secs": timeout,
        }
        collector = self._collect_string()

        try:
            with self._pool.checkout(limits=limits) as session:
                expr_value = session.feed_run(
                    source,
                    external_lookup=tools.as_dict(),
                    print_callback=collector,
                )
                try:
                    value = session.feed_run("result")
                except Exception as error:
                    if not _is_missing_result_error(
                        error, self._runtime_error_type
                    ):
                        raise
                    value = expr_value
        except Exception as error:
            return SandboxResult(
                ok=False,
                value=None,
                stdout=_truncate_output(collector.output, max_stdout_chars),
                error=_format_monty_error(error),
            )

        return SandboxResult(
            ok=True,
            value=value,
            stdout=_truncate_output(collector.output, max_stdout_chars),
            error=None,
        )
