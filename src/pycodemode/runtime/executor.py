from typing import Protocol

from pycodemode.runtime.sandbox import SandboxResult, _run_in_process
from pycodemode.runtime.sync import SyncBoundTools


class Executor(Protocol):
    """
    Protocol implemented by sandbox execution backends.
    """

    def run(
        self,
        code: str,
        tools: SyncBoundTools,
        *,
        timeout: float = 30.0,
        max_stdout_chars: int = 10000,
    ) -> SandboxResult:
        """
        Execute Python code against synchronous bound tools.

        All failures from the executed code (validation, timeout, runtime
        errors or ``ToolCallError``) are returned as ``SandboxResult(ok=False)``.
        Only invalid caller arguments (``timeout <= 0`` or
        ``max_stdout_chars < 0``) raise ``ValueError``.

        Args:
            code: Python source code to execute.
            tools: Live ``SyncBoundTools`` namespace exposed to the code.
            timeout: Maximum execution time in seconds.
            max_stdout_chars: Maximum captured ``print`` characters.

        Returns:
            Structured ``SandboxResult`` for the execution.
        """
        ...


class InProcessExecutor:
    """
    In-process executor backed by AST validation, restricted builtins and tracing.

    Security boundary notice: this backend is lightweight containment for
    trusted or cooperative code, NOT a security boundary against hostile code.
    Use ``MontyExecutor`` for isolated execution.
    """

    def run(
        self,
        code: str,
        tools: SyncBoundTools,
        *,
        timeout: float = 30.0,
        max_stdout_chars: int = 10000,
    ) -> SandboxResult:
        """
        Execute ``code`` in the current process with basic containment.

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
        return _run_in_process(
            code,
            tools,
            timeout=timeout,
            max_stdout_chars=max_stdout_chars,
        )
