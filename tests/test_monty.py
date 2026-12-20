import builtins
import importlib.util
import sys
from types import ModuleType
from typing import Any
from unittest.mock import patch

import pytest

from pycodemode import (
    MontyExecutor,
    SandboxError,
    SandboxResult,
    SyncBoundTools,
    ToolCallError,
    run_code,
)
from pycodemode.runtime import MontyExecutor as RuntimeMontyExecutor
from pycodemode.runtime.monty import DEFAULT_MAX_MEMORY_BYTES


def _has_monty() -> bool:
    """
    Return whether the optional pydantic-monty package is installed.
    """
    return importlib.util.find_spec("pydantic_monty") is not None


def _make_tools() -> SyncBoundTools:
    """
    Build a fake SyncBoundTools namespace for MontyExecutor tests.
    """
    def list_directory(*, path: str) -> dict[str, str]:
        if path == "denied":
            raise ToolCallError("permission denied")
        return {"content": f"entries:{path}"}

    return SyncBoundTools({"list_directory": list_directory})


def _make_fake_monty_module(
    *,
    with_close: bool = True,
) -> tuple[ModuleType, list[dict[str, Any]]]:
    """
    Build a fake pydantic_monty module matching the Monty/checkout/feed_run API.
    """
    events: list[dict[str, Any]] = []

    class FakeCollectString:
        def __init__(self) -> None:
            self.output = ""

        def __call__(self, text: str) -> None:
            self.output += text

    class FakeMontyRuntimeError(RuntimeError):
        def __init__(self, inner: BaseException) -> None:
            super().__init__(f"{type(inner).__name__}: {inner}")
            self._inner = inner

        def exception(self) -> BaseException:
            return self._inner

    class FakeSession:
        def __init__(self, limits: dict[str, Any]) -> None:
            self.limits = limits
            self.namespace: dict[str, Any] = {}

        def __enter__(self) -> "FakeSession":
            return self

        def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
            return None

        def feed_run(
            self,
            code: str,
            *,
            external_lookup: dict[str, Any] | None = None,
            print_callback: Any = None,
        ) -> Any:
            events.append(
                {
                    "code": code,
                    "limits": dict(self.limits),
                    "external_names": (
                        sorted(external_lookup.keys())
                        if external_lookup is not None
                        else None
                    ),
                }
            )
            if code == "result":
                if self.namespace.get("_fail_result_read"):
                    raise RuntimeError("interpreter crashed")
                if "result" not in self.namespace:
                    raise FakeMontyRuntimeError(
                        NameError("name 'result' is not defined")
                    )
                return self.namespace["result"]
            if code == "raise_empty":
                raise TimeoutError()
            if code == "loop":
                raise RuntimeError("time limit exceeded")
            if external_lookup is not None:
                self.namespace.update(external_lookup)
            if print_callback is not None:
                self.namespace["print"] = lambda *args: print_callback(
                    " ".join(str(a) for a in args) + "\n"
                )
            try:
                return eval(compile(code, "<monty>", "eval"), self.namespace)
            except SyntaxError:
                exec(compile(code, "<monty>", "exec"), self.namespace)
                return None

    class FakeMonty:
        def __init__(self) -> None:
            self.active = False
            self.closed = False

        def __enter__(self) -> "FakeMonty":
            self.active = True
            return self

        def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
            self.active = False
            self.closed = True

        def checkout(self, *, limits: dict[str, Any]) -> FakeSession:
            if not self.active:
                raise RuntimeError(
                    "the pool is not active — enter the Monty context manager first"
                )
            return FakeSession(limits)

    module = ModuleType("pydantic_monty")
    module.CollectString = FakeCollectString
    module.Monty = FakeMonty
    module.MontyRuntimeError = FakeMontyRuntimeError
    return module, events


def test_monty_export_is_lazy():
    """
    MontyExecutor is exported identically without importing pydantic_monty.
    """
    assert MontyExecutor is RuntimeMontyExecutor


def test_monty_missing_dependency_raises_clear_error():
    """
    Instantiating MontyExecutor without pydantic-monty raises SandboxError with install hint.
    """
    real_import = builtins.__import__

    def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "pydantic_monty":
            raise ImportError("no module named pydantic_monty")
        return real_import(name, *args, **kwargs)

    with patch("builtins.__import__", side_effect=fake_import):
        with pytest.raises(SandboxError, match=r'pycodemode\[monty\]'):
            MontyExecutor()


def test_monty_invalid_limits_and_closed_executor():
    """
    Non-positive memory/timeout, negative stdout cap and calling after close fail clearly.
    """
    with pytest.raises(ValueError, match="max_memory_bytes"):
        MontyExecutor(max_memory_bytes=0)

    fake_mod, _ = _make_fake_monty_module()
    with patch.dict(sys.modules, {"pydantic_monty": fake_mod}):
        executor = MontyExecutor()
        with pytest.raises(ValueError, match="timeout"):
            executor.run("1", _make_tools(), timeout=0)
        with pytest.raises(ValueError, match="max_stdout_chars"):
            executor.run("1", _make_tools(), max_stdout_chars=-1)
        executor.close()
        executor.close()
        with pytest.raises(SandboxError, match="closed"):
            executor.run("1", _make_tools())


def test_monty_executor_runs_tools_limits_stdout_errors_and_isolation():
    """
    MontyExecutor forwards external tools, hard limits, captures/truncates print,
    returns result or trailing expression, wraps errors and isolates sessions.
    """
    fake_mod, events = _make_fake_monty_module(with_close=True)
    tools = _make_tools()

    with patch.dict(sys.modules, {"pydantic_monty": fake_mod}):
        with MontyExecutor() as executor:
            assigned = run_code(
                "result = list_directory(path='.')",
                tools,
                timeout=5.0,
                executor=executor,
            )
            assert assigned == SandboxResult(
                ok=True, value={"content": "entries:."}, stdout="", error=None
            )
            assert events[0]["limits"] == {
                "max_memory": DEFAULT_MAX_MEMORY_BYTES,
                "max_feed_duration_secs": 5.0,
            }
            assert events[0]["external_names"] == ["list_directory"]

            trailing = executor.run("2 + 3", tools)
            assert trailing == SandboxResult(ok=True, value=5, stdout="", error=None)

            printed = executor.run("print('abcdefghij')", tools, max_stdout_chars=4)
            assert printed.ok is True
            assert printed.stdout == "abcd\n... [truncated]"

            tool_err = executor.run("list_directory(path='denied')", tools)
            assert tool_err.ok is False
            assert tool_err.error is not None
            assert "ToolCallError" in tool_err.error
            assert "permission denied" in tool_err.error

            limit_err = executor.run("loop", tools)
            assert limit_err.ok is False
            assert limit_err.error is not None
            assert "RuntimeError" in limit_err.error

            empty_err = executor.run("raise_empty", tools)
            assert empty_err.ok is False
            assert empty_err.error == "TimeoutError"

            executor.run("secret = 42", tools)
            isolated = executor.run("secret", tools)
            assert isolated.ok is False
            assert isolated.error is not None
            assert "NameError" in isolated.error

            result_read_err = executor.run("_fail_result_read = True", tools)
            assert result_read_err.ok is False
            assert result_read_err.error == "RuntimeError: interpreter crashed"


@pytest.mark.skipif(not _has_monty(), reason="pydantic-monty is not installed")
def test_monty_real_integration():
    """
    Real Monty smoke test covering tool call, timeout, memory limits and
    session isolation across sequential runs on the same executor.
    """
    tools = _make_tools()
    with MontyExecutor(max_memory_bytes=8 * 1024 * 1024) as executor:
        ok = executor.run("result = list_directory(path='.')", tools, timeout=2.0)
        assert ok.ok is True
        assert ok.value == {"content": "entries:."}

        timed_out = executor.run("while True:\n    pass", tools, timeout=0.1)
        assert timed_out.ok is False

        oom = executor.run("x = [0] * 10_000_000", tools, timeout=2.0)
        assert oom.ok is False

        first = executor.run("leaked_var = 99\nresult = leaked_var", tools, timeout=2.0)
        assert first.ok is True
        assert first.value == 99

        second = executor.run("leaked_var", tools, timeout=2.0)
        assert second.ok is False
        assert second.error is not None
        assert "NameError" in second.error
