from pycodemode import (
    Executor,
    InProcessExecutor,
    SandboxResult,
    SyncBoundTools,
    run_code,
)
from pycodemode.runtime import (
    Executor as RuntimeExecutor,
    InProcessExecutor as RuntimeInProcessExecutor,
)


def _make_tools() -> SyncBoundTools:
    """
    Build a minimal SyncBoundTools namespace for executor tests.
    """
    return SyncBoundTools({"greet": lambda *, name: f"hi {name}"})


def test_executor_exports():
    """
    Executor and InProcessExecutor are exported identically from both packages.
    """
    assert Executor is RuntimeExecutor
    assert InProcessExecutor is RuntimeInProcessExecutor


def test_in_process_executor_matches_run_code_behavior():
    """
    InProcessExecutor handles result, trailing expression, print, errors and timeout.
    """
    executor = InProcessExecutor()
    tools = _make_tools()

    assigned = executor.run("result = greet(name='Ada')", tools)
    assert assigned == SandboxResult(ok=True, value="hi Ada", stdout="", error=None)

    trailing = executor.run("2 + 3", tools)
    assert trailing == SandboxResult(ok=True, value=5, stdout="", error=None)

    printed = executor.run("print('ok')", tools)
    assert printed.ok is True
    assert printed.stdout == "ok\n"

    failed = executor.run("1 / 0", tools)
    assert failed.ok is False
    assert failed.error is not None
    assert "ZeroDivisionError" in failed.error

    timed_out = executor.run("while True:\n    pass", tools, timeout=0.05)
    assert timed_out.ok is False
    assert timed_out.error is not None
    assert "SandboxTimeoutError" in timed_out.error


def test_run_code_delegates_to_explicit_executor():
    """
    Passing executor delegates execution with forwarded timeout and stdout limit.
    """
    calls: list[tuple[str, float, int]] = []
    expected = SandboxResult(ok=True, value="fake", stdout="cap", error=None)

    class FakeExecutor:
        def run(
            self,
            code: str,
            tools: SyncBoundTools,
            *,
            timeout: float = 30.0,
            max_stdout_chars: int = 10000,
        ) -> SandboxResult:
            calls.append((code, timeout, max_stdout_chars))
            return expected

    actual = run_code(
        "result = 1",
        _make_tools(),
        timeout=7.5,
        max_stdout_chars=42,
        executor=FakeExecutor(),
    )

    assert actual is expected
    assert calls == [("result = 1", 7.5, 42)]


def test_run_code_without_executor_uses_in_process():
    """
    Omitting executor keeps the default in-process execution behavior.
    """
    result = run_code("result = greet(name='Grace')", _make_tools())
    assert result == SandboxResult(ok=True, value="hi Grace", stdout="", error=None)
