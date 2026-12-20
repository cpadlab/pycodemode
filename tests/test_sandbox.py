import pytest

from pycodemode import (
    PyCodeModeError,
    SandboxError,
    SandboxResult,
    SandboxTimeoutError,
    SandboxValidationError,
    SyncBoundTools,
    ToolCallError,
    run_code,
)
from pycodemode.runtime import (
    SandboxResult as RuntimeSandboxResult,
    run_code as runtime_run_code,
)


def _make_tools(calls: list[tuple[str, dict]] | None = None) -> SyncBoundTools:
    """
    Build a fake SyncBoundTools namespace recording invocations.
    """
    log = calls if calls is not None else []

    def list_directory(*, path: str) -> dict[str, str]:
        log.append(("list_directory", {"path": path}))
        return {"content": "a.py\nb.txt\nc.py"}

    def read_text_file(*, path: str) -> dict[str, str]:
        log.append(("read_text_file", {"path": path}))
        if path == "secret":
            raise ToolCallError("access denied")
        return {"content": f"contents of {path}"}

    return SyncBoundTools(
        {
            "list_directory": list_directory,
            "read_text_file": read_text_file,
        }
    )


def test_sandbox_exports_and_exception_hierarchy():
    """
    Public sandbox exports match between pycodemode and pycodemode.runtime.
    """
    assert issubclass(SandboxError, PyCodeModeError)
    assert issubclass(SandboxValidationError, SandboxError)
    assert issubclass(SandboxTimeoutError, SandboxError)
    assert SandboxResult is RuntimeSandboxResult
    assert run_code is runtime_run_code


def test_result_value_precedence():
    """
    result variable takes precedence over trailing expression, which beats None.
    """
    tools = _make_tools()

    assigned = run_code("result = 42", tools)
    assert assigned == SandboxResult(ok=True, value=42, stdout="", error=None)

    trailing = run_code("x = 2\nx + 3", tools)
    assert trailing == SandboxResult(ok=True, value=5, stdout="", error=None)

    both = run_code("result = 'winner'\n'loser'", tools)
    assert both == SandboxResult(ok=True, value="winner", stdout="", error=None)

    neither = run_code("x = 1", tools)
    assert neither == SandboxResult(ok=True, value=None, stdout="", error=None)


def test_multi_tool_workflow_with_loop_and_conditional():
    """
    Model code can compose multiple tools using loops, conditionals and helpers.
    """
    calls: list[tuple[str, dict]] = []
    tools = _make_tools(calls)

    code = """
    def is_python(name):
        return name.endswith(".py")

    listing = list_directory(path=".")
    files = list(filter_fn(n) for n in listing["content"].splitlines()) if False else []
    pick = lambda name: is_python(name)
    data = {}
    for entry in listing["content"].splitlines():
        if pick(entry):
            data[entry] = read_text_file(path=entry)["content"]
    result = {"count": len(data), "data": data}
    """
    res = run_code(code, tools)

    assert res.ok is True
    assert res.value == {
        "count": 2,
        "data": {
            "a.py": "contents of a.py",
            "c.py": "contents of c.py",
        },
    }
    assert calls == [
        ("list_directory", {"path": "."}),
        ("read_text_file", {"path": "a.py"}),
        ("read_text_file", {"path": "c.py"}),
    ]


def test_print_capture_and_truncation(capsys):
    """
    print is captured into stdout without hitting real stdout and truncates cleanly.
    """
    tools = _make_tools()

    res = run_code("print('hello', 'world')\nprint('second')", tools)
    assert res.ok is True
    assert res.stdout == "hello world\nsecond\n"
    assert capsys.readouterr().out == ""

    capped = run_code(
        "print('abcdefghij')\nprint('klmnop')",
        tools,
        max_stdout_chars=6,
    )
    assert capped.ok is True
    assert capped.stdout == "abcdef\n... [truncated]"


def test_runtime_errors_and_tool_call_error():
    """
    Runtime exceptions and ToolCallError return ok=False with concise line info.
    """
    tools = _make_tools()

    zero = run_code("x = 1\ny = x / 0", tools)
    assert zero.ok is False
    assert zero.error is not None
    assert "ZeroDivisionError" in zero.error
    assert "line 2" in zero.error

    missing_name = run_code("unknown_var + 1", tools)
    assert missing_name.ok is False
    assert missing_name.error is not None
    assert "NameError" in missing_name.error

    tool_err = run_code("read_text_file(path='secret')", tools)
    assert tool_err.ok is False
    assert tool_err.error is not None
    assert "ToolCallError" in tool_err.error
    assert "access denied" in tool_err.error


@pytest.mark.parametrize(
    "bad_code",
    [
        "import os",
        "from math import sqrt",
        "x = (1).__class__",
        "x = __builtins__",
        "class Foo:\n    pass",
        "def broken(:",
    ],
)
def test_validation_rejects_disallowed_syntax_without_calling_tools(bad_code):
    """
    Disallowed AST constructs and syntax errors return ok=False before execution.
    """
    calls: list[tuple[str, dict]] = []
    tools = _make_tools(calls)

    res = run_code(bad_code, tools)

    assert res.ok is False
    assert res.error is not None
    assert calls == []


@pytest.mark.parametrize(
    "expr",
    [
        "open('x')",
        "eval('1')",
        "exec('x=1')",
    ],
)
def test_dangerous_builtins_are_unavailable(expr):
    """
    Dangerous builtins are absent from the sandbox namespace.
    """
    res = run_code(expr, _make_tools())

    assert res.ok is False
    assert res.error is not None
    assert "NameError" in res.error


def test_timeout_stops_infinite_loop():
    """
    An infinite Python loop aborts with SandboxTimeoutError once timeout expires.
    """
    res = run_code("while True:\n    pass", _make_tools(), timeout=0.05)

    assert res.ok is False
    assert res.error is not None
    assert "SandboxTimeoutError" in res.error


def test_isolation_between_executions():
    """
    Variables created in one run_code invocation do not leak into the next.
    """
    tools = _make_tools()

    first = run_code("secret_value = 99\nresult = secret_value", tools)
    assert first.ok is True
    assert first.value == 99

    second = run_code("secret_value", tools)
    assert second.ok is False
    assert second.error is not None
    assert "NameError" in second.error


def test_invalid_runner_arguments_raise_value_error():
    """
    Non-positive timeout and negative max_stdout_chars raise ValueError immediately.
    """
    tools = _make_tools()

    with pytest.raises(ValueError, match="timeout"):
        run_code("1", tools, timeout=0)
    with pytest.raises(ValueError, match="timeout"):
        run_code("1", tools, timeout=-1.0)
    with pytest.raises(ValueError, match="max_stdout_chars"):
        run_code("1", tools, max_stdout_chars=-1)


def test_tracer_callback_directly():
    """
    _make_tracer returns itself before deadline and raises SandboxTimeoutError after.
    """
    from types import SimpleNamespace

    from pycodemode.runtime.sandbox import _make_tracer

    frame = SimpleNamespace(f_code=SimpleNamespace(co_filename="<sandbox>"))

    active = _make_tracer(float("inf"))
    assert active(frame, "line", None) is active

    expired = _make_tracer(0.0)
    with pytest.raises(SandboxTimeoutError, match="timed out"):
        expired(frame, "line", None)


def test_tracer_chains_previous_trace_and_restores_it():
    """
    Existing sys.settrace hooks still receive non-sandbox events and are
    restored after run_code finishes, regardless of Python version.
    """
    import sys
    from types import SimpleNamespace

    from pycodemode.runtime.sandbox import _make_tracer

    seen: list[str] = []

    def recorder(frame, event, arg):
        seen.append(frame.f_code.co_filename)
        return recorder

    previous = sys.gettrace()
    sys.settrace(recorder)
    try:
        res = run_code("print('hello')", _make_tools())
        assert sys.gettrace() is recorder
    finally:
        sys.settrace(previous)

    assert res.ok is True
    assert res.stdout == "hello\n"
    assert any(name.endswith("sandbox.py") for name in seen)
    assert "<sandbox>" not in seen

    direct_seen: list[str] = []

    def direct_recorder(frame, event, arg):
        direct_seen.append(frame.f_code.co_filename)
        return direct_recorder

    chained = _make_tracer(float("inf"), direct_recorder)
    host_frame = SimpleNamespace(f_code=SimpleNamespace(co_filename="host.py"))
    assert chained(host_frame, "line", None) is chained
    assert direct_seen == ["host.py"]
