import io
import json
import os
import subprocess
import sys
from unittest.mock import MagicMock, patch

import pytest

from pycodemode import (
    ConnectionFailedError,
    SandboxResult,
    SubprocessExecutor,
    SyncBoundTools,
    ToolCallError,
    run_code,
)
from pycodemode.runtime import (
    SubprocessExecutor as RuntimeSubprocessExecutor,
    _worker,
)
from pycodemode.runtime.isolated import (
    MAX_MESSAGE_BYTES,
    _minimal_env,
    _read_bounded_line,
    _terminate_process,
)


def _make_tools(calls: list[tuple[str, dict]] | None = None) -> SyncBoundTools:
    """
    Build a fake SyncBoundTools namespace for subprocess executor tests.
    """
    log = calls if calls is not None else []

    def list_directory(*, path: str) -> dict[str, str]:
        log.append(("list_directory", {"path": path}))
        return {"content": "a.py\nb.txt\nc.py"}

    def read_text_file(*, path: str) -> dict[str, str]:
        log.append(("read_text_file", {"path": path}))
        if path == "secret":
            raise ToolCallError("access denied")
        if path == "offline":
            raise ConnectionFailedError("server gone")
        return {"content": f"text:{path}"}

    def unserializable() -> object:
        return object()

    return SyncBoundTools(
        {
            "list_directory": list_directory,
            "read_text_file": read_text_file,
            "unserializable": unserializable,
        }
    )


def test_subprocess_executor_exports():
    """
    SubprocessExecutor is exported identically from both packages.
    """
    assert SubprocessExecutor is RuntimeSubprocessExecutor


def test_subprocess_value_modes_and_stdout_truncation():
    """
    Real subprocess supports result, trailing expression, None and stdout truncation.
    """
    executor = SubprocessExecutor()
    tools = _make_tools()

    assigned = run_code("result = {'answer': 42}", tools, executor=executor)
    assert assigned == SandboxResult(
        ok=True, value={"answer": 42}, stdout="", error=None
    )

    trailing = executor.run("2 + 3", tools)
    assert trailing == SandboxResult(ok=True, value=5, stdout="", error=None)

    nothing = executor.run("x = 10", tools)
    assert nothing == SandboxResult(ok=True, value=None, stdout="", error=None)

    printed = executor.run("print('abcdefghij')", tools, max_stdout_chars=4)
    assert printed.ok is True
    assert printed.stdout == "abcd\n... [truncated]"


def test_subprocess_multi_tool_workflow_and_isolation(monkeypatch):
    """
    Real subprocess calls multiple tools via RPC, isolates state and strips host env.
    """
    monkeypatch.setenv("PYCODEMODE_SECRET_TOKEN", "top-secret-value")
    calls: list[tuple[str, dict]] = []
    tools = _make_tools(calls)
    executor = SubprocessExecutor()

    code = """
    import os
    listing = list_directory(path=".")
    found = {}
    for name in listing["content"].splitlines():
        if name.endswith(".py"):
            found[name] = read_text_file(path=name)["content"]
    result = {
        "has_secret": "PYCODEMODE_SECRET_TOKEN" in os.environ,
        "found": found,
    }
    """
    res = executor.run(code, tools)

    assert res.ok is True
    assert res.value == {
        "has_secret": False,
        "found": {"a.py": "text:a.py", "c.py": "text:c.py"},
    }
    assert calls == [
        ("list_directory", {"path": "."}),
        ("read_text_file", {"path": "a.py"}),
        ("read_text_file", {"path": "c.py"}),
    ]

    executor.run("leaked_var = 123", tools)
    next_run = executor.run("leaked_var", tools)
    assert next_run.ok is False
    assert next_run.error is not None
    assert "NameError" in next_run.error


def test_subprocess_errors_and_caught_tool_error():
    """
    Runtime errors, syntax errors and uncaught ToolCallError return ok=False;
    caught ToolCallError allows the model code to continue.
    """
    executor = SubprocessExecutor()
    tools = _make_tools()

    syntax = executor.run("def broken(:", tools)
    assert syntax.ok is False
    assert syntax.error is not None
    assert "SyntaxError" in syntax.error

    runtime = executor.run("x = 1\ny = x / 0", tools)
    assert runtime.ok is False
    assert runtime.error is not None
    assert "ZeroDivisionError" in runtime.error
    assert "line 2" in runtime.error

    uncaught = executor.run("read_text_file(path='secret')", tools)
    assert uncaught.ok is False
    assert uncaught.error is not None
    assert "ToolCallError" in uncaught.error
    assert "access denied" in uncaught.error

    caught = executor.run(
        """
        try:
            read_text_file(path='secret')
        except ToolCallError as err:
            result = f"recovered:{err}"
        """,
        tools,
    )
    assert caught.ok is True
    assert caught.value == "recovered:access denied"

    non_json_arg = executor.run("read_text_file(path=object())", tools)
    assert non_json_arg.ok is False
    assert non_json_arg.error is not None
    assert "JSON-serializable" in non_json_arg.error

    non_json_res = executor.run("unserializable()", tools)
    assert non_json_res.ok is False
    assert non_json_res.error is not None
    assert "TypeError" in non_json_res.error


def test_subprocess_broker_limits_and_timeout():
    """
    Broker enforces max_tool_calls and parent timer kills infinite loops.
    """
    tools = _make_tools()
    limited = SubprocessExecutor(max_tool_calls=1)

    exceeded = limited.run(
        "list_directory(path='.')\nlist_directory(path='.')",
        tools,
    )
    assert exceeded.ok is False
    assert exceeded.error is not None
    assert "Maximum tool calls" in exceeded.error

    timed_out = limited.run("while True:\n    pass", tools, timeout=0.5)
    assert timed_out.ok is False
    assert timed_out.error is not None
    assert "SandboxTimeoutError" in timed_out.error


def test_subprocess_invalid_arguments():
    """
    Invalid constructor and run arguments raise ValueError immediately.
    """
    with pytest.raises(ValueError, match="max_memory_bytes"):
        SubprocessExecutor(max_memory_bytes=0)
    with pytest.raises(ValueError, match="max_tool_calls"):
        SubprocessExecutor(max_tool_calls=0)

    executor = SubprocessExecutor()
    tools = _make_tools()
    with pytest.raises(ValueError, match="timeout"):
        executor.run("1", tools, timeout=0)
    with pytest.raises(ValueError, match="max_stdout_chars"):
        executor.run("1", tools, max_stdout_chars=-1)


def test_broker_rejects_disallowed_tool_and_deadline_and_non_json_value():
    """
    Host broker rejects disallowed tools, elapsed deadlines and non-JSON results.
    """
    executor = SubprocessExecutor(max_tool_calls=2)
    tools = _make_tools()

    expired, expired_bytes = executor._handle_tool_call(
        {"id": 1, "name": "list_directory", "arguments": {"path": "."}},
        {"list_directory"},
        tools,
        1,
        0.0,
        0,
    )
    assert expired["ok"] is False
    assert expired["error_type"] == "SandboxTimeoutError"
    assert expired_bytes == 0

    forbidden, forbidden_bytes = executor._handle_tool_call(
        {"id": 2, "name": "secret_tool", "arguments": {}},
        {"list_directory"},
        tools,
        1,
        float("inf"),
        0,
    )
    assert forbidden["ok"] is False
    assert forbidden["error_type"] == "PermissionError"
    assert forbidden_bytes == 0


def test_subprocess_helpers_and_protocol_error_branches():
    """
    Cover minimal Windows env, bounded reader, process termination escalation
    and malformed/oversized/unexpected-EOF worker responses.
    """
    with (
        patch("pycodemode.runtime.isolated.os.name", "nt"),
        patch("pycodemode.runtime.isolated.Path") as mock_path,
        patch.dict(
            os.environ,
            {"SYSTEMROOT": "C:\\Windows", "PATH": "C:\\bin"},
            clear=True,
        ),
    ):
        mock_path.return_value.resolve.return_value.parents = [
            "a",
            "b",
            "C:\\pkg\\src",
        ]
        env = _minimal_env()
        assert env["SYSTEMROOT"] == "C:\\Windows"
        assert env["PATH"] == "C:\\bin"
        assert env["PYCODEMODE_WORKER_PATH"] == "C:\\pkg\\src"

    assert _read_bounded_line(io.BytesIO(b"")) == (None, False)
    oversized = io.BytesIO(b"x" * (MAX_MESSAGE_BYTES + 2))
    assert _read_bounded_line(oversized) == (None, True)

    fake_proc = MagicMock()
    fake_proc.poll.return_value = None
    fake_proc.wait.side_effect = [
        subprocess.TimeoutExpired(cmd="x", timeout=0.5),
        None,
    ]
    _terminate_process(fake_proc)
    fake_proc.terminate.assert_called_once()
    fake_proc.kill.assert_called_once()

    os_err_proc = MagicMock()
    os_err_proc.poll.return_value = None
    os_err_proc.terminate.side_effect = OSError("gone")
    _terminate_process(os_err_proc)

    executor = SubprocessExecutor()
    tools = _make_tools()

    for line, expected_fragment in [
        (b"x" * (MAX_MESSAGE_BYTES + 2), "maximum allowed size"),
        (b"", "without returning a result"),
        (b'{"type": "mystery"}\n', "Unknown worker message type"),
    ]:
        proc = MagicMock()
        proc.poll.return_value = 0
        proc.stdin = io.BytesIO()
        proc.stdout = io.BytesIO(line)
        with patch(
            "pycodemode.runtime.isolated.subprocess.Popen",
            return_value=proc,
        ):
            res = executor.run("1", tools)
        assert res.ok is False
        assert res.error is not None
        assert expected_fragment in res.error


def test_worker_main_and_error_branches():
    """
    Exercise _worker directly with StringIO channels for full worker coverage.
    """
    assert _worker.main(io.StringIO(""), io.StringIO()) == 1

    request = json.dumps(
        {
            "type": "execute",
            "code": "result = ping()\n",
            "tools": ["ping"],
            "max_stdout_chars": 100,
            "max_memory_bytes": 512 * 1024 * 1024,
            "timeout": 5.0,
        }
    )
    tool_resp = json.dumps({"type": "tool_result", "id": 1, "ok": True, "value": "pong"})
    out = io.StringIO()
    with patch("pycodemode.runtime._worker._apply_resource_limits"):
        assert _worker.main(io.StringIO(request + "\n" + tool_resp + "\n"), out) == 0
    lines = [json.loads(line) for line in out.getvalue().splitlines()]
    assert lines[0]["type"] == "tool_call"
    assert lines[1] == {
        "type": "result",
        "ok": True,
        "value": "pong",
        "stdout": "",
        "error": None,
    }

    assert _worker._format_error(ValueError("plain")) == "ValueError: plain"

    with pytest.raises(ToolCallError, match="t"):
        _worker._raise_tool_error({"error_type": "ToolCallError", "error": "t"})
    with pytest.raises(ConnectionFailedError, match="c"):
        _worker._raise_tool_error(
            {"error_type": "ConnectionFailedError", "error": "c"}
        )
    with pytest.raises(RuntimeError, match="Custom: m"):
        _worker._raise_tool_error({"error_type": "Custom", "error": "m"})

    proxy = _worker._make_tool_proxy("p", io.StringIO(""), io.StringIO(), [1])
    with pytest.raises(RuntimeError, match="closed unexpectedly"):
        proxy()

    bad_out = io.StringIO()
    bad_req = json.dumps(
        {
            "type": "execute",
            "code": "result = object()\n",
            "tools": [],
            "max_stdout_chars": 10,
            "max_memory_bytes": 512 * 1024 * 1024,
            "timeout": 5.0,
        }
    )
    with patch("pycodemode.runtime._worker._apply_resource_limits"):
        assert _worker.main(io.StringIO(bad_req + "\n"), bad_out) == 0
    bad_res = json.loads(bad_out.getvalue())
    assert bad_res["ok"] is False
    assert "not JSON-serializable" in bad_res["error"]

    with patch.object(_worker.sys, "platform", "linux"):
        with patch("resource.setrlimit") as setrlimit:
            _worker._apply_resource_limits(1024, 1.5)
            assert setrlimit.call_count == 2

    with patch.object(_worker.sys, "platform", "darwin"):
        _worker._apply_resource_limits(1024, 1.0)

    def run_direct(code: str, tools: list[str] | None = None, responses: list[dict] | None = None, max_stdout: int = 100) -> dict:
        in_lines = [
            json.dumps(
                {
                    "type": "execute",
                    "code": code,
                    "tools": tools or [],
                    "max_stdout_chars": max_stdout,
                    "max_memory_bytes": 512 * 1024 * 1024,
                    "timeout": 5.0,
                }
            )
        ]
        for resp in responses or []:
            in_lines.append(json.dumps(resp))
        out_buf = io.StringIO()
        with patch("pycodemode.runtime._worker._apply_resource_limits"):
            assert _worker.main(io.StringIO("\n".join(in_lines) + "\n"), out_buf) == 0
        return json.loads(out_buf.getvalue().splitlines()[-1])

    assert run_direct("2 + 3")["value"] == 5
    assert run_direct("x = 1")["value"] is None
    assert run_direct("print('abcdefgh')", max_stdout=4)["stdout"] == "abcd\n... [truncated]"
    err = run_direct("x = 1 / 0")
    assert err["ok"] is False
    assert "line 1" in err["error"]
    non_json = run_direct("t(x=object())", tools=["t"])
    assert non_json["ok"] is False
    assert "not JSON-serializable" in non_json["error"]
    tool_err = run_direct(
        "t()",
        tools=["t"],
        responses=[{"type": "tool_result", "id": 1, "ok": False, "error_type": "ToolCallError", "error": "nope"}],
    )
    assert tool_err["ok"] is False
    assert "ToolCallError" in tool_err["error"]

    import importlib
    import runpy

    custom_path = "/tmp/pycodemode-fake-worker-path"
    with patch.dict(os.environ, {"PYCODEMODE_WORKER_PATH": custom_path}):
        importlib.reload(_worker)
    assert custom_path in sys.path
    sys.path.remove(custom_path)

    with (
        patch.object(sys, "stdin", io.StringIO("")),
        pytest.raises(SystemExit) as exc_info,
    ):
        runpy.run_path(_worker.__file__, run_name="__main__")
    assert exc_info.value.code == 1

    oversized_buf = io.StringIO()
    oversized_input = io.StringIO("x" * (_worker.MAX_MESSAGE_BYTES + 10) + "\n")
    assert _worker.main(oversized_input, oversized_buf) == 1
    oversized_msg = json.loads(oversized_buf.getvalue())
    assert oversized_msg["ok"] is False
    assert "exceeded maximum allowed size" in oversized_msg["error"]
