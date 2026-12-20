import ctypes
import shutil
import subprocess
import sys
import types
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from pycodemode.runtime import confine, isolated, redact
from pycodemode.runtime.isolated import SubprocessExecutor
from pycodemode.runtime.sandbox import run_code


class _FakeTools:

    def __init__(self, mapping: dict[str, Any] | None = None) -> None:
        self._mapping = mapping or {}


    def names(self) -> tuple[str, ...]:
        return tuple(self._mapping.keys())


    def __getitem__(self, name: str) -> Any:
        return self._mapping[name]


def test_invalid_confinement_and_max_result_bytes() -> None:
    with pytest.raises(ValueError, match="confinement"):
        SubprocessExecutor(confinement="invalid")
    with pytest.raises(ValueError, match="max_result_bytes"):
        SubprocessExecutor(max_result_bytes=0)


def test_confinement_none_sets_last_confinement() -> None:
    executor = SubprocessExecutor(confinement="none")
    assert executor.last_confinement is None
    result = run_code("result = 42", _FakeTools(), executor=executor)
    assert result.ok is True
    assert result.value == 42
    assert executor.last_confinement == "none"


def test_confinement_required_unavailable_does_not_spawn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(confine.shutil, "which", lambda _name: None)
    monkeypatch.setattr(confine.sys, "platform", "linux")
    monkeypatch.setattr(confine.os, "name", "posix")
    spawn_mock = MagicMock()
    monkeypatch.setattr(isolated.subprocess, "Popen", spawn_mock)

    executor = SubprocessExecutor(confinement="required")
    result = executor.run("result = 1", _FakeTools())
    assert result.ok is False
    assert result.error is not None
    assert "Required OS confinement is unavailable" in result.error
    assert executor.last_confinement is None
    spawn_mock.assert_not_called()


def test_confinement_auto_unavailable_falls_back_to_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(confine.shutil, "which", lambda _name: None)
    monkeypatch.setattr(confine.sys, "platform", "linux")
    monkeypatch.setattr(confine.os, "name", "posix")

    executor = SubprocessExecutor(confinement="auto")
    result = executor.run("result = 'ok'", _FakeTools())
    assert result.ok is True
    assert result.value == "ok"
    assert executor.last_confinement == "none"


def test_build_bwrap_command_and_unique_binds(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    monkeypatch.setattr(confine.sys, "prefix", str(pkg))
    monkeypatch.setattr(confine.shutil, "which", lambda _name: "/usr/bin/bwrap")

    cmd = confine.build_bwrap_command(
        ["python", "-I"], str(tmp_path), {"PATH": "/usr/bin"}, str(pkg)
    )
    assert cmd is not None
    assert cmd[0] == "/usr/bin/bwrap"
    assert cmd.count(str(pkg.resolve())) == 2
    assert cmd.index("--tmpfs") < cmd.index("--bind")
    assert "--unshare-net" in cmd
    assert "--die-with-parent" in cmd
    assert "--clearenv" in cmd
    assert ["--setenv", "PATH", "/usr/bin"] == cmd[
        cmd.index("--setenv") : cmd.index("--setenv") + 3
    ]

    monkeypatch.setattr(confine.shutil, "which", lambda _name: None)
    assert (
        confine.build_bwrap_command(
            ["python"], str(tmp_path), {}, str(pkg)
        )
        is None
    )


def test_seatbelt_profile_and_command(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(confine.sys, "platform", "darwin")
    monkeypatch.setattr(confine.shutil, "which", lambda _name: "/usr/bin/sandbox-exec")

    profile = confine.build_seatbelt_profile(str(tmp_path), "/opt/pkg")
    assert "(deny network*)" in profile
    assert "(deny file-write*)" in profile
    assert f'(allow file-write* (subpath "{tmp_path}"))' in profile
    assert ".ssh" in profile
    assert ".aws" in profile
    assert ".gnupg" in profile

    prepared = confine.prepare_confinement(
        "auto", ["python", "-I"], str(tmp_path), {}, "/opt/pkg"
    )
    assert prepared is not None
    wrapped, mode = prepared
    assert mode == "sandbox-exec"
    assert wrapped[0] == "/usr/bin/sandbox-exec"
    assert wrapped[1] == "-p"

    monkeypatch.setattr(confine.shutil, "which", lambda _name: None)
    assert (
        confine.build_seatbelt_command(["python"], str(tmp_path), "/opt/pkg")
        is None
    )


def test_prepare_confinement_windows(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(confine.sys, "platform", "win32")
    monkeypatch.setattr(confine.os, "name", "nt")
    prepared = confine.prepare_confinement(
        "auto", ["python", "-I"], str(tmp_path), {}, "C:\\pkg"
    )
    assert prepared == (["python", "-I"], "windows-job")


def _make_fake_kernel32(
    *,
    job: int = 11,
    set_ok: int = 1,
    proc: int = 22,
    assign_ok: int = 1,
) -> MagicMock:
    kernel32 = MagicMock()
    kernel32.CreateJobObjectW.return_value = job
    kernel32.SetInformationJobObject.return_value = set_ok
    kernel32.OpenProcess.return_value = proc
    kernel32.AssignProcessToJobObject.return_value = assign_ok
    return kernel32


def test_windows_job_helpers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delattr(ctypes, "windll", raising=False)
    assert confine.create_and_assign_windows_job(123, 1024, 5.0) is None
    confine.close_windows_job(11)

    kernel32 = _make_fake_kernel32()
    fake_windll = types.SimpleNamespace(kernel32=kernel32)
    monkeypatch.setattr(ctypes, "windll", fake_windll, raising=False)

    handle = confine.create_and_assign_windows_job(123, 1024, 5.0)
    assert handle == 11
    kernel32.SetInformationJobObject.assert_called_once()
    kernel32.OpenProcess.assert_called_once()
    kernel32.AssignProcessToJobObject.assert_called_once_with(11, 22)
    confine.close_windows_job(handle)
    kernel32.CloseHandle.assert_any_call(11)

    fake_windll.kernel32 = _make_fake_kernel32(job=0)
    assert confine.create_and_assign_windows_job(123, 1024, 5.0) is None

    fail_set = _make_fake_kernel32(set_ok=0)
    fake_windll.kernel32 = fail_set
    assert confine.create_and_assign_windows_job(123, 1024, 5.0) is None
    fail_set.CloseHandle.assert_called_once_with(11)

    fail_open = _make_fake_kernel32(proc=0)
    fake_windll.kernel32 = fail_open
    assert confine.create_and_assign_windows_job(123, 1024, 5.0) is None
    fail_open.CloseHandle.assert_called_once_with(11)

    fail_assign = _make_fake_kernel32(assign_ok=0)
    fake_windll.kernel32 = fail_assign
    assert confine.create_and_assign_windows_job(123, 1024, 5.0) is None
    fail_assign.CloseHandle.assert_any_call(22)
    fail_assign.CloseHandle.assert_any_call(11)


def test_executor_windows_job_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    real_popen = subprocess.Popen
    monkeypatch.setattr(
        isolated,
        "prepare_confinement",
        lambda _mode, cmd, _cwd, _env, _pkg: (cmd, "windows-job"),
    )
    monkeypatch.setattr(isolated, "close_windows_job", MagicMock())
    monkeypatch.setattr(isolated.subprocess, "Popen", real_popen)

    monkeypatch.setattr(isolated, "create_and_assign_windows_job", lambda *_a: 99)
    executor = SubprocessExecutor(confinement="required")
    result = executor.run("result = 'job-ok'", _FakeTools())
    assert result.ok is True
    assert result.value == "job-ok"
    assert executor.last_confinement == "windows-job"
    isolated.close_windows_job.assert_called_once_with(99)

    monkeypatch.setattr(isolated, "create_and_assign_windows_job", lambda *_a: None)
    required_exec = SubprocessExecutor(confinement="required")
    failed = required_exec.run("result = 'should-not-run'", _FakeTools())
    assert failed.ok is False
    assert failed.error is not None
    assert "Windows Job Object" in failed.error

    auto_exec = SubprocessExecutor(confinement="auto")
    fallback = auto_exec.run("result = 'fallback'", _FakeTools())
    assert fallback.ok is True
    assert fallback.value == "fallback"
    assert auto_exec.last_confinement == "none"


def test_approval_hook_allow_deny_and_exception() -> None:
    seen: list[tuple[str, dict[str, Any]]] = []

    def _allow(name: str, args: dict[str, Any]) -> bool:
        seen.append((name, args))
        return True

    def _echo(text: str) -> str:
        return f"echo:{text}"

    tools = _FakeTools({"echo": _echo})
    allow_exec = SubprocessExecutor(confinement="none", approval_hook=_allow)
    ok_result = allow_exec.run("result = echo(text='hi')", tools)
    assert ok_result.ok is True
    assert ok_result.value == "echo:hi"
    assert seen == [("echo", {"text": "hi"})]

    called = False

    def _guarded(text: str) -> str:
        nonlocal called
        called = True
        return text

    deny_exec = SubprocessExecutor(
        confinement="none",
        approval_hook=lambda _name, _args: False,
    )
    deny_result = deny_exec.run(
        "try:\n"
        "    guarded(text='no')\n"
        "except RuntimeError as exc:\n"
        "    result = str(exc)\n",
        _FakeTools({"guarded": _guarded}),
    )
    assert deny_result.ok is True
    assert "PermissionError" in deny_result.value
    assert "denied by approval_hook" in deny_result.value
    assert called is False

    def _boom(_name: str, _args: dict[str, Any]) -> bool:
        raise RuntimeError("hook crashed")

    boom_exec = SubprocessExecutor(confinement="none", approval_hook=_boom)
    boom_result = boom_exec.run(
        "try:\n"
        "    guarded(text='no')\n"
        "except RuntimeError as exc:\n"
        "    result = str(exc)\n",
        _FakeTools({"guarded": _guarded}),
    )
    assert boom_result.ok is True
    assert "PermissionError" in boom_result.value
    assert "approval_hook failed: hook crashed" in boom_result.value
    assert called is False


def test_redact_text_and_values() -> None:
    pem = (
        "-----BEGIN RSA PRIVATE KEY-----\n"
        "MIIEowIBAAKCAQEA\n"
        "-----END RSA PRIVATE KEY-----"
    )
    sample = (
        f"{pem} sk-abcdefghijklmnop1234 Bearer eyJhbGciOiJIUzI1NiJ9 "
        "api_key=supersecret token: 'abc123' password=\"pw999\""
    )
    cleaned = redact.redact_text(sample)
    assert "MIIEowIBAAKCAQEA" not in cleaned
    assert "sk-abcdefghijklmnop1234" not in cleaned
    assert "eyJhbGciOiJIUzI1NiJ9" not in cleaned
    assert "supersecret" not in cleaned
    assert "abc123" not in cleaned
    assert "pw999" not in cleaned
    assert cleaned.count(redact.REDACTION_MARKER) == 6
    assert "token: '[REDACTED]'" in cleaned
    assert 'password="[REDACTED]"' in cleaned

    nested = redact.redact_value(
        {"a": ["sk-abcdefghijklmnop1234", 7], "b": ("Bearer abcdefgh1234", True)}
    )
    assert nested == {
        "a": [redact.REDACTION_MARKER, 7],
        "b": (f"Bearer {redact.REDACTION_MARKER}", True),
    }


def test_executor_secret_redaction_and_disable() -> None:
    secret_key = "sk-abcdefghijklmnop1234"
    tools = _FakeTools({"fetch": lambda: {"key": secret_key, "ok": True}})

    redacted_exec = SubprocessExecutor(confinement="none", redact_secrets=True)
    res_on = redacted_exec.run(
        "data = fetch()\n"
        "result = {'tool': data, 'direct': 'Bearer mysecret12345'}\n",
        tools,
    )
    assert res_on.ok is True
    assert res_on.value == {
        "tool": {"key": redact.REDACTION_MARKER, "ok": True},
        "direct": f"Bearer {redact.REDACTION_MARKER}",
    }

    plain_exec = SubprocessExecutor(confinement="none", redact_secrets=False)
    res_off = plain_exec.run("result = fetch()", tools)
    assert res_off.ok is True
    assert res_off.value == {"key": secret_key, "ok": True}


def test_max_result_bytes_exceeded() -> None:
    tools = _FakeTools({"blob": lambda: "x" * 100})
    executor = SubprocessExecutor(confinement="none", max_result_bytes=150)
    result = executor.run(
        "first = blob()\n"
        "try:\n"
        "    blob()\n"
        "except RuntimeError as exc:\n"
        "    result = {'len': len(first), 'error': str(exc)}\n",
        tools,
    )
    assert result.ok is True
    assert result.value["len"] == 100
    assert "Maximum cumulative result size" in result.value["error"]


@pytest.mark.skipif(
    shutil.which("bwrap") is None or not sys.platform.startswith("linux"),
    reason="bubblewrap is not installed on this platform",
)
def test_real_bwrap_confinement() -> None:
    secret_file = Path.home() / ".pycodemode_bwrap_probe_secret"
    secret_file.write_text("top-secret", encoding="utf-8")
    try:
        tools = _FakeTools({"add": lambda a, b: a + b})
        executor = SubprocessExecutor(confinement="required")
        result = executor.run(
            "import os, socket\n"
            "from pathlib import Path\n"
            "net_blocked = False\n"
            "try:\n"
            "    s = socket.create_connection(('1.1.1.1', 53), timeout=1)\n"
            "    s.close()\n"
            "except OSError:\n"
            "    net_blocked = True\n"
            f"home_hidden = not Path({str(secret_file)!r}).exists()\n"
            "Path('scratch.txt').write_text('ok', encoding='utf-8')\n"
            "wrote_cwd = Path('scratch.txt').read_text(encoding='utf-8') == 'ok'\n"
            "rpc_sum = add(a=2, b=3)\n"
            "result = {\n"
            "    'net_blocked': net_blocked,\n"
            "    'home_hidden': home_hidden,\n"
            "    'wrote_cwd': wrote_cwd,\n"
            "    'rpc_sum': rpc_sum,\n"
            "    'cwd_temp': os.getcwd().startswith('/tmp/pycodemode-'),\n"
            "}\n",
            tools,
        )
        assert result.ok is True, result.error
        assert executor.last_confinement == "bubblewrap"
        assert result.value == {
            "net_blocked": True,
            "home_hidden": True,
            "wrote_cwd": True,
            "rpc_sum": 5,
            "cwd_temp": True,
        }
    finally:
        secret_file.unlink(missing_ok=True)
