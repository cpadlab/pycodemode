import concurrent.futures
import inspect
import threading
from contextlib import asynccontextmanager
from typing import Any
from unittest.mock import patch

import pytest

from pycodemode import (
    BindingError,
    BoundTools,
    ConnectionFailedError,
    SyncBoundTools,
    ToolCallError,
    sync_bind_from_command,
    sync_bind_from_url,
)
from pycodemode.runtime import (
    SyncBoundTools as RuntimeSyncBoundTools,
    sync_bind_from_command as runtime_sync_bind_from_command,
    sync_bind_from_url as runtime_sync_bind_from_url,
)
from pycodemode.runtime.sync import _LoopRunner


def _make_bound_tools(label: str = "a") -> BoundTools:
    """
    Build a fake async BoundTools namespace for synchronous runtime tests.
    """
    async def echo(*, text: str) -> str:
        """
        Echo the provided text.
        """
        return f"{label}:{text}"

    async def fail() -> None:
        raise ToolCallError(f"{label}:boom")

    echo.__signature__ = inspect.Signature(
        [
            inspect.Parameter(
                "text",
                inspect.Parameter.KEYWORD_ONLY,
                annotation=str,
            )
        ],
        return_annotation=str,
    )
    return BoundTools({"echo": echo, "fail": fail})


def _fake_cm(
    bound: BoundTools | None = None,
    *,
    closed_event: threading.Event | None = None,
    enter_error: BaseException | None = None,
):
    """
    Build an async context manager yielding ``bound`` or raising on enter.
    """
    @asynccontextmanager
    async def manager():
        if enter_error is not None:
            raise enter_error
        try:
            yield bound
        finally:
            if closed_event is not None:
                closed_event.set()

    return manager()


def test_sync_exports():
    """
    Public sync runtime exports match between pycodemode and pycodemode.runtime.
    """
    assert SyncBoundTools is RuntimeSyncBoundTools
    assert sync_bind_from_command is runtime_sync_bind_from_command
    assert sync_bind_from_url is runtime_sync_bind_from_url


def test_sync_bind_from_command_surface_and_metadata():
    """
    sync_bind_from_command returns an immutable SyncBoundTools preserving
    names, docstrings, signatures and forwarding arguments synchronously.
    """
    closed = threading.Event()
    bound = _make_bound_tools("cmd")

    with patch(
        "pycodemode.runtime.sync.bind_from_command",
        return_value=_fake_cm(bound, closed_event=closed),
    ) as fake_bind:
        with sync_bind_from_command(
            "npx", ["-y", "srv"], env={"K": "V"}, cwd="/tmp", timeout=10.0
        ) as tools:
            assert tools.names() == ("echo", "fail")
            assert len(tools) == 2
            assert "echo" in tools
            assert "missing" not in tools
            assert repr(tools) == "SyncBoundTools(['echo', 'fail'])"
            assert tools.echo(text="hi") == "cmd:hi"
            assert tools["echo"](text="there") == "cmd:there"
            assert tools.echo.__name__ == "echo"
            assert tools.echo.__doc__ is not None
            assert "Echo the provided text." in tools.echo.__doc__
            assert list(inspect.signature(tools.echo).parameters.keys()) == ["text"]

            with pytest.raises(AttributeError):
                _ = tools.missing
            with pytest.raises(KeyError):
                _ = tools["missing"]
            with pytest.raises(AttributeError):
                tools.echo = lambda: None
            with pytest.raises(AttributeError):
                del tools.echo

            copied = tools.as_dict()
            copied["extra"] = lambda: None
            assert "extra" not in tools

            with pytest.raises(ToolCallError, match="cmd:boom"):
                tools.fail()

    fake_bind.assert_called_once_with(
        "npx", ["-y", "srv"], env={"K": "V"}, cwd="/tmp", timeout=10.0
    )
    assert closed.is_set()
    with pytest.raises(BindingError, match="closed"):
        tools.echo(text="late")


def test_sync_bind_from_url_exception_exit_and_close():
    """
    Exceptions inside sync_bind_from_url propagate unwrapped and close the loop.
    """
    closed = threading.Event()
    bound = _make_bound_tools("url")

    with patch(
        "pycodemode.runtime.sync.bind_from_url",
        return_value=_fake_cm(bound, closed_event=closed),
    ) as fake_bind:
        with pytest.raises(ValueError, match="user bug"):
            with sync_bind_from_url(
                "https://example.com/mcp",
                headers={"Authorization": "Bearer x"},
                timeout=8.0,
            ) as tools:
                assert tools.echo(text="ok") == "url:ok"
                raise ValueError("user bug")

    fake_bind.assert_called_once_with(
        "https://example.com/mcp",
        headers={"Authorization": "Bearer x"},
        timeout=8.0,
    )
    assert closed.is_set()


def test_sync_startup_error_leaves_no_orphan_thread():
    """
    A ConnectionFailedError during startup propagates unwrapped with no extra thread.
    """
    before = {thread.ident for thread in threading.enumerate()}
    with patch(
        "pycodemode.runtime.sync.bind_from_command",
        return_value=_fake_cm(enter_error=ConnectionFailedError("offline")),
    ):
        with pytest.raises(ConnectionFailedError, match="offline"):
            with sync_bind_from_command("npx"):
                pass

    after = {thread.ident for thread in threading.enumerate()}
    assert after == before


def test_runner_double_close_is_safe():
    """
    Closing the internal loop runner twice is a harmless no-op.
    """
    runner = _LoopRunner(_fake_cm(_make_bound_tools("dbl")))
    runner.start()
    runner.close()
    runner.close()


def test_concurrent_calls_and_independent_contexts():
    """
    Concurrent calls across threads and two simultaneous sync contexts stay isolated.
    """
    with (
        patch(
            "pycodemode.runtime.sync.bind_from_command",
            side_effect=[
                _fake_cm(_make_bound_tools("first")),
                _fake_cm(_make_bound_tools("second")),
            ],
        ),
        sync_bind_from_command("npx", ["one"]) as first,
        sync_bind_from_command("npx", ["two"]) as second,
    ):
        assert first.echo(text="x") == "first:x"
        assert second.echo(text="x") == "second:x"

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futures = [
                pool.submit(first.echo, text=str(i)) for i in range(8)
            ]
            results = [future.result() for future in futures]

        assert results == [f"first:{i}" for i in range(8)]
