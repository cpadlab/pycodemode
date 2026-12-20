import asyncio
import functools
import inspect
import threading
from collections.abc import Awaitable, Callable, Iterator, Mapping
from contextlib import AbstractAsyncContextManager, contextmanager
from typing import Any

from pycodemode.client import DEFAULT_TIMEOUT_SECONDS
from pycodemode.exceptions import BindingError
from pycodemode.runtime.binding import (
    BoundTools,
    bind_from_command,
    bind_from_url,
)


class SyncBoundTools:
    """
    Read-only namespace of synchronous tool functions backed by a live MCP loop.

    Mirrors ``BoundTools`` for callers outside ``asyncio``: each function
    blocks until the server responds and returns the result directly.

    Attributes:
        _tools: Internal mapping of tool names to synchronous callables.
    """

    def __init__(self, tools: Mapping[str, Callable[..., Any]]) -> None:
        """
        Store a copy of the bound synchronous tool mapping.

        Args:
            tools: Ordered mapping of Python tool names to callables.
        """
        object.__setattr__(self, "_tools", dict(tools))


    def __getattr__(self, name: str) -> Any:
        """
        Return a bound tool by attribute name.

        Args:
            name: Python name of the bound tool.

        Returns:
            The bound synchronous callable.

        Raises:
            AttributeError: If no tool with that name is bound.
        """
        tools: dict[str, Callable[..., Any]] = self._tools
        if name in tools:
            return tools[name]
        raise AttributeError(f"SyncBoundTools has no tool named {name!r}")


    def __setattr__(self, name: str, value: Any) -> None:
        """
        Reject attribute assignment to keep the namespace immutable.

        Args:
            name: Attribute name.
            value: Attempted value.

        Raises:
            AttributeError: Always raised.
        """
        raise AttributeError("SyncBoundTools is immutable")


    def __delattr__(self, name: str) -> None:
        """
        Reject attribute deletion to keep the namespace immutable.

        Args:
            name: Attribute name.

        Raises:
            AttributeError: Always raised.
        """
        raise AttributeError("SyncBoundTools is immutable")


    def __getitem__(self, name: str) -> Callable[..., Any]:
        """
        Return a bound tool by key.

        Args:
            name: Python name of the bound tool.

        Returns:
            The bound synchronous callable.

        Raises:
            KeyError: If no tool with that name is bound.
        """
        return self._tools[name]


    def __contains__(self, name: object) -> bool:
        """
        Check whether a tool name exists in this namespace.

        Args:
            name: Candidate tool name.

        Returns:
            True when the name corresponds to a bound tool.
        """
        return name in self._tools


    def __len__(self) -> int:
        """
        Return the number of bound tools.

        Returns:
            Count of bound tools in the namespace.
        """
        return len(self._tools)


    def names(self) -> tuple[str, ...]:
        """
        Return bound tool names in the module's ``__all__`` order.

        Returns:
            Tuple of bound tool names.
        """
        return tuple(self._tools.keys())


    def as_dict(self) -> dict[str, Callable[..., Any]]:
        """
        Return a fresh dictionary mapping tool names to bound callables.

        Returns:
            Copy of the internal tool mapping safe for mutation or ``exec``.
        """
        return dict(self._tools)


    def __repr__(self) -> str:
        """
        Return a concise representation listing the bound tool names.

        Returns:
            String representation without exposing the client or thread.
        """
        return f"SyncBoundTools({list(self._tools.keys())!r})"


class _LoopRunner:
    """
    Runs an async ``BoundTools`` context manager on a dedicated daemon thread.
    """

    def __init__(
        self, manager: AbstractAsyncContextManager[BoundTools]
    ) -> None:
        """
        Prepare the runner without starting the thread yet.

        Args:
            manager: Async context manager yielding a ``BoundTools`` instance.
        """
        self._manager = manager
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stop_event: asyncio.Event | None = None
        self._ready = threading.Event()
        self._lock = threading.Lock()
        self._closed = False
        self._bound_tools: BoundTools | None = None
        self._startup_error: BaseException | None = None
        self._thread = threading.Thread(
            target=self._run,
            name="pycodemode-sync",
            daemon=True,
        )


    def _run(self) -> None:
        """
        Create the event loop and keep the async context open until stopped.
        """
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        try:
            loop.run_until_complete(self._lifecycle())
        finally:
            loop.close()


    async def _lifecycle(self) -> None:
        """
        Enter the async context, signal readiness and wait for shutdown.
        """
        stop_event = asyncio.Event()
        self._stop_event = stop_event
        try:
            async with self._manager as bound_tools:
                self._bound_tools = bound_tools
                self._ready.set()
                await stop_event.wait()
        except BaseException as error:
            self._startup_error = error
            self._ready.set()


    def start(self) -> BoundTools:
        """
        Start the background thread and wait until connected or failed.

        Returns:
            The async ``BoundTools`` opened on the dedicated loop.

        Raises:
            BaseException: Any error raised while opening the context.
        """
        self._thread.start()
        self._ready.wait()
        if self._startup_error is not None:
            self._thread.join()
            raise self._startup_error
        assert self._bound_tools is not None
        return self._bound_tools


    def call(
        self,
        func: Callable[..., Awaitable[Any]],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        """
        Dispatch a bound async tool call to the dedicated loop and wait.

        Args:
            func: Async callable from ``BoundTools``.
            args: Positional arguments.
            kwargs: Keyword arguments.

        Returns:
            The tool call return value.

        Raises:
            BindingError: If the runner has already been closed.
        """
        with self._lock:
            if self._closed or self._loop is None:
                raise BindingError(
                    "SyncBoundTools is closed; cannot call tools outside the context."
                )
            future = asyncio.run_coroutine_threadsafe(
                func(*args, **kwargs), self._loop
            )
        return future.result()


    def close(self) -> None:
        """
        Signal shutdown, close the async context and join the thread.

        Safe to call more than once.
        """
        with self._lock:
            if self._closed:
                return
            self._closed = True
            loop = self._loop
            stop_event = self._stop_event
        if loop is not None and stop_event is not None:
            loop.call_soon_threadsafe(stop_event.set)
        self._thread.join()


def _wrap_sync(
    runner: _LoopRunner, bound_tools: BoundTools
) -> SyncBoundTools:
    """
    Wrap each async function in ``BoundTools`` as a synchronous callable.

    Args:
        runner: Active loop runner owning the live MCP connection.
        bound_tools: Async bound tools returned by ``binding.py``.

    Returns:
        An immutable ``SyncBoundTools`` preserving metadata and signatures.
    """
    wrapped: dict[str, Callable[..., Any]] = {}
    for name in bound_tools.names():
        async_func = bound_tools[name]
        signature = inspect.signature(async_func)

        def _make_wrapper(
            target: Callable[..., Awaitable[Any]],
            sig: inspect.Signature,
        ) -> Callable[..., Any]:
            @functools.wraps(target)
            def synced(*args: Any, **kwargs: Any) -> Any:
                return runner.call(target, args, kwargs)

            synced.__signature__ = sig
            return synced

        wrapped[name] = _make_wrapper(async_func, signature)
    return SyncBoundTools(wrapped)


@contextmanager
def sync_bind_from_command(
    command: str,
    args: list[str] | None = None,
    *,
    env: Mapping[str, str] | None = None,
    cwd: str | None = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
) -> Iterator[SyncBoundTools]:
    """
    Synchronously connect to a local stdio MCP server and yield bound tools.

    Runs the underlying async connection on a dedicated daemon thread for the
    duration of the ``with`` block and shuts it down cleanly on exit.

    Args:
        command: Executable used to start the MCP server.
        args: Arguments passed to the executable.
        env: Extra environment variables for the subprocess.
        cwd: Working directory for the subprocess.
        timeout: Seconds to wait for server responses.

    Yields:
        An immutable ``SyncBoundTools`` namespace backed by the live server.

    Raises:
        ConnectionFailedError: If connecting or listing tools fails.
        BindingError: If the generated module cannot be bound.
    """
    runner = _LoopRunner(
        bind_from_command(
            command,
            args,
            env=env,
            cwd=cwd,
            timeout=timeout,
        )
    )
    bound_tools = runner.start()
    try:
        yield _wrap_sync(runner, bound_tools)
    finally:
        runner.close()


@contextmanager
def sync_bind_from_url(
    url: str,
    *,
    headers: Mapping[str, str] | None = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
) -> Iterator[SyncBoundTools]:
    """
    Synchronously connect to a remote HTTP MCP server and yield bound tools.

    Runs the underlying async connection on a dedicated daemon thread for the
    duration of the ``with`` block and shuts it down cleanly on exit.

    Args:
        url: MCP endpoint URL of the remote server.
        headers: Extra HTTP headers sent with every request.
        timeout: Seconds to wait for server responses.

    Yields:
        An immutable ``SyncBoundTools`` namespace backed by the live server.

    Raises:
        ConnectionFailedError: If connecting or listing tools fails.
        BindingError: If the generated module cannot be bound.
    """
    runner = _LoopRunner(
        bind_from_url(
            url,
            headers=headers,
            timeout=timeout,
        )
    )
    bound_tools = runner.start()
    try:
        yield _wrap_sync(runner, bound_tools)
    finally:
        runner.close()
