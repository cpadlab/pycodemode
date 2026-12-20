import functools
import inspect
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping
from contextlib import asynccontextmanager
from types import ModuleType
from typing import Any

from pycodemode.client import DEFAULT_TIMEOUT_SECONDS, Client
from pycodemode.exceptions import BindingError
from pycodemode.generator import generate_from_client


class BoundTools:
    """
    Read-only namespace of async tool functions bound to a live MCP client.

    Supports attribute access (``tools.read_file``), mapping access
    (``tools["read_file"]``), membership tests, ``len()`` and ``as_dict()``.
    Mutation via attribute assignment or deletion is rejected.

    Attributes:
        _tools: Internal mapping of tool names to bound async callables.
    """

    def __init__(
        self, tools: Mapping[str, Callable[..., Awaitable[Any]]]
    ) -> None:
        """
        Store a copy of the bound tool mapping.

        Args:
            tools: Ordered mapping of Python tool names to bound callables.
        """
        object.__setattr__(self, "_tools", dict(tools))


    def __getattr__(self, name: str) -> Any:
        """
        Return a bound tool by attribute name.

        Args:
            name: Python name of the bound tool.

        Returns:
            The bound async callable.

        Raises:
            AttributeError: If no tool with that name is bound.
        """
        tools: dict[str, Callable[..., Awaitable[Any]]] = self._tools
        if name in tools:
            return tools[name]
        raise AttributeError(f"BoundTools has no tool named {name!r}")


    def __setattr__(self, name: str, value: Any) -> None:
        """
        Reject attribute assignment to keep the namespace immutable.

        Args:
            name: Attribute name.
            value: Attempted value.

        Raises:
            AttributeError: Always raised.
        """
        raise AttributeError("BoundTools is immutable")


    def __delattr__(self, name: str) -> None:
        """
        Reject attribute deletion to keep the namespace immutable.

        Args:
            name: Attribute name.

        Raises:
            AttributeError: Always raised.
        """
        raise AttributeError("BoundTools is immutable")


    def __getitem__(self, name: str) -> Callable[..., Awaitable[Any]]:
        """
        Return a bound tool by key.

        Args:
            name: Python name of the bound tool.

        Returns:
            The bound async callable.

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


    def as_dict(self) -> dict[str, Callable[..., Awaitable[Any]]]:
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
            String representation without exposing the underlying client.
        """
        return f"BoundTools({list(self._tools.keys())!r})"


def _bind_function(
    func: Callable[..., Awaitable[Any]],
    client: Client,
) -> Callable[..., Awaitable[Any]]:
    """
    Wrap a generated async tool function with ``client`` pre-bound.

    Preserves the function's name, docstring and annotations while removing
    the leading ``client`` parameter from its inspectable ``__signature__``.

    Args:
        func: Generated async tool function expecting ``client`` first.
        client: Live MCP client instance to pass on every call.

    Returns:
        An async callable forwarding all remaining arguments to ``func``.
    """
    signature = inspect.signature(func)
    params = list(signature.parameters.values())[1:]

    @functools.wraps(func)
    async def bound(*args: Any, **kwargs: Any) -> Any:
        return await func(client, *args, **kwargs)

    bound.__signature__ = signature.replace(parameters=params)
    return bound


def bind_module(module: ModuleType, client: Client) -> BoundTools:
    """
    Bind every async tool declared in a generated module's ``__all__``.

    Args:
        module: Imported module generated by pycodemode.
        client: Live MCP client to bind to each tool function.

    Returns:
        Immutable ``BoundTools`` namespace containing only the bound tools
        in the order declared by ``module.__all__``.

    Raises:
        BindingError: If the module lacks ``__all__`` or lists an async
            function whose first parameter is not named ``client``.
    """
    raw_all = getattr(module, "__all__", None)
    if raw_all is None:
        raise BindingError(
            f"Module {module.__name__!r} does not define __all__"
        )

    bound: dict[str, Callable[..., Awaitable[Any]]] = {}
    for name in raw_all:
        attr = getattr(module, name, None)
        if not inspect.iscoroutinefunction(attr):
            continue
        params = list(inspect.signature(attr).parameters.values())
        if not params or params[0].name != "client":
            raise BindingError(
                f"Async function {name!r} in __all__ must accept 'client' "
                f"as its first parameter"
            )
        bound[name] = _bind_function(attr, client)

    return BoundTools(bound)


def bind_source(
    source: str,
    client: Client,
    *,
    module_name: str = "pycodemode_generated",
) -> BoundTools:
    """
    Compile and load generated Python source in an isolated module and bind it.

    Security notice: this function executes ``source`` directly with ``exec``
    and performs no validation or sandboxing. Only pass trusted source code
    produced by the pycodemode generator, never untrusted input.

    The temporary module is never registered in ``sys.modules``, so repeated
    calls with the same ``module_name`` stay isolated and do not pollute
    global import state.

    Args:
        source: Python source code of a module generated by pycodemode.
        client: Live MCP client to bind to each tool function.
        module_name: Logical name used for the module and tracebacks.

    Returns:
        Immutable ``BoundTools`` namespace containing the bound tools.

    Raises:
        BindingError: If the source fails to compile, raises while loading,
            or cannot be bound to ``client``.
    """
    try:
        code = compile(source, f"<{module_name}>", "exec")
        module = ModuleType(module_name)
        exec(code, module.__dict__)
    except Exception as error:
        raise BindingError(
            f"Failed to load generated module {module_name!r}: {error}"
        ) from error
    return bind_module(module, client)


@asynccontextmanager
async def bind_from_command(
    command: str,
    args: list[str] | None = None,
    *,
    env: Mapping[str, str] | None = None,
    cwd: str | None = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
) -> AsyncGenerator[BoundTools, None]:
    """
    Connect to a local stdio MCP server, generate its module and bind its tools.

    Keeps the client connection open for the duration of the ``async with``
    block and closes it on exit, including when the body raises.

    Args:
        command: Executable used to start the MCP server.
        args: Arguments passed to the executable.
        env: Extra environment variables for the subprocess.
        cwd: Working directory for the subprocess.
        timeout: Seconds to wait for server responses.

    Yields:
        A ``BoundTools`` namespace backed by the live client connection.

    Raises:
        ConnectionFailedError: If connecting or listing tools fails.
        BindingError: If the generated module cannot be bound.
    """
    async with Client.from_command(
        command,
        args,
        env=env,
        cwd=cwd,
        timeout=timeout,
    ) as client:
        result = await generate_from_client(client)
        yield bind_source(result.source, client)


@asynccontextmanager
async def bind_from_url(
    url: str,
    *,
    headers: Mapping[str, str] | None = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
) -> AsyncGenerator[BoundTools, None]:
    """
    Connect to a remote MCP server over HTTP, generate its module and bind it.

    Keeps the client connection open for the duration of the ``async with``
    block and closes it on exit, including when the body raises.

    Args:
        url: MCP endpoint URL of the remote server.
        headers: Extra HTTP headers sent with every request.
        timeout: Seconds to wait for server responses.

    Yields:
        A ``BoundTools`` namespace backed by the live client connection.

    Raises:
        ConnectionFailedError: If connecting or listing tools fails.
        BindingError: If the generated module cannot be bound.
    """
    async with Client.from_url(
        url,
        headers=headers,
        timeout=timeout,
    ) as client:
        result = await generate_from_client(client)
        yield bind_source(result.source, client)
