from collections.abc import AsyncGenerator, Mapping
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Any

import httpx2
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client
from mcp.shared.exceptions import MCPError
from mcp.types import CallToolResult, PaginatedRequestParams, Tool

from pycodemode.exceptions import ConnectionFailedError, ToolCallError

DEFAULT_TIMEOUT_SECONDS = 30.0
DEFAULT_SSE_READ_TIMEOUT_SECONDS = 300.0


def _unwrap(
    error: BaseException, *, single_only: bool = False
) -> BaseException:
    """
    Extract the root cause from an exception group.

    Args:
        error: Exception raised by the SDK, possibly a
            ``BaseExceptionGroup`` produced by anyio task groups.
        single_only: When ``True``, unwrap a group only while it wraps
            exactly one nested exception, leaving multi-exception groups
            intact.

    Returns:
        The unwrapped root exception, or the original group when
        ``single_only`` is ``True`` and a group holds multiple exceptions.
    """
    if isinstance(error, BaseExceptionGroup) and error.exceptions:
        if single_only and len(error.exceptions) != 1:
            return error
        return _unwrap(error.exceptions[0], single_only=single_only)
    return error


def _describe(error: BaseException) -> str:
    """
    Format an exception as a non-empty error message.

    Args:
        error: Exception instance to describe.

    Returns:
        The exception text when non-empty, otherwise the exception
        class name so error messages are never blank.
    """
    return str(error) or type(error).__name__


class Client:
    """
    Thin wrapper around an initialized MCP client session.

    Instances are not created directly. Use the ``from_command`` or
    ``from_url`` async context managers, which open the transport,
    initialize the session and close everything on exit. The context
    must be entered and exited from the same task.

    Attributes:
        _session: Initialized MCP session used by every operation.
    """


    def __init__(self, session: ClientSession) -> None:
        """
        Store the initialized session used by every operation.

        Args:
            session: MCP session that has already completed the
                initialization handshake with the server.
        """
        self._session = session


    @classmethod
    @asynccontextmanager
    async def _connect(
        cls, transport: Any, timeout: float
    ) -> AsyncGenerator["Client", None]:
        """
        Open a transport, initialize a session and yield a client.

        Args:
            transport: Async context manager yielding the read and
                write streams of an MCP transport.
            timeout: Seconds to wait for any server response before
                giving up.

        Yields:
            A connected client ready to list and call tools.

        Raises:
            ConnectionFailedError: If the transport cannot be opened
                or the server fails the initialization handshake.
        """
        try:
            async with AsyncExitStack() as stack:
                try:
                    streams = await stack.enter_async_context(transport)
                    session = await stack.enter_async_context(
                        ClientSession(
                            streams[0],
                            streams[1],
                            read_timeout_seconds=timeout,
                        )
                    )
                    await session.initialize()
                except Exception as error:
                    cause = _unwrap(error)
                    raise ConnectionFailedError(_describe(cause)) from cause
                yield cls(session)
        except BaseExceptionGroup as group:
            unwrapped = _unwrap(group, single_only=True)
            if not isinstance(unwrapped, BaseExceptionGroup):
                raise unwrapped
            raise


    @classmethod
    @asynccontextmanager
    async def from_command(
        cls,
        command: str,
        args: list[str] | None = None,
        env: Mapping[str, str] | None = None,
        cwd: str | None = None,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
    ) -> AsyncGenerator["Client", None]:
        """
        Connect to a local MCP server launched as a subprocess over stdio.

        Args:
            command: Executable used to start the MCP server,
                for example ``"npx"`` or ``"uvx"``.
            args: Arguments passed to the executable. Defaults to
                no arguments.
            env: Extra environment variables for the subprocess,
                merged over the default inherited subset. Servers
                that need an API key require it here.
            cwd: Working directory for the subprocess. Defaults to
                the current directory.
            timeout: Seconds to wait for any server response.

        Yields:
            A connected client ready to list and call tools. The
            subprocess and the session are closed on exit.

        Raises:
            ConnectionFailedError: If the command does not exist or
                the server fails the initialization handshake.
        """
        params = StdioServerParameters(
            command=command,
            args=args or [],
            env=dict(env) if env else None,
            cwd=cwd,
        )
        async with cls._connect(stdio_client(params), timeout) as client:
            yield client


    @classmethod
    @asynccontextmanager
    async def from_url(
        cls,
        url: str,
        headers: Mapping[str, str] | None = None,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
    ) -> AsyncGenerator["Client", None]:
        """
        Connect to a remote MCP server over streamable HTTP.

        Args:
            url: MCP endpoint URL of the remote server,
                for example ``"https://example.com/mcp"``.
            headers: Extra HTTP headers sent with every request,
                for example an ``Authorization`` bearer token.
            timeout: Seconds to wait for any server response.

        Yields:
            A connected client ready to list and call tools. The
            connection and the session are closed on exit.

        Raises:
            ConnectionFailedError: If the endpoint cannot be reached
                or the server fails the initialization handshake.
        """
        async with httpx2.AsyncClient(
            headers=dict(headers) if headers else None,
            timeout=httpx2.Timeout(
                timeout, read=DEFAULT_SSE_READ_TIMEOUT_SECONDS
            ),
        ) as http_client:
            transport = streamable_http_client(url, http_client=http_client)
            async with cls._connect(transport, timeout) as client:
                yield client


    async def list_tools(self) -> list[Tool]:
        """
        Return every tool exposed by the connected MCP server.

        Follows the pagination cursor until the server reports no
        further pages, so the result is never silently truncated.

        Returns:
            All tools reported by the server, each with its name,
            description and JSON Schema input definition, in the
            order returned by the server.

        Raises:
            ConnectionFailedError: If the server rejects the request,
                repeats a pagination cursor, or the session is no
                longer connected.
        """
        tools: list[Tool] = []
        cursor: str | None = None
        seen_cursors: set[str] = set()
        try:
            while True:
                params = (
                    PaginatedRequestParams(cursor=cursor) if cursor else None
                )
                result = await self._session.list_tools(params=params)
                tools.extend(result.tools)
                cursor = result.next_cursor
                if cursor is None:
                    return tools
                if cursor in seen_cursors:
                    raise ConnectionFailedError(
                        f"Server repeated pagination cursor {cursor!r}"
                    )
                seen_cursors.add(cursor)
        except ConnectionFailedError:
            raise
        except Exception as error:
            cause = _unwrap(error)
            raise ConnectionFailedError(_describe(cause)) from cause


    async def call_tool(
        self,
        name: str,
        arguments: Mapping[str, Any] | None = None,
        timeout: float | None = None,
    ) -> CallToolResult:
        """
        Call a tool on the connected MCP server.

        Args:
            name: Name of the tool to call, as declared by the server.
            arguments: Arguments for the tool, keyed by parameter
                name. Defaults to no arguments.
            timeout: Seconds to wait for this call, overriding the
                session timeout when given.

        Returns:
            The full tool result, including structured content when
            the server provides it.

        Raises:
            ToolCallError: If the tool reports an error result or the
                server rejects the call with an ``MCPError``.
            ConnectionFailedError: If the call cannot be delivered
                or the session is no longer connected.
        """
        try:
            result = await self._session.call_tool(
                name,
                dict(arguments) if arguments else None,
                read_timeout_seconds=timeout,
            )
        except MCPError as error:
            raise ToolCallError(_describe(error)) from error
        except Exception as error:
            cause = _unwrap(error)
            raise ConnectionFailedError(_describe(cause)) from cause

        if isinstance(result, CallToolResult) and result.is_error:
            message = " ".join(
                block.text
                for block in result.content
                if getattr(block, "type", None) == "text"
            )
            raise ToolCallError(
                message or f"Tool {name!r} failed", result=result
            )
        return result