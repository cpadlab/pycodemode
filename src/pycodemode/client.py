from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client
from mcp.types import Tool


class Client:
    """
    Thin wrapper around an initialized MCP client session.

    Instances are not created directly. Use the ``from_command`` or
    ``from_url`` async context managers, which open the transport,
    initialize the session and close everything on exit.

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
    async def from_command(
        cls, command: str, args: list[str] | None = None
    ) -> AsyncGenerator["Client", None]:
        """
        Connect to a local MCP server launched as a subprocess over stdio.

        Args:
            command: Executable used to start the MCP server,
                for example ``"npx"`` or ``"uvx"``.
            args: Arguments passed to the executable, for example
                ``["-y", "@modelcontextprotocol/server-filesystem", "."]``.
                Defaults to no arguments.

        Yields:
            A connected client ready to list the server tools. The
            subprocess and the session are closed when the context exits.

        Raises:
            FileNotFoundError: If ``command`` does not exist or is not
                available on the system PATH.
            McpError: If the server fails the initialization handshake.
        """
        params = StdioServerParameters(command=command, args=args or [])
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                yield cls(session)


    @classmethod
    @asynccontextmanager
    async def from_url(cls, url: str) -> AsyncGenerator["Client", None]:
        """
        Connect to a remote MCP server over streamable HTTP.

        Args:
            url: MCP endpoint URL of the remote server,
                for example ``"https://example.com/mcp"``.

        Yields:
            A connected client ready to list the server tools. The
            connection and the session are closed when the context exits.

        Raises:
            httpx.HTTPError: If the endpoint cannot be reached or
                answers with an HTTP error status.
            McpError: If the server fails the initialization handshake.
        """
        async with streamable_http_client(url) as (read, write, _):
            async with ClientSession(read, write) as session:
                await session.initialize()
                yield cls(session)


    async def list_tools(self) -> list[Tool]:
        """
        Return every tool exposed by the connected MCP server.

        Returns:
            The tools reported by the server, each with its name,
            description and JSON Schema input definition, in the
            order returned by the server.

        Raises:
            McpError: If the server rejects the request or the
                session is no longer connected.
        """
        result = await self._session.list_tools()
        return result.tools