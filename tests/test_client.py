from unittest.mock import AsyncMock, MagicMock, patch
import pytest
from mcp.types import Tool

from pycodemode.client import Client


def async_context_manager(value):
    """
    Build a mock usable as an async context manager.

    Args:
        value: Object yielded when entering the context.

    Returns:
        A MagicMock whose ``__aenter__`` resolves to ``value`` and
        whose ``__aexit__`` resolves to ``False``.
    """
    manager = MagicMock()
    manager.__aenter__ = AsyncMock(return_value=value)
    manager.__aexit__ = AsyncMock(return_value=False)
    return manager


@pytest.fixture
def session():
    """
    Provide a mocked MCP session with an async initialize method.

    Returns:
        A MagicMock session ready to be returned by ClientSession.
    """
    mock = MagicMock()
    mock.initialize = AsyncMock()
    return mock


async def test_from_command_connects_and_initializes(session):
    """
    Connecting by command opens stdio, initializes and yields a client.
    """
    with (
        patch(
            "pycodemode.client.stdio_client",
            return_value=async_context_manager(("read", "write")),
        ) as stdio,
        patch(
            "pycodemode.client.ClientSession",
            return_value=async_context_manager(session),
        ) as session_class,
    ):
        async with Client.from_command("npx", ["-y", "server"]) as client:
            assert isinstance(client, Client)

    params = stdio.call_args.args[0]
    assert params.command == "npx"
    assert params.args == ["-y", "server"]
    session_class.assert_called_once_with("read", "write")
    session.initialize.assert_awaited_once_with()


async def test_from_command_defaults_to_no_args(session):
    """
    Connecting by command without args passes an empty argument list.
    """
    with (
        patch(
            "pycodemode.client.stdio_client",
            return_value=async_context_manager(("read", "write")),
        ) as stdio,
        patch(
            "pycodemode.client.ClientSession",
            return_value=async_context_manager(session),
        ),
    ):
        async with Client.from_command("uvx"):
            pass

    assert stdio.call_args.args[0].args == []


async def test_from_url_connects_and_initializes(session):
    """
    Connecting by URL opens streamable HTTP, initializes and yields a client.
    """
    with (
        patch(
            "pycodemode.client.streamable_http_client",
            return_value=async_context_manager(("read", "write", "callback")),
        ) as http,
        patch(
            "pycodemode.client.ClientSession",
            return_value=async_context_manager(session),
        ) as session_class,
    ):
        async with Client.from_url("https://example.com/mcp") as client:
            assert isinstance(client, Client)

    http.assert_called_once_with("https://example.com/mcp")
    session_class.assert_called_once_with("read", "write")
    session.initialize.assert_awaited_once_with()


async def test_list_tools_returns_server_tools():
    """
    Listing tools returns exactly the tools reported by the session.
    """
    tools = [
        Tool(name="read_file", description="Read a file", inputSchema={}),
        Tool(name="write_file", description="Write a file", inputSchema={}),
    ]
    session = MagicMock()
    session.list_tools = AsyncMock(return_value=MagicMock(tools=tools))

    client = Client(session)
    result = await client.list_tools()

    assert result == tools
    session.list_tools.assert_awaited_once_with()