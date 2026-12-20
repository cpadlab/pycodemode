import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import httpx2
import pytest
from mcp.shared.exceptions import MCPError
from mcp.types import CallToolResult, TextContent, Tool

from pycodemode.client import Client
from pycodemode.exceptions import ConnectionFailedError, ToolCallError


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
        async with Client.from_command(
            "npx", ["-y", "server"], env={"API_KEY": "x"}, cwd="/tmp"
        ) as client:
            assert isinstance(client, Client)

    params = stdio.call_args.args[0]
    assert params.command == "npx"
    assert params.args == ["-y", "server"]
    assert params.env == {"API_KEY": "x"}
    assert params.cwd == "/tmp"
    session_class.assert_called_once_with(
        "read", "write", read_timeout_seconds=30.0
    )
    session.initialize.assert_awaited_once_with()


async def test_from_command_defaults(session):
    """
    Connecting by command without options uses empty defaults.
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

    params = stdio.call_args.args[0]
    assert params.args == []
    assert params.env is None
    assert params.cwd is None


async def test_from_url_connects_and_initializes(session):
    """
    Connecting by URL opens streamable HTTP, closes the client and uses a long read timeout.
    """
    http_client = MagicMock()
    http_manager = async_context_manager(http_client)
    with (
        patch(
            "pycodemode.client.httpx2.AsyncClient",
            return_value=http_manager,
        ) as http_client_class,
        patch(
            "pycodemode.client.streamable_http_client",
            return_value=async_context_manager(("read", "write")),
        ) as http,
        patch(
            "pycodemode.client.ClientSession",
            return_value=async_context_manager(session),
        ) as session_class,
    ):
        async with Client.from_url(
            "https://example.com/mcp",
            headers={"Authorization": "Bearer token"},
        ) as client:
            assert isinstance(client, Client)
            http_manager.__aexit__.assert_not_awaited()

    assert http_client_class.call_args.kwargs["headers"] == {
        "Authorization": "Bearer token"
    }
    assert http_client_class.call_args.kwargs["timeout"] == httpx2.Timeout(
        30.0, read=300.0
    )
    http_manager.__aexit__.assert_awaited_once()
    http.assert_called_once_with(
        "https://example.com/mcp",
        http_client=http_client,
    )
    session_class.assert_called_once_with(
        "read", "write", read_timeout_seconds=30.0
    )
    session.initialize.assert_awaited_once_with()


async def test_from_url_defaults(session):
    """
    Connecting by URL without headers passes no headers.
    """
    http_manager = async_context_manager(MagicMock())
    with (
        patch(
            "pycodemode.client.httpx2.AsyncClient",
            return_value=http_manager,
        ) as http_client_class,
        patch(
            "pycodemode.client.streamable_http_client",
            return_value=async_context_manager(("read", "write")),
        ),
        patch(
            "pycodemode.client.ClientSession",
            return_value=async_context_manager(session),
        ),
    ):
        async with Client.from_url("https://example.com/mcp"):
            pass

    assert http_client_class.call_args.kwargs["headers"] is None
    http_manager.__aexit__.assert_awaited_once()


async def test_connection_failure_is_wrapped(session):
    """
    A handshake failure inside an exception group surfaces unwrapped.
    """
    session.initialize = AsyncMock(
        side_effect=ExceptionGroup("group", [ValueError("boom")])
    )
    with (
        patch(
            "pycodemode.client.stdio_client",
            return_value=async_context_manager(("read", "write")),
        ),
        patch(
            "pycodemode.client.ClientSession",
            return_value=async_context_manager(session),
        ),
    ):
        with pytest.raises(ConnectionFailedError, match="boom"):
            async with Client.from_command("npx"):
                pass


async def test_list_tools_follows_pagination():
    """
    Listing tools follows the cursor until the last page.
    """
    first = Tool(name="one", description="One", inputSchema={})
    second = Tool(name="two", description="Two", inputSchema={})
    session = MagicMock()
    session.list_tools = AsyncMock(
        side_effect=[
            MagicMock(tools=[first], next_cursor="page-2"),
            MagicMock(tools=[second], next_cursor=None),
        ]
    )

    result = await Client(session).list_tools()

    assert result == [first, second]
    assert session.list_tools.await_count == 2
    assert session.list_tools.await_args_list[0].kwargs == {"params": None}
    params = session.list_tools.await_args_list[1].kwargs["params"]
    assert params.cursor == "page-2"


async def test_list_tools_failure_is_wrapped():
    """
    A listing failure surfaces as ConnectionFailedError.
    """
    session = MagicMock()
    session.list_tools = AsyncMock(side_effect=RuntimeError("down"))

    with pytest.raises(ConnectionFailedError, match="down"):
        await Client(session).list_tools()


async def test_call_tool_returns_result():
    """
    Calling a tool returns the full result on success.
    """
    expected = CallToolResult(
        content=[TextContent(type="text", text="ok")],
        structured_content={"value": 1},
        is_error=False,
    )
    session = MagicMock()
    session.call_tool = AsyncMock(return_value=expected)

    result = await Client(session).call_tool("ping", {"x": 1})

    assert result is expected
    session.call_tool.assert_awaited_once_with(
        "ping", {"x": 1}, read_timeout_seconds=None
    )


async def test_call_tool_without_arguments():
    """
    Calling a tool without arguments passes None to the session.
    """
    expected = CallToolResult(content=[], is_error=False)
    session = MagicMock()
    session.call_tool = AsyncMock(return_value=expected)

    result = await Client(session).call_tool("ping")

    assert result is expected
    session.call_tool.assert_awaited_once_with(
        "ping", None, read_timeout_seconds=None
    )


async def test_call_tool_error_result_raises():
    """
    An error result raises ToolCallError keeping the server result.
    """
    error_result = CallToolResult(
        content=[TextContent(type="text", text="it broke")],
        structured_content={"code": "E_BROKEN"},
        is_error=True,
    )
    session = MagicMock()
    session.call_tool = AsyncMock(return_value=error_result)

    with pytest.raises(ToolCallError, match="it broke") as exc_info:
        await Client(session).call_tool("ping")

    assert exc_info.value.result is error_result


async def test_call_tool_error_without_text_raises():
    """
    An error result without text raises ToolCallError naming the tool and keeping the result.
    """
    error_result = CallToolResult(content=[], is_error=True)
    session = MagicMock()
    session.call_tool = AsyncMock(return_value=error_result)

    with pytest.raises(ToolCallError, match="ping") as exc_info:
        await Client(session).call_tool("ping")

    assert exc_info.value.result is error_result


async def test_call_tool_mcp_error_raises_tool_call_error():
    """
    A protocol MCPError during call_tool surfaces as ToolCallError with no result.
    """
    session = MagicMock()
    session.call_tool = AsyncMock(
        side_effect=MCPError(-32602, "Unknown tool: ping")
    )

    with pytest.raises(ToolCallError, match="Unknown tool: ping") as exc_info:
        await Client(session).call_tool("ping")

    assert exc_info.value.result is None


async def test_call_tool_failure_is_wrapped():
    """
    A transport failure during a call surfaces as ConnectionFailedError.
    """
    session = MagicMock()
    session.call_tool = AsyncMock(
        side_effect=ExceptionGroup("group", [RuntimeError("gone")])
    )

    with pytest.raises(ConnectionFailedError, match="gone"):
        await Client(session).call_tool("ping")


async def test_connection_cancelled_is_not_wrapped(session):
    """
    Cancelling connection setup propagates CancelledError instead of ConnectionFailedError.
    """
    session.initialize = AsyncMock(side_effect=asyncio.CancelledError())
    transport_manager = async_context_manager(("read", "write"))
    with (
        patch(
            "pycodemode.client.stdio_client",
            return_value=transport_manager,
        ),
        patch(
            "pycodemode.client.ClientSession",
            return_value=async_context_manager(session),
        ),
    ):
        with pytest.raises(asyncio.CancelledError):
            async with Client.from_command("npx"):
                pass

    transport_manager.__aexit__.assert_awaited_once()


async def test_list_tools_cancelled_is_not_wrapped():
    """
    Cancelling list_tools propagates CancelledError instead of ConnectionFailedError.
    """
    session = MagicMock()
    session.list_tools = AsyncMock(side_effect=asyncio.CancelledError())

    with pytest.raises(asyncio.CancelledError):
        await Client(session).list_tools()


async def test_call_tool_cancelled_is_not_wrapped():
    """
    Cancelling call_tool propagates CancelledError instead of ConnectionFailedError.
    """
    session = MagicMock()
    session.call_tool = AsyncMock(side_effect=asyncio.CancelledError())

    with pytest.raises(asyncio.CancelledError):
        await Client(session).call_tool("ping")


async def test_list_tools_repeated_cursor_raises():
    """
    A server repeating a pagination cursor raises ConnectionFailedError instead of looping.
    """
    first = Tool(name="one", description="One", inputSchema={})
    session = MagicMock()
    session.list_tools = AsyncMock(
        side_effect=[
            MagicMock(tools=[first], next_cursor="same"),
            MagicMock(tools=[first], next_cursor="same"),
        ]
    )

    with pytest.raises(ConnectionFailedError, match="same"):
        await Client(session).list_tools()

    assert session.list_tools.await_count == 2


async def test_empty_exception_message_includes_type():
    """
    An exception without message text uses its type name in ConnectionFailedError.
    """
    session = MagicMock()
    session.call_tool = AsyncMock(side_effect=TimeoutError())

    with pytest.raises(ConnectionFailedError, match="TimeoutError"):
        await Client(session).call_tool("ping")


def _wrapping_transport(extra_error=None):
    """
    Build a transport whose __aexit__ wraps the body exception in nested groups.
    """
    class WrappingTransport:
        async def __aenter__(self):
            return ("read", "write")


        async def __aexit__(self, exc_type, exc, tb):
            if exc is None:
                return False
            members = [exc] if extra_error is None else [exc, extra_error]
            inner = BaseExceptionGroup("inner", members)
            raise BaseExceptionGroup("outer", [inner]) from None

    return WrappingTransport()


async def test_connect_exit_unwraps_single_tool_call_error(session):
    """
    A ToolCallError wrapped in nested groups on exit is re-raised directly.
    """
    with (
        patch(
            "pycodemode.client.stdio_client",
            return_value=_wrapping_transport(),
        ),
        patch(
            "pycodemode.client.ClientSession",
            return_value=async_context_manager(session),
        ),
    ):
        with pytest.raises(ToolCallError, match="denied"):
            async with Client.from_command("npx"):
                raise ToolCallError("denied")


async def test_connect_exit_unwraps_single_user_exception(session):
    """
    A user ValueError wrapped in nested groups on exit propagates unwrapped.
    """
    with (
        patch(
            "pycodemode.client.stdio_client",
            return_value=_wrapping_transport(),
        ),
        patch(
            "pycodemode.client.ClientSession",
            return_value=async_context_manager(session),
        ),
    ):
        with pytest.raises(ValueError, match="bad input"):
            async with Client.from_command("npx"):
                raise ValueError("bad input")


async def test_connect_exit_preserves_multi_exception_group(session):
    """
    A group containing multiple distinct exceptions propagates as a group.
    """
    with (
        patch(
            "pycodemode.client.stdio_client",
            return_value=_wrapping_transport(extra_error=RuntimeError("second")),
        ),
        patch(
            "pycodemode.client.ClientSession",
            return_value=async_context_manager(session),
        ),
    ):
        with pytest.raises(ExceptionGroup) as exc_info:
            async with Client.from_command("npx"):
                raise ValueError("first")

    inner = exc_info.value.exceptions[0]
    assert isinstance(inner, ExceptionGroup)
    assert len(inner.exceptions) == 2


async def test_connect_exit_unwraps_single_cancelled_error(session):
    """
    A CancelledError wrapped in nested groups on exit propagates as CancelledError.
    """
    with (
        patch(
            "pycodemode.client.stdio_client",
            return_value=_wrapping_transport(),
        ),
        patch(
            "pycodemode.client.ClientSession",
            return_value=async_context_manager(session),
        ),
    ):
        with pytest.raises(asyncio.CancelledError):
            async with Client.from_command("npx"):
                raise asyncio.CancelledError()