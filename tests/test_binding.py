import inspect
import sys
from dataclasses import dataclass
from types import ModuleType
from typing import Any, TypedDict
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from pycodemode import (
    BindingError,
    BoundTools,
    ConnectionFailedError,
    GenerationResult,
    PyCodeModeError,
    ToolCallError,
    bind_from_command,
    bind_from_url,
    bind_module,
    bind_source,
)
from pycodemode.runtime import (
    BoundTools as RuntimeBoundTools,
    bind_from_command as runtime_bind_from_command,
    bind_from_url as runtime_bind_from_url,
    bind_module as runtime_bind_module,
    bind_source as runtime_bind_source,
)


@dataclass
class FakeResult:
    """
    Minimal tool result matching the generated code expectations.
    """

    content: list[Any]
    structured_content: Any = None


class FakeClient:
    """
    Records calls to call_tool without opening a real MCP connection.
    """

    def __init__(self, result: FakeResult | None = None) -> None:
        self.result = result or FakeResult(content=["ok"])
        self.calls: list[tuple[str, dict[str, Any]]] = []


    async def call_tool(
        self, name: str, arguments: dict[str, Any]
    ) -> FakeResult:
        """
        Record the invocation and return the configured result.
        """
        self.calls.append((name, arguments))
        return self.result


def _make_fake_module() -> tuple[ModuleType, list[tuple[Any, str, Any]]]:
    """
    Build a fake generated module with two tools, a TypedDict and a helper.
    """
    calls: list[tuple[Any, str, Any]] = []
    module = ModuleType("fake_generated")

    class Item(TypedDict):
        name: str

    async def first(client: Any, *, path: str) -> str:
        """
        First tool docstring.
        """
        calls.append((client, "first", path))
        return f"first:{path}"

    async def second(client: Any, *, count: int = 1) -> int:
        """
        Second tool docstring.
        """
        calls.append((client, "second", count))
        return count

    async def helper_not_in_all(client: Any) -> None:
        return None

    module.Item = Item
    module.first = first
    module.second = second
    module.helper_not_in_all = helper_not_in_all
    module.__all__ = ["Item", "first", "second"]
    return module, calls


def _async_cm(value: Any) -> MagicMock:
    """
    Build a mock async context manager yielding ``value``.
    """
    manager = MagicMock()
    manager.__aenter__ = AsyncMock(return_value=value)
    manager.__aexit__ = AsyncMock(return_value=False)
    return manager


def test_exports_and_exception_hierarchy():
    """
    Public exports match between pycodemode and pycodemode.runtime.
    """
    assert issubclass(BindingError, PyCodeModeError)
    assert BoundTools is RuntimeBoundTools
    assert bind_module is runtime_bind_module
    assert bind_source is runtime_bind_source
    assert bind_from_command is runtime_bind_from_command
    assert bind_from_url is runtime_bind_from_url


async def test_bind_module_namespace_introspection_and_immutability():
    """
    bind_module binds only async client-first functions in __all__ order,
    preserves metadata without client in signature and is immutable.
    """
    module, calls = _make_fake_module()
    client = FakeClient()

    tools = bind_module(module, client)

    assert tools.names() == ("first", "second")
    assert len(tools) == 2
    assert "first" in tools
    assert "Item" not in tools
    assert "helper_not_in_all" not in tools
    assert repr(tools) == "BoundTools(['first', 'second'])"

    assert await tools.first(path=".") == "first:."
    assert await tools["second"](count=3) == 3
    assert calls == [(client, "first", "."), (client, "second", 3)]

    assert tools.first.__name__ == "first"
    assert tools.first.__doc__ is not None
    assert "First tool docstring." in tools.first.__doc__
    sig = inspect.signature(tools.first)
    assert "client" not in sig.parameters
    assert list(sig.parameters.keys()) == ["path"]

    with pytest.raises(AttributeError):
        _ = tools.missing
    with pytest.raises(KeyError):
        _ = tools["missing"]
    with pytest.raises(AttributeError):
        tools.first = lambda: None
    with pytest.raises(AttributeError):
        del tools.first

    as_dict = tools.as_dict()
    assert list(as_dict.keys()) == ["first", "second"]
    as_dict["extra"] = lambda: None
    assert "extra" not in tools


async def test_bind_module_propagates_tool_call_error():
    """
    ToolCallError raised inside a bound tool propagates unwrapped.
    """
    module = ModuleType("err_mod")

    async def boom(client: Any) -> None:
        raise ToolCallError("tool broke")

    module.boom = boom
    module.__all__ = ["boom"]

    tools = bind_module(module, FakeClient())
    with pytest.raises(ToolCallError, match="tool broke"):
        await tools.boom()


def test_bind_module_errors_and_empty_module():
    """
    Missing __all__ or bad first parameter raises BindingError; empty __all__ is valid.
    """
    no_all = ModuleType("no_all")
    with pytest.raises(BindingError, match="__all__"):
        bind_module(no_all, FakeClient())

    bad_sig = ModuleType("bad_sig")

    async def wrong(target: Any) -> None:
        return None

    bad_sig.wrong = wrong
    bad_sig.__all__ = ["wrong"]
    with pytest.raises(BindingError, match="wrong"):
        bind_module(bad_sig, FakeClient())

    empty = ModuleType("empty")
    empty.__all__ = []
    tools = bind_module(empty, FakeClient())
    assert len(tools) == 0
    assert tools.names() == ()


async def test_bind_source_end_to_end_and_isolation():
    """
    bind_source executes generated source without polluting sys.modules.
    """
    source = (
        "from __future__ import annotations\n"
        "from typing import Any\n"
        "from pycodemode import Client\n"
        "__all__ = ['read_item']\n"
        "async def read_item(client: Client, *, item_id: str) -> Any:\n"
        "    \"\"\"\n    Read an item.\n    \"\"\"\n"
        "    return await client.call_tool('readItem', {'item_id': item_id})\n"
    )
    client = FakeClient(FakeResult(content=["data"]))

    tools = bind_source(source, client, module_name="temp_binding_test")
    second = bind_source(source, client, module_name="temp_binding_test")

    assert "temp_binding_test" not in sys.modules
    assert tools.names() == ("read_item",)
    assert second.names() == ("read_item",)
    result = await tools.read_item(item_id="abc")
    assert result.content == ["data"]
    assert client.calls == [("readItem", {"item_id": "abc"})]


def test_bind_source_compile_and_exec_errors():
    """
    Syntax errors and runtime errors during module load raise BindingError.
    """
    with pytest.raises(BindingError, match="Failed to load"):
        bind_source("def broken(:\n", FakeClient())

    with pytest.raises(BindingError, match="boom"):
        bind_source("raise RuntimeError('boom')\n", FakeClient())


async def test_bind_from_command_and_url_lifecycle():
    """
    bind_from_command and bind_from_url keep the client open inside the block
    and close it on both normal and exceptional exit.
    """
    source = (
        "from typing import Any\n"
        "__all__ = ['ping']\n"
        "async def ping(client: Any) -> Any:\n"
        "    return await client.call_tool('ping', {})\n"
    )
    fake_client = FakeClient()
    fake_gen = GenerationResult(source=source, tool_names=("ping",), path=None)
    cmd_manager = _async_cm(fake_client)
    url_manager = _async_cm(fake_client)

    with (
        patch(
            "pycodemode.runtime.binding.Client.from_command",
            return_value=cmd_manager,
        ) as from_command,
        patch(
            "pycodemode.runtime.binding.generate_from_client",
            new=AsyncMock(return_value=fake_gen),
        ),
    ):
        async with bind_from_command(
            "npx", ["-y", "srv"], env={"K": "V"}, cwd="/tmp", timeout=5.0
        ) as tools:
            cmd_manager.__aexit__.assert_not_awaited()
            await tools.ping()

    from_command.assert_called_once_with(
        "npx", ["-y", "srv"], env={"K": "V"}, cwd="/tmp", timeout=5.0
    )
    cmd_manager.__aexit__.assert_awaited_once()
    assert fake_client.calls == [("ping", {})]

    with (
        patch(
            "pycodemode.runtime.binding.Client.from_url",
            return_value=url_manager,
        ) as from_url,
        patch(
            "pycodemode.runtime.binding.generate_from_client",
            new=AsyncMock(return_value=fake_gen),
        ),
    ):
        with pytest.raises(ToolCallError, match="denied"):
            async with bind_from_url(
                "https://example.com/mcp",
                headers={"Authorization": "Bearer x"},
                timeout=7.0,
            ) as tools:
                url_manager.__aexit__.assert_not_awaited()
                raise ToolCallError("denied")

    from_url.assert_called_once_with(
        "https://example.com/mcp",
        headers={"Authorization": "Bearer x"},
        timeout=7.0,
    )
    url_manager.__aexit__.assert_awaited_once()


async def test_bind_from_command_propagates_connection_error():
    """
    ConnectionFailedError while connecting propagates unwrapped.
    """
    failing = _async_cm(None)
    failing.__aenter__ = AsyncMock(side_effect=ConnectionFailedError("nope"))

    with patch(
        "pycodemode.runtime.binding.Client.from_command",
        return_value=failing,
    ):
        with pytest.raises(ConnectionFailedError, match="nope"):
            async with bind_from_command("npx"):
                pass
