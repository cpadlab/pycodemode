from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from mcp.types import Tool as SdkTool

from pycodemode import (
    ConnectionFailedError,
    GenerationResult,
    generate_from_client,
    generate_from_command,
    generate_from_url,
    generate_to_file_from_command,
    generate_to_file_from_url,
    write_module,
)


def async_context_manager(value):
    """
    Build a mock usable as an async context manager.
    """
    manager = MagicMock()
    manager.__aenter__ = AsyncMock(return_value=value)
    manager.__aexit__ = AsyncMock(return_value=False)
    return manager


def make_fake_client(tools=None, error=None):
    """
    Create a fake MCP client returning the supplied SDK tools or raising an error.
    """
    client = MagicMock()
    if error is not None:
        client.list_tools = AsyncMock(side_effect=error)
    else:
        client.list_tools = AsyncMock(return_value=tools or [])
    return client


async def test_generate_from_client_compiles_and_resolves_collisions():
    """
    Generating from a client produces compilable code and resolves name collisions.
    """
    sdk_tools = [
        SdkTool(
            name="readFile",
            description="Read a file.",
            inputSchema={
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        ),
        SdkTool(
            name="read_file",
            description="Second read tool.",
            inputSchema={"type": "object", "properties": {}},
        ),
    ]
    client = make_fake_client(sdk_tools)

    result = await generate_from_client(client)

    assert isinstance(result, GenerationResult)
    assert result.tool_names == ("read_file", "read_file_2")
    assert result.path is None
    compile(result.source, "<generated>", "exec")
    assert (await generate_from_client(client)).source == result.source


async def test_generate_from_client_empty_server():
    """
    A server with no tools produces a valid empty module.
    """
    result = await generate_from_client(make_fake_client([]))

    assert result.tool_names == ()
    assert result.path is None
    namespace = {}
    exec(compile(result.source, "<empty>", "exec"), namespace)
    assert namespace["__all__"] == []


async def test_generate_from_client_propagates_connection_error():
    """
    ConnectionFailedError raised by list_tools propagates unwrapped.
    """
    client = make_fake_client(error=ConnectionFailedError("lost"))

    with pytest.raises(ConnectionFailedError, match="lost"):
        await generate_from_client(client)


async def test_generate_from_command_forwards_arguments():
    """
    generate_from_command forwards command options to Client.from_command.
    """
    client = make_fake_client([SdkTool(name="ping", inputSchema={})])
    with patch(
        "pycodemode.generator.Client.from_command",
        return_value=async_context_manager(client),
    ) as from_command:
        result = await generate_from_command(
            "npx",
            ["-y", "srv"],
            env={"TOKEN": "secret"},
            cwd="/tmp",
            timeout=12.5,
            module_docstring="Custom docs.",
        )

    from_command.assert_called_once_with(
        "npx",
        ["-y", "srv"],
        env={"TOKEN": "secret"},
        cwd="/tmp",
        timeout=12.5,
    )
    assert result.tool_names == ("ping",)
    assert "Custom docs." in result.source


async def test_generate_from_url_forwards_arguments():
    """
    generate_from_url forwards url, headers and timeout to Client.from_url.
    """
    client = make_fake_client([SdkTool(name="ping", inputSchema={})])
    with patch(
        "pycodemode.generator.Client.from_url",
        return_value=async_context_manager(client),
    ) as from_url:
        result = await generate_from_url(
            "https://example.com/mcp",
            headers={"Authorization": "Bearer x"},
            timeout=9.0,
        )

    from_url.assert_called_once_with(
        "https://example.com/mcp",
        headers={"Authorization": "Bearer x"},
        timeout=9.0,
    )
    assert result.tool_names == ("ping",)


def test_write_module_creates_parents_utf8_lf_and_overwrites(tmp_path):
    """
    write_module creates parent directories, writes UTF-8 with LF and overwrites cleanly.
    """
    target = tmp_path / "nested" / "api.py"

    returned = write_module("line1\nline2\n", target)
    assert returned == target
    assert target.read_bytes() == b"line1\nline2\n"

    write_module("café\n", str(target))
    assert target.read_bytes() == "café\n".encode("utf-8")


def test_write_module_directory_raises(tmp_path):
    """
    Writing to an existing directory raises IsADirectoryError.
    """
    with pytest.raises(IsADirectoryError):
        write_module("x = 1\n", tmp_path)


def test_write_module_cleans_temp_file_on_failure(tmp_path):
    """
    A failure during replace cleans up the temp file and preserves the previous file.
    """
    target = tmp_path / "api.py"
    target.write_text("old content\n", encoding="utf-8")

    with patch("pycodemode.generator.os.replace", side_effect=OSError("disk full")):
        with pytest.raises(OSError, match="disk full"):
            write_module("new content\n", target)

    assert target.read_text(encoding="utf-8") == "old content\n"
    assert list(tmp_path.iterdir()) == [target]


async def test_generate_to_file_from_command_and_url(tmp_path):
    """
    generate_to_file_* write the generated module and populate result.path.
    """
    client = make_fake_client([SdkTool(name="hello", inputSchema={})])
    cmd_output = tmp_path / "cmd_api.py"
    url_output = tmp_path / "url_api.py"

    with patch(
        "pycodemode.generator.Client.from_command",
        return_value=async_context_manager(client),
    ):
        cmd_result = await generate_to_file_from_command("npx", cmd_output)

    with patch(
        "pycodemode.generator.Client.from_url",
        return_value=async_context_manager(client),
    ):
        url_result = await generate_to_file_from_url(
            "https://example.com/mcp", url_output
        )

    assert cmd_result.path == cmd_output
    assert cmd_output.read_text(encoding="utf-8") == cmd_result.source
    assert url_result.path == url_output
    assert url_output.read_text(encoding="utf-8") == url_result.source


async def test_generate_to_file_failure_leaves_existing_file_intact(tmp_path):
    """
    If generation fails, an existing output file is never overwritten.
    """
    target = tmp_path / "existing.py"
    target.write_text("keep me\n", encoding="utf-8")
    failing_client = make_fake_client(error=ConnectionFailedError("down"))

    with patch(
        "pycodemode.generator.Client.from_command",
        return_value=async_context_manager(failing_client),
    ):
        with pytest.raises(ConnectionFailedError, match="down"):
            await generate_to_file_from_command("npx", target)

    assert target.read_text(encoding="utf-8") == "keep me\n"


async def test_generate_rejects_excessive_tool_count():
    """
    Servers exposing more than MAX_TOOLS fail with PyCodeModeError.
    """
    from pycodemode.exceptions import PyCodeModeError
    from pycodemode.generator import MAX_TOOLS, generate_from_client

    tools = [
        SdkTool(name=f"tool_{index}", inputSchema={})
        for index in range(MAX_TOOLS + 1)
    ]
    client = make_fake_client(tools)

    with pytest.raises(PyCodeModeError, match="exceeding maximum allowed"):
        await generate_from_client(client)


async def test_generate_rejects_excessive_schema_depth_and_size():
    """
    Deeply nested or oversized tool schemas fail cleanly with PyCodeModeError.
    """
    from pycodemode.exceptions import PyCodeModeError
    from pycodemode.generator import (
        MAX_SCHEMA_BYTES,
        MAX_SCHEMA_DEPTH,
        _schema_json_default,
        generate_from_client,
    )

    nested: dict[str, object] = {"type": "string"}
    for _ in range(MAX_SCHEMA_DEPTH + 10):
        nested = {"type": "object", "properties": {"a": nested}}

    deep_client = make_fake_client(
        [
            SdkTool(
                name="deep_tool",
                inputSchema={"type": "object", "properties": {"x": nested}},
            )
        ]
    )
    with pytest.raises(PyCodeModeError, match="maximum schema depth"):
        await generate_from_client(deep_client)

    list_nested: dict[str, object] = {"type": "string"}
    for _ in range(MAX_SCHEMA_DEPTH + 5):
        list_nested = {"anyOf": [list_nested]}

    list_client = make_fake_client(
        [
            SdkTool(
                name="list_deep",
                inputSchema={"type": "object", "properties": {"x": list_nested}},
            )
        ]
    )
    with pytest.raises(PyCodeModeError, match="maximum schema depth"):
        await generate_from_client(list_client)

    huge_client = make_fake_client(
        [
            SdkTool(
                name="huge_tool",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "x": {
                            "type": "string",
                            "description": "a" * (MAX_SCHEMA_BYTES + 100),
                        }
                    },
                },
            )
        ]
    )
    with pytest.raises(PyCodeModeError, match="schema size"):
        await generate_from_client(huge_client)

    assert _schema_json_default({"k": 1}) == {"k": 1}
    assert _schema_json_default(object()).startswith("<object object")
