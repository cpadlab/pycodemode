import errno
import json
import os
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pycodemode.client import DEFAULT_TIMEOUT_SECONDS, Client
from pycodemode.converter import NameAllocator, prepare_tool, render_module
from pycodemode.exceptions import PyCodeModeError
from pycodemode.models import Tool

MAX_TOOLS = 256
MAX_SCHEMA_DEPTH = 32
MAX_SCHEMA_BYTES = 256 * 1024


def _validate_schema_depth(schema: Any, tool_name: str, label: str) -> None:
    """
    Iteratively verify that a JSON schema does not exceed ``MAX_SCHEMA_DEPTH``.

    Uses an explicit stack so deeply nested hostile schemas fail cleanly with
    ``PyCodeModeError`` instead of triggering ``RecursionError``.

    Args:
        schema: Raw or frozen JSON schema structure.
        tool_name: Tool name included in error messages.
        label: Human-readable location of the schema within the tool.

    Raises:
        PyCodeModeError: If nesting depth exceeds ``MAX_SCHEMA_DEPTH``.
    """
    stack: list[tuple[Any, int]] = [(schema, 0)]
    while stack:
        current, depth = stack.pop()
        if depth > MAX_SCHEMA_DEPTH:
            raise PyCodeModeError(
                f"Tool {tool_name!r} {label} exceeds maximum schema depth "
                f"({MAX_SCHEMA_DEPTH})."
            )
        if isinstance(current, Mapping):
            for value in current.values():
                if isinstance(value, (Mapping, list, tuple)):
                    stack.append((value, depth + 1))
        elif isinstance(current, (list, tuple)):
            for item in current:
                if isinstance(item, (Mapping, list, tuple)):
                    stack.append((item, depth + 1))


def _schema_json_default(obj: Any) -> Any:
    """
    Convert frozen mapping containers into plain dicts for size measurement.

    Args:
        obj: Value not natively serializable by ``json.dumps``.

    Returns:
        Plain ``dict`` for mappings or string representation otherwise.
    """
    if isinstance(obj, Mapping):
        return dict(obj)
    return str(obj)


def _validate_tool_budgets(tool: Tool) -> None:
    """
    Enforce depth and serialized byte-size budgets for a single tool's schemas.

    Args:
        tool: Internal immutable ``Tool`` model to inspect.

    Raises:
        PyCodeModeError: If any schema exceeds ``MAX_SCHEMA_DEPTH`` or the
            combined tool schema size exceeds ``MAX_SCHEMA_BYTES``.
    """
    parts: list[tuple[str, Any]] = [
        ("definitions", tool.definitions),
        ("output_schema", tool.output_schema),
    ]
    for param in tool.parameters:
        parts.append((f"parameter {param.name!r}", param.schema))

    total_bytes = 0
    for label, schema in parts:
        if schema is None:
            continue
        _validate_schema_depth(schema, tool.name, label)
        total_bytes += len(
            json.dumps(schema, default=_schema_json_default).encode("utf-8")
        )
        if total_bytes > MAX_SCHEMA_BYTES:
            raise PyCodeModeError(
                f"Tool {tool.name!r} schema size ({total_bytes} bytes) exceeds "
                f"maximum allowed ({MAX_SCHEMA_BYTES} bytes)."
            )


@dataclass(frozen=True)
class GenerationResult:
    """
    Outcome of generating a Python module from an MCP server.

    Attributes:
        source: Full Python source code of the generated module.
        tool_names: Generated Python function names in server-declared order.
        path: Destination path when written to disk, or ``None`` when only
            generated in memory.
    """

    source: str
    tool_names: tuple[str, ...]
    path: Path | None = None


async def generate_from_client(
    client: Client,
    *,
    module_docstring: str | None = None,
) -> GenerationResult:
    """
    List tools from a connected client and render a typed Python module.

    Args:
        client: Connected MCP client ready to list tools.
        module_docstring: Optional custom docstring for the generated module.

    Returns:
        The generated source code and Python function names in server order.

    Raises:
        ConnectionFailedError: Propagated directly if listing tools fails.
        PyCodeModeError: If the server exceeds ``MAX_TOOLS``,
            ``MAX_SCHEMA_DEPTH`` or ``MAX_SCHEMA_BYTES``.
    """
    sdk_tools = await client.list_tools()
    if len(sdk_tools) > MAX_TOOLS:
        raise PyCodeModeError(
            f"Server exposed {len(sdk_tools)} tools, exceeding maximum "
            f"allowed ({MAX_TOOLS})."
        )
    allocator = NameAllocator()
    prepared = []
    for sdk_tool in sdk_tools:
        tool = Tool.from_sdk(sdk_tool)
        _validate_tool_budgets(tool)
        prepared.append(prepare_tool(tool, allocator=allocator))
    source = render_module(prepared, module_docstring=module_docstring)
    tool_names = tuple(tool.python_name for tool in prepared)
    return GenerationResult(source=source, tool_names=tool_names, path=None)


async def generate_from_command(
    command: str,
    args: list[str] | None = None,
    *,
    env: Mapping[str, str] | None = None,
    cwd: str | None = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    module_docstring: str | None = None,
) -> GenerationResult:
    """
    Launch a local stdio MCP server and generate its typed Python module.

    Args:
        command: Executable used to start the MCP server.
        args: Arguments passed to the executable.
        env: Extra environment variables for the subprocess.
        cwd: Working directory for the subprocess.
        timeout: Seconds to wait for server responses.
        module_docstring: Optional custom docstring for the generated module.

    Returns:
        The generated source code and Python function names in server order.

    Raises:
        ConnectionFailedError: If connecting or listing tools fails.
    """
    async with Client.from_command(
        command,
        args,
        env=env,
        cwd=cwd,
        timeout=timeout,
    ) as client:
        return await generate_from_client(
            client, module_docstring=module_docstring
        )


async def generate_from_url(
    url: str,
    *,
    headers: Mapping[str, str] | None = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    module_docstring: str | None = None,
) -> GenerationResult:
    """
    Connect to a remote streamable HTTP MCP server and generate its module.

    Args:
        url: MCP endpoint URL of the remote server.
        headers: Extra HTTP headers sent with every request.
        timeout: Seconds to wait for server responses.
        module_docstring: Optional custom docstring for the generated module.

    Returns:
        The generated source code and Python function names in server order.

    Raises:
        ConnectionFailedError: If connecting or listing tools fails.
    """
    async with Client.from_url(
        url,
        headers=headers,
        timeout=timeout,
    ) as client:
        return await generate_from_client(
            client, module_docstring=module_docstring
        )


def write_module(source: str, path: str | Path) -> Path:
    """
    Atomically write generated Python source to disk as UTF-8 with LF newlines.

    Creates missing parent directories, writes to a temporary file in the same
    directory, and replaces the destination only after the write completes.

    Args:
        source: Python source code to write.
        path: Target file path.

    Returns:
        The destination path as a ``Path`` object.

    Raises:
        IsADirectoryError: If ``path`` points to an existing directory.
        OSError: If creating directories or writing the file fails.
    """
    target = Path(path)
    if target.exists() and target.is_dir():
        raise IsADirectoryError(errno.EISDIR, "Is a directory", str(target))

    target.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as temp_file:
            temp_path = Path(temp_file.name)
            temp_file.write(source)
        os.replace(temp_path, target)
    except Exception:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
        raise
    return target


async def generate_to_file_from_command(
    command: str,
    output: str | Path,
    args: list[str] | None = None,
    *,
    env: Mapping[str, str] | None = None,
    cwd: str | None = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    module_docstring: str | None = None,
) -> GenerationResult:
    """
    Generate a module from a local stdio MCP server and write it to ``output``.

    If generation fails, nothing is written and any existing file at ``output``
    is left untouched.

    Args:
        command: Executable used to start the MCP server.
        output: Destination file path for the generated module.
        args: Arguments passed to the executable.
        env: Extra environment variables for the subprocess.
        cwd: Working directory for the subprocess.
        timeout: Seconds to wait for server responses.
        module_docstring: Optional custom docstring for the generated module.

    Returns:
        The ``GenerationResult`` with ``path`` set to the written file.

    Raises:
        ConnectionFailedError: If connecting or listing tools fails.
        OSError: If writing the output file fails.
    """
    result = await generate_from_command(
        command,
        args,
        env=env,
        cwd=cwd,
        timeout=timeout,
        module_docstring=module_docstring,
    )
    written_path = write_module(result.source, output)
    return GenerationResult(
        source=result.source,
        tool_names=result.tool_names,
        path=written_path,
    )


async def generate_to_file_from_url(
    url: str,
    output: str | Path,
    *,
    headers: Mapping[str, str] | None = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    module_docstring: str | None = None,
) -> GenerationResult:
    """
    Generate a module from a remote MCP server and write it to ``output``.

    If generation fails, nothing is written and any existing file at ``output``
    is left untouched.

    Args:
        url: MCP endpoint URL of the remote server.
        output: Destination file path for the generated module.
        headers: Extra HTTP headers sent with every request.
        timeout: Seconds to wait for server responses.
        module_docstring: Optional custom docstring for the generated module.

    Returns:
        The ``GenerationResult`` with ``path`` set to the written file.

    Raises:
        ConnectionFailedError: If connecting or listing tools fails.
        OSError: If writing the output file fails.
    """
    result = await generate_from_url(
        url,
        headers=headers,
        timeout=timeout,
        module_docstring=module_docstring,
    )
    written_path = write_module(result.source, output)
    return GenerationResult(
        source=result.source,
        tool_names=result.tool_names,
        path=written_path,
    )
