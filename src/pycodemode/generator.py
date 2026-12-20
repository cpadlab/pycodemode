import errno
import os
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from pycodemode.client import DEFAULT_TIMEOUT_SECONDS, Client
from pycodemode.converter import NameAllocator, prepare_tool, render_module
from pycodemode.models import Tool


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
    """
    sdk_tools = await client.list_tools()
    allocator = NameAllocator()
    prepared = [
        prepare_tool(Tool.from_sdk(sdk_tool), allocator=allocator)
        for sdk_tool in sdk_tools
    ]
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
