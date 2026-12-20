import argparse
import asyncio
import importlib.metadata
import os
import shlex
import sys

from pycodemode.client import DEFAULT_TIMEOUT_SECONDS
from pycodemode.exceptions import ConnectionFailedError
from pycodemode.generator import (
    GenerationResult,
    generate_from_command,
    generate_from_url,
    generate_to_file_from_command,
    generate_to_file_from_url,
)


def _get_version() -> str:
    """
    Return the installed package version, falling back when uninstalled.

    Returns:
        The package version string from distribution metadata, or
        ``"0.0.0+unknown"`` if metadata is unavailable.
    """
    try:
        return importlib.metadata.version("codemodepy")
    except importlib.metadata.PackageNotFoundError:
        return "0.0.0+unknown"


def _build_parser() -> argparse.ArgumentParser:
    """
    Build the top-level argument parser for the pycodemode CLI.

    Returns:
        Configured ``ArgumentParser`` with the ``generate`` subcommand.
    """
    parser = argparse.ArgumentParser(
        prog="pycodemode",
        description="Generate a typed Python API module from an MCP server.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {_get_version()}",
    )

    subparsers = parser.add_subparsers(dest="action", required=True)
    generate = subparsers.add_parser(
        "generate",
        help="Connect to an MCP server and generate a Python module.",
    )

    transport = generate.add_mutually_exclusive_group(required=True)
    transport.add_argument(
        "--command",
        help="Full command string used to launch a local stdio MCP server.",
    )
    transport.add_argument(
        "--url",
        help="Endpoint URL of a remote streamable HTTP MCP server.",
    )

    generate.add_argument(
        "--output",
        required=True,
        help="Destination file path, or '-' to write the module to stdout.",
    )
    generate.add_argument(
        "--env",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Extra environment variable for --command (repeatable).",
    )
    generate.add_argument(
        "--header",
        action="append",
        default=[],
        metavar="NAME: VALUE",
        help="Extra HTTP header for --url (repeatable).",
    )
    generate.add_argument(
        "--cwd",
        default=None,
        help="Working directory for the subprocess launched by --command.",
    )
    generate.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT_SECONDS,
        help="Seconds to wait for server responses.",
    )
    generate.add_argument(
        "--docstring",
        default=None,
        help="Custom module docstring for the generated Python file.",
    )
    return parser


def _parse_env(
    entries: list[str], parser: argparse.ArgumentParser
) -> dict[str, str] | None:
    """
    Parse repeatable ``KEY=VALUE`` environment variable arguments.

    Args:
        entries: Raw ``--env`` strings passed on the command line.
        parser: Parser used to report invalid entries with exit code 2.

    Returns:
        Dictionary of environment variables, or ``None`` when empty.
    """
    if not entries:
        return None
    env: dict[str, str] = {}
    for entry in entries:
        if "=" not in entry:
            parser.error(f"Invalid --env entry {entry!r}: expected KEY=VALUE.")
        key, value = entry.split("=", 1)
        if not key:
            parser.error(f"Invalid --env entry {entry!r}: empty key.")
        env[key] = value
    return env


def _parse_headers(
    entries: list[str], parser: argparse.ArgumentParser
) -> dict[str, str] | None:
    """
    Parse repeatable ``Name: Value`` HTTP header arguments.

    Args:
        entries: Raw ``--header`` strings passed on the command line.
        parser: Parser used to report invalid entries with exit code 2.

    Returns:
        Dictionary of HTTP headers, or ``None`` when empty.
    """
    if not entries:
        return None
    headers: dict[str, str] = {}
    for entry in entries:
        if ":" not in entry:
            parser.error(
                f"Invalid --header entry {entry!r}: expected 'Name: Value'."
            )
        key, value = entry.split(":", 1)
        key = key.strip()
        if not key:
            parser.error(f"Invalid --header entry {entry!r}: empty name.")
        headers[key] = value.strip()
    return headers


def _split_command(
    command: str, parser: argparse.ArgumentParser
) -> tuple[str, list[str]]:
    """
    Split a command line string into executable and argument list.

    Uses ``posix=False`` on Windows to preserve backslash paths and
    ``posix=True`` everywhere else.

    Args:
        command: Full command string passed via ``--command``.
        parser: Parser used to report empty or malformed commands.

    Returns:
        Tuple of ``(executable, args)``.
    """
    parts = shlex.split(command, posix=os.name != "nt")
    if not parts:
        parser.error("--command must not be empty.")
    return parts[0], parts[1:]


def _print_summary(result: GenerationResult, to_stdout: bool) -> None:
    """
    Output the generated source or a concise summary line.

    Args:
        result: Outcome returned by the generator.
        to_stdout: Whether ``--output -`` requested writing source to stdout.
    """
    count = len(result.tool_names)
    if to_stdout:
        sys.stdout.write(result.source)
        if count == 0:
            print(
                "Warning: server exposes no tools; generated an empty module.",
                file=sys.stderr,
            )
        return

    if count == 0:
        print(f"Wrote {result.path} (0 tools; server exposes no tools)")
    elif count == 1:
        print(f"Wrote {result.path} (1 tool)")
    else:
        print(f"Wrote {result.path} ({count} tools)")


async def _run_generate(
    args: argparse.Namespace, parser: argparse.ArgumentParser
) -> int:
    """
    Validate arguments for ``generate``, invoke the generator and report output.

    Args:
        args: Parsed command-line namespace.
        parser: Argument parser used to emit exit-code-2 usage errors.

    Returns:
        Process exit code (``0`` on success).
    """
    if args.timeout <= 0:
        parser.error("--timeout must be greater than 0.")

    to_stdout = args.output == "-"

    if args.url is not None:
        if args.env:
            parser.error("--env cannot be used with --url.")
        if args.cwd is not None:
            parser.error("--cwd cannot be used with --url.")
        headers = _parse_headers(args.header, parser)
        if to_stdout:
            result = await generate_from_url(
                args.url,
                headers=headers,
                timeout=args.timeout,
                module_docstring=args.docstring,
            )
        else:
            result = await generate_to_file_from_url(
                args.url,
                args.output,
                headers=headers,
                timeout=args.timeout,
                module_docstring=args.docstring,
            )
    else:
        if args.header:
            parser.error("--header cannot be used with --command.")
        executable, cmd_args = _split_command(args.command, parser)
        env = _parse_env(args.env, parser)
        if to_stdout:
            result = await generate_from_command(
                executable,
                cmd_args,
                env=env,
                cwd=args.cwd,
                timeout=args.timeout,
                module_docstring=args.docstring,
            )
        else:
            result = await generate_to_file_from_command(
                executable,
                args.output,
                cmd_args,
                env=env,
                cwd=args.cwd,
                timeout=args.timeout,
                module_docstring=args.docstring,
            )

    _print_summary(result, to_stdout=to_stdout)
    return 0


def main(argv: list[str] | None = None) -> int:
    """
    Run the pycodemode command-line interface and return an exit code.

    Args:
        argv: Optional list of command-line arguments. Defaults to
            ``sys.argv[1:]`` when omitted.

    Returns:
        Exit code: ``0`` on success, ``1`` on connection or I/O failure,
        ``130`` on keyboard interrupt.
    """
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        return asyncio.run(_run_generate(args, parser))
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        return 130
    except (ConnectionFailedError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
