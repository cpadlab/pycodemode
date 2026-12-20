# PyCodeMode

**Code Mode for Python.** Connect to any [Model Context Protocol](https://modelcontextprotocol.io/) (MCP) server, local over stdio or remote over HTTP, read its tools and generate an equivalent typed Python API: one function per tool, signatures typed from each parameter's JSON Schema and docstrings from the server descriptions. A model, or a person, can then use those tools by writing normal, importable, checkable Python instead of emitting one-off JSON calls.

Cloudflare's Code Mode generates TypeScript. PyCodeMode is the Python equivalent, with an honest answer to the hard part: how the generated code is executed.

```bash
pip install codemodepy
pip install "codemodepy[monty]"   # adds the isolated Monty executor
```

Requires Python 3.11 or newer.

## Why

Calling MCP tools one JSON payload at a time is wasteful and brittle: every intermediate result round-trips through the model, loops and conditionals live in the prompt, and nothing is type-checked. With Code Mode the model writes a small program against a typed API, the program runs next to the tools, and only the final result comes back.

PyCodeMode gives you three pieces:

- **Generation**: a deterministic converter from MCP tool schemas to a typed Python module, with `TypedDict` definitions synthesized from `$defs` and from inline objects, original server property names preserved and byte-for-byte reproducible output.
- **Binding**: the generated tools pre-bound to a live client, async or synchronous, so call sites never pass a client around.
- **Execution**: three interchangeable executors for running model-generated code, from lightweight in-process containment to an isolated Rust interpreter and a confined CPython subprocess.

## Quick start

Generate a typed module from a local MCP server:

```bash
pycodemode generate \
  --command "npx -y @modelcontextprotocol/server-filesystem ." \
  --output filesystem_api.py
```

Or from a remote one:

```bash
pycodemode generate \
  --url https://example.com/mcp \
  --header "Authorization: Bearer TOKEN" \
  --output api.py
```

The generated module is plain Python you can read, diff, commit and type-check:

```python
async def list_directory(client: Client, *, path: str) -> ListDirectoryResult:
    """
    Get a detailed listing of all files and directories in a specified path.

    Args:
        client: Connected MCP client used to call the tool.
        path: ...

    Returns:
        ...
    """
```

Use the generated module directly with an async client:

```python
import asyncio
from pycodemode import Client
from filesystem_api import list_directory

async def main() -> None:
    async with Client.from_command(
        "npx", ["-y", "@modelcontextprotocol/server-filesystem", "."]
    ) as client:
        listing = await list_directory(client, path=".")
        print(listing["content"])

asyncio.run(main())
```

Or bind the tools to a live connection and drop the `client` argument:

```python
from pycodemode import sync_bind_from_command

with sync_bind_from_command(
    "npx", ["-y", "@modelcontextprotocol/server-filesystem", "."]
) as tools:
    listing = tools.list_directory(path=".")
    print(listing["content"])
```

## Running model-generated code

`run_code` executes a snippet against the bound tools and returns a structured result. The snippet assigns `result`, or ends with an expression, and `print` output is captured:

```python
from pycodemode import MontyExecutor, run_code, sync_bind_from_command

with (
    sync_bind_from_command(
        "npx", ["-y", "@modelcontextprotocol/server-filesystem", "."]
    ) as tools,
    MontyExecutor() as executor,
):
    outcome = run_code(
        """
        listing = list_directory(path=".")
        entries = listing["content"].splitlines()
        result = {"count": len(entries), "entries": entries}
        """,
        tools,
        timeout=10.0,
        executor=executor,
    )
    print(outcome.ok, outcome.value, outcome.stdout, outcome.error)
```

Every failure of the executed code — syntax, validation, timeout, runtime error or tool error — comes back as `SandboxResult(ok=False, ...)` with a concise message, ready to feed back into a model loop.

### Choosing an executor

| Executor | Isolation | Python coverage | Dependencies |
| --- | --- | --- | --- |
| `InProcessExecutor` (default) | Containment only: AST validation, restricted builtins, line-level timeout. **Not a security boundary.** | Restricted (AST-filtered, no imports) | None |
| `MontyExecutor` | Isolated Rust interpreter, worker subprocess pool, no filesystem, network or environment, mandatory time and memory limits | Subset | `codemodepy[monty]` |
| `SubprocessExecutor` | Disposable CPython subprocess per run, minimal environment, temporary working directory, tools brokered by the host over RPC, optional OS confinement | Full | None |

`MontyExecutor` is the recommended default for model-generated code. It is the honest Python equivalent of a V8 isolate: the code cannot see your filesystem, network, environment or credentials, and tool calls cross back to the host process, where the MCP connection and credentials live.

`SubprocessExecutor` covers code that needs full Python, classes, generators or standard library modules Monty does not support. On Linux it confines the child with bubblewrap namespaces, no network, read-only filesystem and masked home; on macOS it uses a Seatbelt profile (note that Apple marks `sandbox-exec` as deprecated even though it still functions); on Windows a Job Object enforces memory, CPU and kill-on-close limits without filesystem or network isolation. Confinement is `"auto"` by default, `"required"` refuses to run unconfined, and `executor.last_confinement` tells you what was actually applied. The broker also supports an approval hook per tool call, best-effort secret redaction in results and budgets for tool calls and result size:

```python
from pycodemode import SubprocessExecutor

def approve(name, arguments):
    return name not in {"write_file", "edit_file", "move_file"}

executor = SubprocessExecutor(confinement="required", approval_hook=approve)
```

### A note on security

No in-process mechanism — AST filtering, restricted builtins or tracing timeouts — is a security boundary against hostile code, and PyCodeMode does not pretend otherwise: the default executor is documented containment for cooperative code. Use `MontyExecutor`, or `SubprocessExecutor` with confinement, for code you do not trust, and read [SECURITY.md](SECURITY.md) for the full scope.

No sandbox stops abuse of the tools you deliberately expose. Give MCP servers least-privilege, read-only credentials where possible, and use the approval hook for write or destructive tools.

## Programmatic generation

Everything the CLI does is available as a library:

```python
import asyncio
from pycodemode import generate_to_file_from_command

result = asyncio.run(
    generate_to_file_from_command(
        "npx",
        "filesystem_api.py",
        args=["-y", "@modelcontextprotocol/server-filesystem", "."],
    )
)
print(result.path, result.tool_names)
```

Generation is deterministic: the same server produces the same module, byte for byte, so generated files can live in version control and diffs stay meaningful.

## CLI reference

```text
pycodemode generate --command "CMD" --output api.py
pycodemode generate --url https://example.com/mcp --output api.py
pycodemode generate --command "CMD" --output -        # write to stdout
pycodemode --version
```

Options: `--env KEY=VALUE` and `--cwd` for stdio servers, repeatable `--header "Name: Value"` for HTTP servers, `--timeout` and `--docstring` for the generated module.

## Development

```bash
poetry install --extras monty
poetry run pytest --cov=pycodemode --cov-report=term-missing
```

The test suite covers the package at 100% and validates generation, binding and all three executors against real MCP servers. Runnable examples live in [examples/](examples/), and release notes are in [CHANGELOG.md](CHANGELOG.md).

## License

MIT. See [LICENSE](LICENSE).