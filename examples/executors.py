from typing import Any

from pycodemode import (
    MontyExecutor,
    SandboxError,
    SubprocessExecutor,
    run_code,
    sync_bind_from_command,
)

SNIPPET = """
listing = list_directory(path=".")
entries = listing["content"].splitlines()
result = {"count": len(entries), "sample": entries[:5]}
"""


def approve_tool(name: str, arguments: dict[str, Any]) -> bool:
    """
    Allow read-only filesystem calls and deny mutating tools.

    Args:
        name: Tool name requested by the model snippet.
        arguments: Keyword arguments passed to the tool.

    Returns:
        ``True`` when the tool call is permitted.
    """
    denied = {"write_file", "edit_file", "move_file", "create_directory"}
    return name not in denied


def main() -> None:
    """
    Run the same snippet with MontyExecutor and SubprocessExecutor.
    """
    with sync_bind_from_command(
        "npx",
        ["-y", "@modelcontextprotocol/server-filesystem", "."],
    ) as tools:
        print("=== MontyExecutor ===")
        try:
            with MontyExecutor() as monty_executor:
                monty_result = run_code(
                    SNIPPET,
                    tools,
                    timeout=10.0,
                    executor=monty_executor,
                )
                print(
                    f"ok={monty_result.ok} value={monty_result.value!r} "
                    f"stdout={monty_result.stdout!r} error={monty_result.error!r}"
                )
        except SandboxError as error:
            print(f"MontyExecutor unavailable: {error}")

        print("\n=== SubprocessExecutor ===")
        subprocess_executor = SubprocessExecutor(
            confinement="auto",
            approval_hook=approve_tool,
        )
        subprocess_result = run_code(
            SNIPPET,
            tools,
            timeout=10.0,
            executor=subprocess_executor,
        )
        print(
            f"ok={subprocess_result.ok} value={subprocess_result.value!r} "
            f"stdout={subprocess_result.stdout!r} "
            f"error={subprocess_result.error!r} "
            f"last_confinement={subprocess_executor.last_confinement!r}"
        )


if __name__ == "__main__":
    main()
