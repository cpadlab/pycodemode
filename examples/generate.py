import asyncio
from pathlib import Path

from pycodemode import generate_to_file_from_command


async def run() -> None:
    """
    Generate ``filesystem_api.py`` from the MCP filesystem server.
    """
    output = Path("filesystem_api.py")
    result = await generate_to_file_from_command(
        "npx",
        output,
        args=["-y", "@modelcontextprotocol/server-filesystem", "."],
    )
    print(f"Wrote {result.path} ({len(result.tool_names)} tools):")
    for name in result.tool_names:
        print(f"  - {name}")


def main() -> None:
    """
    Run the async generation example.
    """
    asyncio.run(run())


if __name__ == "__main__":
    main()
