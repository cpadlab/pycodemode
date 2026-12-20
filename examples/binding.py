from pycodemode import sync_bind_from_command


def main() -> None:
    """
    List the current directory and read ``README.md`` through bound tools.
    """
    with sync_bind_from_command(
        "npx",
        ["-y", "@modelcontextprotocol/server-filesystem", "."],
    ) as tools:
        listing = tools.list_directory(path=".")
        print("Directory listing:")
        print(listing["content"])

        readme = tools.read_text_file(path="README.md")
        first_line = readme["content"].splitlines()[0]
        print(f"\nREADME first line: {first_line}")


if __name__ == "__main__":
    main()
