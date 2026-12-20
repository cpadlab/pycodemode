import importlib.metadata
import runpy
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from pycodemode.cli import _get_version, main
from pycodemode.exceptions import ConnectionFailedError
from pycodemode.generator import GenerationResult


def test_help_and_version(capsys):
    """
    --help and --version exit with code 0 and print informative output.
    """
    with pytest.raises(SystemExit) as help_exc:
        main(["--help"])
    assert help_exc.value.code == 0
    assert "generate" in capsys.readouterr().out

    with pytest.raises(SystemExit) as version_exc:
        main(["--version"])
    assert version_exc.value.code == 0
    assert "pycodemode" in capsys.readouterr().out


def test_version_fallback_when_package_not_installed():
    """
    _get_version returns a fallback string when distribution metadata is missing.
    """
    with patch(
        "pycodemode.cli.importlib.metadata.version",
        side_effect=importlib.metadata.PackageNotFoundError("codemodepy"),
    ):
        assert _get_version() == "0.0.0+unknown"


def test_generate_command_to_file_and_plural_summary(capsys):
    """
    --command with --output writes a file and prints plural tool count.
    """
    fake = GenerationResult(
        source="x = 1\n",
        tool_names=("a", "b"),
        path=Path("api.py"),
    )
    with patch(
        "pycodemode.cli.generate_to_file_from_command",
        new=AsyncMock(return_value=fake),
    ) as gen:
        code = main(
            [
                "generate",
                "--command",
                "npx -y server .",
                "--output",
                "api.py",
                "--env",
                "TOKEN=a=b",
                "--env",
                "MODE=prod",
                "--cwd",
                "/tmp",
                "--timeout",
                "15",
                "--docstring",
                "My API",
            ]
        )

    assert code == 0
    gen.assert_awaited_once_with(
        "npx",
        "api.py",
        ["-y", "server", "."],
        env={"TOKEN": "a=b", "MODE": "prod"},
        cwd="/tmp",
        timeout=15.0,
        module_docstring="My API",
    )
    assert capsys.readouterr().out == "Wrote api.py (2 tools)\n"


def test_generate_command_singular_and_zero_tools(capsys):
    """
    Summary output handles singular tool count and warns when zero tools exist.
    """
    one = GenerationResult(source="x = 1\n", tool_names=("only",), path=Path("a.py"))
    zero = GenerationResult(source="x = 1\n", tool_names=(), path=Path("b.py"))

    with patch(
        "pycodemode.cli.generate_to_file_from_command",
        new=AsyncMock(side_effect=[one, zero]),
    ):
        assert main(["generate", "--command", "uvx srv", "--output", "a.py"]) == 0
        assert capsys.readouterr().out == "Wrote a.py (1 tool)\n"
        assert main(["generate", "--command", "uvx srv", "--output", "b.py"]) == 0
        assert "0 tools" in capsys.readouterr().out


def test_generate_command_to_stdout(capsys):
    """
    --output - writes only the generated source to stdout and warns on stderr if empty.
    """
    empty = GenerationResult(source="__all__ = []\n", tool_names=(), path=None)
    with patch(
        "pycodemode.cli.generate_from_command",
        new=AsyncMock(return_value=empty),
    ) as gen:
        code = main(["generate", "--command", "uvx srv", "--output", "-"])

    assert code == 0
    gen.assert_awaited_once_with(
        "uvx",
        ["srv"],
        env=None,
        cwd=None,
        timeout=30.0,
        module_docstring=None,
    )
    captured = capsys.readouterr()
    assert captured.out == "__all__ = []\n"
    assert "no tools" in captured.err


def test_generate_url_to_file_and_stdout(capsys):
    """
    --url forwards parsed headers to generate_to_file_from_url and generate_from_url.
    """
    file_result = GenerationResult(
        source="x = 1\n", tool_names=("ping",), path=Path("api.py")
    )
    stdout_result = GenerationResult(
        source="y = 2\n", tool_names=("ping",), path=None
    )

    with patch(
        "pycodemode.cli.generate_to_file_from_url",
        new=AsyncMock(return_value=file_result),
    ) as gen_file:
        assert (
            main(
                [
                    "generate",
                    "--url",
                    "https://example.com/mcp",
                    "--header",
                    "Authorization: Bearer a:b",
                    "--output",
                    "api.py",
                ]
            )
            == 0
        )
    gen_file.assert_awaited_once_with(
        "https://example.com/mcp",
        "api.py",
        headers={"Authorization": "Bearer a:b"},
        timeout=30.0,
        module_docstring=None,
    )
    assert capsys.readouterr().out == "Wrote api.py (1 tool)\n"

    with patch(
        "pycodemode.cli.generate_from_url",
        new=AsyncMock(return_value=stdout_result),
    ) as gen_stdout:
        assert (
            main(
                [
                    "generate",
                    "--url",
                    "https://example.com/mcp",
                    "--output",
                    "-",
                ]
            )
            == 0
        )
    gen_stdout.assert_awaited_once_with(
        "https://example.com/mcp",
        headers=None,
        timeout=30.0,
        module_docstring=None,
    )
    assert capsys.readouterr().out == "y = 2\n"


@pytest.mark.parametrize(
    "argv",
    [
        ["generate", "--output", "api.py"],
        ["generate", "--command", "npx srv", "--url", "https://x", "--output", "api.py"],
        ["generate", "--command", "   ", "--output", "api.py"],
        ["generate", "--command", "npx srv", "--env", "NO_EQUALS", "--output", "api.py"],
        ["generate", "--command", "npx srv", "--env", "=value", "--output", "api.py"],
        ["generate", "--url", "https://x", "--header", "NoColon", "--output", "api.py"],
        ["generate", "--url", "https://x", "--header", " : value", "--output", "api.py"],
        ["generate", "--command", "npx srv", "--timeout", "0", "--output", "api.py"],
        ["generate", "--command", "npx srv", "--timeout", "-1", "--output", "api.py"],
        ["generate", "--url", "https://x", "--env", "A=1", "--output", "api.py"],
        ["generate", "--url", "https://x", "--cwd", "/tmp", "--output", "api.py"],
        ["generate", "--command", "npx srv", "--header", "A: 1", "--output", "api.py"],
    ],
)
def test_usage_errors_exit_with_code_2(argv, capsys):
    """
    Invalid flag combinations and malformed values exit with argparse code 2.
    """
    with pytest.raises(SystemExit) as exc_info:
        main(argv)

    assert exc_info.value.code == 2
    assert capsys.readouterr().err


@pytest.mark.parametrize(
    ("error", "expected_code", "expected_text"),
    [
        (ConnectionFailedError("cannot connect"), 1, "cannot connect"),
        (OSError("permission denied"), 1, "permission denied"),
        (KeyboardInterrupt(), 130, "Interrupted"),
    ],
)
def test_runtime_errors_return_expected_codes(
    error, expected_code, expected_text, capsys
):
    """
    ConnectionFailedError, OSError and KeyboardInterrupt exit cleanly without traceback.
    """
    with patch(
        "pycodemode.cli.generate_to_file_from_command",
        new=AsyncMock(side_effect=error),
    ):
        code = main(["generate", "--command", "npx srv", "--output", "api.py"])

    assert code == expected_code
    stderr = capsys.readouterr().err
    assert expected_text in stderr
    assert "Traceback" not in stderr


def test_main_module_calls_sys_exit_with_main():
    """
    Running pycodemode as a module delegates to cli.main and exits with its code.
    """
    with (
        patch("pycodemode.cli.main", return_value=7) as fake_main,
        pytest.raises(SystemExit) as exc_info,
    ):
        runpy.run_module("pycodemode", run_name="__main__")

    fake_main.assert_called_once_with()
    assert exc_info.value.code == 7
