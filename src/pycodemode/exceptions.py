from mcp.types import CallToolResult


class PyCodeModeError(Exception):
    """
    Base exception for every error raised by pycodemode.
    """


class ConnectionFailedError(PyCodeModeError):
    """
    Raised when connecting to or initializing an MCP server fails.
    """


class BindingError(PyCodeModeError):
    """
    Raised when binding a generated module to an MCP client fails.
    """


class SandboxError(PyCodeModeError):
    """
    Base exception for failures inside the pycodemode code sandbox.
    """


class SandboxValidationError(SandboxError):
    """
    Raised when sandbox code fails AST validation or compilation.
    """


class SandboxTimeoutError(SandboxError):
    """
    Raised when sandbox code exceeds its execution time limit.
    """


class ToolCallError(PyCodeModeError):
    """
    Raised when an MCP tool call fails or returns an error result.

    Attributes:
        result: Original ``CallToolResult`` returned by the server
            when the tool reported an error, or ``None`` when the
            failure came from a protocol-level error.
    """


    def __init__(
        self, message: str, result: CallToolResult | None = None
    ) -> None:
        """
        Store the error message and the optional server tool result.

        Args:
            message: Human readable description of the failure.
            result: Original tool result returned by the server,
                preserving structured content and non-text blocks.
        """
        super().__init__(message)
        self.result = result