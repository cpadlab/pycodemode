
class PyCodeModeError(Exception):
    """
    Base exception for every error raised by pycodemode.
    """


class ConnectionFailedError(PyCodeModeError):
    """
    Raised when connecting to or initializing an MCP server fails.
    """


class ToolCallError(PyCodeModeError):
    """
    Raised when an MCP tool reports an error result.
    """