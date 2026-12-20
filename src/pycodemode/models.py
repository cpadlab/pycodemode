from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from mcp.types import Tool as SdkTool


@dataclass(frozen=True)
class Parameter:
    """
    A single parameter of an MCP tool.

    Attributes:
        name: Original parameter name as declared by the server.
        description: Human readable description, empty when the
            server does not provide one.
        schema: Read-only mapping describing the JSON Schema fragment
            for this parameter.
        required: Whether the server requires this parameter.
        default: Default value declared by the server, or ``None``
            when the schema does not declare one.
    """

    name: str
    description: str
    schema: MappingProxyType[str, Any]
    required: bool
    default: Any = None


@dataclass(frozen=True)
class Tool:
    """
    An MCP tool ready to be converted into Python code.

    Attributes:
        name: Original tool name as declared by the server.
        description: Human readable description, empty when the
            server does not provide one.
        parameters: Parameters accepted by the tool, in the order
            declared by the server.
    """

    name: str
    description: str
    parameters: tuple[Parameter, ...] = field(default_factory=tuple)

    @classmethod
    def from_sdk(cls, tool: SdkTool) -> "Tool":
        """
        Build a tool from the object returned by the MCP SDK.

        Args:
            tool: Tool as returned by ``Client.list_tools``.

        Returns:
            The equivalent internal tool, with its parameters
            extracted from the JSON Schema input definition.
        """
        raw_schema = getattr(tool, "inputSchema", None)
        if raw_schema is None:
            raw_schema = getattr(tool, "input_schema", None)
        schema = raw_schema or {}

        raw_properties = schema.get("properties")
        properties = raw_properties if isinstance(raw_properties, dict) else {}

        raw_required = schema.get("required")
        required = set(raw_required) if isinstance(raw_required, (list, tuple, set)) else set()

        parameters = tuple(
            Parameter(
                name=name,
                description=definition.get("description") or "",
                schema=MappingProxyType(dict(definition)),
                required=name in required,
                default=definition.get("default"),
            )
            for name, definition in properties.items()
            if isinstance(definition, dict)
        )

        return cls(
            name=tool.name,
            description=tool.description or "",
            parameters=parameters,
        )