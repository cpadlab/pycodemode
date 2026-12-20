import enum
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from mcp.types import Tool as SdkTool


class _Missing(enum.Enum):
    """Type of the ``MISSING`` sentinel."""

    MISSING = enum.auto()

    def __repr__(self) -> str:
        return "MISSING"


MISSING = _Missing.MISSING
"""
Sentinel for "the schema declares no default".

It is distinct from ``None`` because ``{"default": null}`` is a valid
declared default that the generator must be able to tell apart from
the absence of one.
"""


def _freeze(value: Any) -> Any:
    """
    Recursively convert a JSON-like structure into an immutable one.

    Args:
        value: Any JSON-like value.

    Returns:
        Mappings become read-only ``MappingProxyType`` views, lists
        and tuples become tuples, and every other value is returned
        unchanged.
    """
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    return value


@dataclass(frozen=True)
class Parameter:
    """
    A single parameter of an MCP tool.

    Instances are deeply immutable but not hashable, because they hold
    read-only mappings.

    Attributes:
        name: Original parameter name as declared by the server.
        description: Human readable description. Falls back to the
            schema ``title`` and is empty when neither is provided.
        schema: Deeply read-only JSON Schema fragment for this
            parameter. It may contain ``$ref`` pointers that resolve
            against ``Tool.definitions``.
        required: Whether the server requires this parameter.
        default: Default value declared by the server, or ``MISSING``
            when the schema does not declare one. A declared
            ``null`` default is stored as ``None``.
    """

    name: str
    description: str
    schema: Mapping[str, Any]
    required: bool
    default: Any = MISSING

    def __post_init__(self) -> None:
        """
        Freeze the schema so manual construction is deeply immutable.
        """
        object.__setattr__(self, "schema", _freeze(self.schema))


    @property
    def has_default(self) -> bool:
        """
        Whether the schema declares a default value.
        """
        return self.default is not MISSING


@dataclass(frozen=True)
class Tool:
    """
    An MCP tool ready to be converted into Python code.

    Instances are deeply immutable but not hashable, because they hold
    read-only mappings.

    Attributes:
        name: Original tool name as declared by the server.
        title: Optional human readable title, empty when not provided.
        description: Human readable description, empty when the
            server does not provide one.
        parameters: Parameters accepted by the tool, in the order
            declared by the server.
        definitions: Shared schema definitions from the root of the
            input schema (``$defs`` and legacy ``definitions``
            merged), used to resolve ``$ref`` pointers in the
            parameter schemas.
        additional_properties: Value of ``additionalProperties`` in
            the input schema: ``None`` when undeclared, otherwise a
            boolean or a schema describing the extra arguments.
        output_schema: JSON Schema of the structured result, or
            ``None`` when the server does not declare one.
        read_only: ``readOnlyHint`` annotation, ``None`` if absent.
        destructive: ``destructiveHint`` annotation, ``None`` if absent.
        idempotent: ``idempotentHint`` annotation, ``None`` if absent.
        open_world: ``openWorldHint`` annotation, ``None`` if absent.
    """

    name: str
    title: str = ""
    description: str = ""
    parameters: tuple[Parameter, ...] = field(default_factory=tuple)
    definitions: Mapping[str, Any] = field(
        default_factory=lambda: MappingProxyType({})
    )
    additional_properties: bool | Mapping[str, Any] | None = None
    output_schema: Mapping[str, Any] | None = None
    read_only: bool | None = None
    destructive: bool | None = None
    idempotent: bool | None = None
    open_world: bool | None = None

    @classmethod
    def from_sdk(cls, tool: SdkTool) -> "Tool":
        """
        Build a tool from the object returned by the MCP SDK.

        Args:
            tool: Tool as returned by ``Client.list_tools``.

        Returns:
            The equivalent internal tool, with its parameters,
            shared definitions, output schema and annotation hints
            extracted from the SDK object.
        """
        schema = tool.input_schema or {}

        raw_properties = schema.get("properties")
        properties = raw_properties if isinstance(raw_properties, dict) else {}

        raw_required = schema.get("required")
        required = (
            set(raw_required)
            if isinstance(raw_required, (list, tuple, set))
            else set()
        )

        parameters = tuple(
            cls._build_parameter(name, definition, name in required)
            for name, definition in properties.items()
            if isinstance(definition, (dict, bool))
            and definition is not False
        )

        definitions: dict[str, Any] = {}
        for key in ("definitions", "$defs"):
            raw_definitions = schema.get(key)
            if isinstance(raw_definitions, dict):
                definitions.update(raw_definitions)

        raw_additional = schema.get("additionalProperties")
        additional_properties = (
            _freeze(raw_additional)
            if isinstance(raw_additional, (bool, dict))
            else None
        )

        output_schema = (
            _freeze(tool.output_schema) if tool.output_schema else None
        )

        annotations = tool.annotations
        return cls(
            name=tool.name,
            title=tool.title or "",
            description=tool.description or "",
            parameters=parameters,
            definitions=_freeze(definitions),
            additional_properties=additional_properties,
            output_schema=output_schema,
            read_only=getattr(annotations, "read_only_hint", None),
            destructive=getattr(annotations, "destructive_hint", None),
            idempotent=getattr(annotations, "idempotent_hint", None),
            open_world=getattr(annotations, "open_world_hint", None),
        )

    @staticmethod
    def _build_parameter(
        name: str, definition: dict[str, Any] | bool, required: bool
    ) -> Parameter:
        """
        Build a parameter from one entry of the schema properties.

        Args:
            name: Property name.
            definition: JSON Schema fragment of the property. The
                boolean ``True`` means "accepts anything" and is
                treated as an empty schema.
            required: Whether the property is listed as required.

        Returns:
            The equivalent parameter.
        """
        fragment: dict[str, Any] = {} if definition is True else dict(definition)
        return Parameter(
            name=name,
            description=fragment.get("description") or fragment.get("title") or "",
            schema=_freeze(fragment),
            required=required,
            default=fragment.get("default", MISSING),
        )