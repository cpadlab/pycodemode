from dataclasses import FrozenInstanceError
from types import MappingProxyType

import pytest
from mcp.types import Tool as SdkTool

from pycodemode.models import MISSING, Parameter, Tool


def test_parameter_defaults_to_no_default_value():
    """
    A parameter created without default stores MISSING and reports no default.
    """
    parameter = Parameter(
        name="path",
        description="File path",
        schema=MappingProxyType({"type": "string"}),
        required=True,
    )

    assert parameter.default is MISSING
    assert parameter.has_default is False
    assert repr(MISSING) == "MISSING"


def test_parameter_is_immutable():
    """
    Parameters are frozen and reject attribute and schema mutation.
    """
    parameter = Parameter(
        name="path",
        description="File path",
        schema=MappingProxyType({"type": "string"}),
        required=True,
    )

    with pytest.raises(FrozenInstanceError):
        parameter.name = "other"

    with pytest.raises(TypeError):
        parameter.schema["type"] = "integer"  # type: ignore[index]


def test_parameter_freezes_schema_on_manual_construction():
    """
    A manually constructed Parameter freezes nested dicts and lists.
    """
    raw_schema = {
        "type": "object",
        "properties": {"tags": {"type": "array", "enum": ["a", "b"]}},
    }
    parameter = Parameter(
        name="payload",
        description="Request payload",
        schema=raw_schema,
        required=True,
    )

    assert isinstance(parameter.schema, MappingProxyType)
    assert isinstance(parameter.schema["properties"], MappingProxyType)
    assert isinstance(parameter.schema["properties"]["tags"]["enum"], tuple)
    with pytest.raises(TypeError):
        parameter.schema["type"] = "string"  # type: ignore[index]
    raw_schema["type"] = "array"
    assert parameter.schema["type"] == "object"


def test_tool_defaults_to_no_parameters():
    """
    A tool created without parameters stores an empty tuple.
    """
    tool = Tool(name="ping", description="Ping the server")

    assert tool.parameters == ()


def test_tool_is_immutable():
    """
    Tools are frozen and reject attribute assignment.
    """
    tool = Tool(name="ping", description="Ping the server")

    with pytest.raises(FrozenInstanceError):
        tool.name = "pong"


def test_from_sdk_extracts_parameters_in_order():
    """
    Converting an SDK tool extracts name, description and parameters in order.
    """
    sdk_tool = SdkTool(
        name="read_file",
        description="Read a file",
        inputSchema={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File path"},
                "encoding": {
                    "type": "string",
                    "description": "Text encoding",
                    "default": "utf-8",
                },
            },
            "required": ["path"],
        },
    )

    tool = Tool.from_sdk(sdk_tool)

    assert tool.name == "read_file"
    assert tool.description == "Read a file"
    assert tool.parameters == (
        Parameter(
            name="path",
            description="File path",
            schema=MappingProxyType({"type": "string", "description": "File path"}),
            required=True,
            default=MISSING,
        ),
        Parameter(
            name="encoding",
            description="Text encoding",
            schema=MappingProxyType(
                {
                    "type": "string",
                    "description": "Text encoding",
                    "default": "utf-8",
                }
            ),
            required=False,
            default="utf-8",
        ),
    )


def test_from_sdk_without_description():
    """
    A tool without description converts to an empty description.
    """
    sdk_tool = SdkTool(
        name="ping",
        description=None,
        inputSchema={"type": "object", "properties": {}},
    )

    tool = Tool.from_sdk(sdk_tool)

    assert tool.description == ""
    assert tool.parameters == ()


def test_from_sdk_without_properties():
    """
    A schema without properties converts to a tool without parameters.
    """
    sdk_tool = SdkTool(
        name="ping",
        description="Ping the server",
        inputSchema={"type": "object"},
    )

    tool = Tool.from_sdk(sdk_tool)

    assert tool.parameters == ()


def test_from_sdk_handles_null_properties_and_required():
    """
    Null properties or required fields degrade safely to empty collections.
    """
    sdk_tool = SdkTool(
        name="ping",
        description="Ping the server",
        inputSchema={"type": "object", "properties": None, "required": None},
    )

    tool = Tool.from_sdk(sdk_tool)

    assert tool.parameters == ()


def test_from_sdk_parameter_without_description_and_explicit_none_default():
    """
    Missing description becomes empty string and explicit null default is preserved.
    """
    sdk_tool = SdkTool(
        name="read_file",
        description="Read a file",
        inputSchema={
            "type": "object",
            "properties": {
                "path": {"type": "string", "default": None},
            },
            "required": ["path"],
        },
    )

    tool = Tool.from_sdk(sdk_tool)

    assert tool.parameters[0].description == ""
    assert tool.parameters[0].required is True
    assert tool.parameters[0].default is None
    assert tool.parameters[0].has_default is True


def test_from_sdk_extracts_definitions():
    """
    Shared schema definitions are merged from definitions and $defs.
    """
    sdk_tool = SdkTool(
        name="create_item",
        description="Create an item",
        inputSchema={
            "type": "object",
            "properties": {},
            "definitions": {"Legacy": {"type": "string"}},
            "$defs": {"Modern": {"type": "integer"}},
        },
    )

    tool = Tool.from_sdk(sdk_tool)

    assert tool.definitions == MappingProxyType(
        {"Legacy": {"type": "string"}, "Modern": {"type": "integer"}}
    )