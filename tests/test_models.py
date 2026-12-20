from dataclasses import FrozenInstanceError

import pytest
from mcp.types import Tool as SdkTool

from pycodemode.models import Parameter, Tool


def test_parameter_defaults_to_no_default_value():
    """
    A parameter created without default stores None as its default.
    """
    parameter = Parameter(
        name="path",
        description="File path",
        schema={"type": "string"},
        required=True,
    )

    assert parameter.default is None


def test_parameter_is_immutable():
    """
    Parameters are frozen and reject attribute assignment.
    """
    parameter = Parameter(
        name="path",
        description="File path",
        schema={"type": "string"},
        required=True,
    )

    with pytest.raises(FrozenInstanceError):
        parameter.name = "other"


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


def test_from_sdk_extracts_parameters():
    """
    Converting an SDK tool extracts name, description and parameters.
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
            schema={"type": "string", "description": "File path"},
            required=True,
            default=None,
        ),
        Parameter(
            name="encoding",
            description="Text encoding",
            schema={
                "type": "string",
                "description": "Text encoding",
                "default": "utf-8",
            },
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


def test_from_sdk_parameter_without_description():
    """
    A parameter without description converts to an empty description.
    """
    sdk_tool = SdkTool(
        name="read_file",
        description="Read a file",
        inputSchema={
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    )

    tool = Tool.from_sdk(sdk_tool)

    assert tool.parameters[0].description == ""
    assert tool.parameters[0].required is True