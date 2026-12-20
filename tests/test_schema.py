from types import MappingProxyType

from pycodemode import (
    MISSING,
    Client,
    ConnectionFailedError,
    Parameter,
    PyCodeModeError,
    Tool,
    ToolCallError,
)
from pycodemode.converter import (
    NameAllocator,
    PreparedParameter,
    PreparedTool,
    TypeConverter,
    TypeResult,
    prepare_tool,
    to_python_name,
)


def test_package_exports():
    """
    Top-level and converter packages expose their documented public APIs.
    """
    assert Client is not None
    assert Tool is not None
    assert Parameter is not None
    assert MISSING is not None
    assert issubclass(ConnectionFailedError, PyCodeModeError)
    assert issubclass(ToolCallError, PyCodeModeError)
    assert callable(to_python_name)
    assert NameAllocator is not None
    assert TypeConverter is not None
    assert TypeResult is not None
    assert PreparedParameter is not None
    assert PreparedTool is not None
    assert callable(prepare_tool)


def test_prepare_simple_tool_preserves_order_and_imports():
    """
    Preparing a simple tool resolves names, annotations, order and imports.
    """
    tool = Tool(
        name="readFile",
        title="Read file",
        description="Read text from disk",
        parameters=(
            Parameter(
                name="filePath",
                description="Path to file",
                schema={"type": "string"},
                required=True,
            ),
            Parameter(
                name="maxLines",
                description="Optional limit",
                schema={"type": "integer"},
                required=False,
            ),
            Parameter(
                name="mode",
                description="Open mode",
                schema={"enum": ["r", "rb"]},
                required=False,
                default="r",
            ),
        ),
    )

    prepared = prepare_tool(tool)

    assert prepared.original_name == "readFile"
    assert prepared.python_name == "read_file"
    assert prepared.title == "Read file"
    assert prepared.description == "Read text from disk"
    assert [p.python_name for p in prepared.parameters] == [
        "file_path",
        "max_lines",
        "mode",
    ]
    assert [p.annotation for p in prepared.parameters] == [
        "str",
        "int | None",
        "Literal['r', 'rb']",
    ]
    assert prepared.return_annotation == "Any"
    assert prepared.imports == frozenset({"Any", "Literal"})
    assert prepared.references == frozenset()
    assert prepared.definitions == MappingProxyType({})
    assert prepared.accepts_kwargs is False
    assert prepared.kwargs_annotation is None


def test_parameter_and_tool_name_collisions():
    """
    Parameter collisions stay local to a tool while tool collisions share the passed allocator.
    """
    first = Tool(
        name="readFile",
        parameters=(
            Parameter(
                name="readFile",
                description="",
                schema={"type": "string"},
                required=True,
            ),
            Parameter(
                name="read_file",
                description="",
                schema={"type": "string"},
                required=True,
            ),
        ),
    )
    second = Tool(name="read_file")
    allocator = NameAllocator()

    prepared_first = prepare_tool(first, allocator=allocator)
    prepared_second = prepare_tool(second, allocator=allocator)

    assert prepared_first.python_name == "read_file"
    assert prepared_second.python_name == "read_file_2"
    assert [p.python_name for p in prepared_first.parameters] == [
        "read_file",
        "read_file_2",
    ]


def test_required_and_default_combinations():
    """
    All four combinations of required/default adjust annotations and preserve MISSING vs None.
    """
    tool = Tool(
        name="configure",
        parameters=(
            Parameter("req_no_def", "", {"type": "string"}, required=True),
            Parameter(
                "req_with_def",
                "",
                {"type": "string"},
                required=True,
                default="abc",
            ),
            Parameter(
                "opt_with_def",
                "",
                {"type": "integer"},
                required=False,
                default=10,
            ),
            Parameter(
                "opt_with_null",
                "",
                {"type": "string"},
                required=False,
                default=None,
            ),
            Parameter("opt_no_def", "", {"type": "boolean"}, required=False),
            Parameter(
                "opt_already_none",
                "",
                {"type": ["string", "null"]},
                required=False,
            ),
            Parameter("opt_any", "", {}, required=False),
            Parameter("opt_null", "", {"type": "null"}, required=False),
        ),
    )

    prepared = prepare_tool(tool)
    by_name = {p.original_name: p for p in prepared.parameters}

    assert by_name["req_no_def"].annotation == "str"
    assert by_name["req_no_def"].has_default is False
    assert by_name["req_no_def"].default is MISSING

    assert by_name["req_with_def"].annotation == "str"
    assert by_name["req_with_def"].has_default is True
    assert by_name["req_with_def"].default == "abc"

    assert by_name["opt_with_def"].annotation == "int"
    assert by_name["opt_with_def"].has_default is True
    assert by_name["opt_with_def"].default == 10

    assert by_name["opt_with_null"].annotation == "str"
    assert by_name["opt_with_null"].has_default is True
    assert by_name["opt_with_null"].default is None

    assert by_name["opt_no_def"].annotation == "bool | None"
    assert by_name["opt_no_def"].has_default is False
    assert by_name["opt_no_def"].default is MISSING

    assert by_name["opt_already_none"].annotation == "str | None"
    assert by_name["opt_any"].annotation == "Any"
    assert by_name["opt_null"].annotation == "None"


def test_additional_properties_variants():
    """
    additional_properties controls accepts_kwargs and kwargs_annotation.
    """
    definitions = {"Meta": {"type": "object"}}

    with_true = prepare_tool(Tool(name="a", additional_properties=True))
    with_false = prepare_tool(Tool(name="b", additional_properties=False))
    with_none = prepare_tool(Tool(name="c", additional_properties=None))
    with_schema = prepare_tool(
        Tool(
            name="d",
            definitions=definitions,
            additional_properties={"$ref": "#/$defs/Meta"},
        )
    )

    assert with_true.accepts_kwargs is True
    assert with_true.kwargs_annotation == "Any"
    assert "Any" in with_true.imports

    assert with_false.accepts_kwargs is False
    assert with_false.kwargs_annotation is None

    assert with_none.accepts_kwargs is False
    assert with_none.kwargs_annotation is None

    assert with_schema.accepts_kwargs is True
    assert with_schema.kwargs_annotation == "Meta"
    assert with_schema.references == frozenset({"Meta"})
    assert list(with_schema.definitions.keys()) == ["Meta"]


def test_output_schema_and_annotations():
    """
    output_schema drives return_annotation and tool annotation hints are propagated verbatim.
    """
    tool = Tool(
        name="lookup",
        definitions={"Record": {"type": "object"}},
        output_schema={"type": "array", "items": {"$ref": "#/$defs/Record"}},
        read_only=True,
        destructive=False,
        idempotent=True,
        open_world=False,
    )

    prepared = prepare_tool(tool)

    assert prepared.return_annotation == "list[Record]"
    assert prepared.imports == frozenset()
    assert prepared.references == frozenset({"Record"})
    assert list(prepared.definitions.keys()) == ["Record"]
    assert prepared.read_only is True
    assert prepared.destructive is False
    assert prepared.idempotent is True
    assert prepared.open_world is False


def test_reachable_definitions_transitive_recursive_and_missing():
    """
    Only reachable definitions are kept, following transitive and cyclic refs safely.
    """
    definitions = {
        "Root": {
            "type": "object",
            "properties": {
                "child": {"$ref": "#/$defs/Child"},
                "items": ({"$ref": "#/definitions/Tag"},),
                "missing": {"$ref": "#/$defs/DoesNotExist"},
                "external": {"$ref": "https://example.com/other.json"},
                "self": {"$ref": "#/$defs/Root"},
            },
        },
        "Child": {
            "type": "object",
            "properties": {"parent": {"$ref": "#/$defs/Root"}},
        },
        "Tag": {"type": "string"},
        "Unused": {"type": "integer"},
    }
    tool = Tool(
        name="tree",
        definitions=definitions,
        parameters=(
            Parameter(
                name="root",
                description="",
                schema={"$ref": "#/$defs/Root"},
                required=True,
            ),
        ),
    )

    prepared = prepare_tool(tool)

    assert isinstance(prepared.definitions, MappingProxyType)
    assert list(prepared.definitions.keys()) == ["Root", "Child", "Tag"]
    assert "Unused" not in prepared.definitions
    assert "DoesNotExist" not in prepared.definitions
    assert prepared.definitions["Root"] is tool.definitions["Root"]


def test_inline_inside_defs_and_collisions():
    """
    Inline objects inside $defs are synthesized, and collisions with $defs
    receive _2 suffixes with rewritten annotations instead of overwriting.
    """
    tool = Tool(
        name="search",
        definitions={
            "User": {
                "type": "object",
                "properties": {
                    "address": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                    }
                },
            },
            "Filter": {
                "type": "object",
                "properties": {"existing": {"type": "boolean"}},
            },
            "Alias": {"type": "string"},
            "Flag": True,
        },
        parameters=(
            Parameter(
                name="user",
                description="",
                schema={"$ref": "#/$defs/User"},
                required=True,
            ),
            Parameter(
                name="filter",
                description="",
                schema={
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                },
                required=True,
            ),
            Parameter(
                name="alias",
                description="",
                schema={"$ref": "#/$defs/Alias"},
                required=False,
            ),
            Parameter(
                name="flag",
                description="",
                schema={"$ref": "#/$defs/Flag"},
                required=False,
            ),
        ),
        output_schema={
            "type": "object",
            "properties": {"query": {"type": "string"}},
        },
    )

    prepared = prepare_tool(tool)
    by_name = {p.original_name: p for p in prepared.parameters}

    assert "UserAddress" in prepared.definitions
    assert by_name["filter"].annotation == "Filter_2"
    assert by_name["filter"].references == frozenset({"Filter_2"})
    assert "Filter" in prepared.definitions
    assert "Filter_2" in prepared.definitions
    assert prepared.return_annotation == "SearchResult"
    assert "SearchResult" in prepared.definitions


def test_duplicate_identical_inline_deduplicated_in_schema():
    """
    An identical inline schema registered twice keeps a single definition.
    """
    inline = {"type": "object", "properties": {"id": {"type": "string"}}}
    tool = Tool(
        name="sync",
        definitions={"Payload": inline},
        parameters=(
            Parameter("payload", "", inline, required=True),
        ),
    )

    prepared = prepare_tool(tool)

    assert list(prepared.definitions.keys()) == ["Payload"]
    assert prepared.parameters[0].annotation == "Payload"
    assert prepared.parameters[0].references == frozenset({"Payload"})


def test_collect_def_generated_deduplicates_across_properties():
    """
    _collect_def_generated deduplicates identical entries returned from $defs.
    """
    from pycodemode.converter.schema import _collect_def_generated
    from pycodemode.converter.types import TypeConverter

    inline = {"type": "object", "properties": {"k": {"type": "string"}}}
    defs = {
        "Container": {
            "type": "object",
            "properties": {
                "items": {
                    "anyOf": [inline, inline],
                }
            },
        },
        "Other": {
            "type": "object",
            "properties": {
                "x": {"type": "object", "properties": {"k": {"type": "string"}}},
            },
        },
    }
    converter = TypeConverter(defs)

    found = _collect_def_generated(defs, converter)
    assert len(found) == 2
