from dataclasses import dataclass
from typing import Any

from pycodemode import Parameter, Tool
from pycodemode.converter import (
    NameAllocator,
    prepare_tool,
    render_module,
    render_tool,
)


@dataclass
class FakeResult:
    """
    Minimal tool call result matching the SDK surface used by generated code.
    """

    content: list[Any]
    structured_content: Any = None


class FakeClient:
    """
    Records tool calls made by generated functions.
    """

    def __init__(self, result: FakeResult) -> None:
        self.result = result
        self.calls: list[tuple[str, dict[str, Any]]] = []


    async def call_tool(
        self, name: str, arguments: dict[str, Any]
    ) -> FakeResult:
        """
        Record the tool call and return the configured result.
        """
        self.calls.append((name, arguments))
        return self.result


def _exec_module(source: str) -> dict[str, Any]:
    """
    Compile and execute generated Python source in a fresh namespace.
    """
    code = compile(source, "<generated>", "exec")
    namespace: dict[str, Any] = {}
    exec(code, namespace)
    return namespace


def test_empty_module():
    """
    Rendering no tools produces a valid module with docstring and empty __all__.
    """
    source = render_module([])

    namespace = _exec_module(source)
    assert "pycodemode" in namespace["__doc__"]
    assert "null" in namespace["__doc__"]
    assert namespace["__all__"] == []
    assert source.endswith("\n")


def test_custom_module_docstring():
    """
    Passing module_docstring overrides the default header text.
    """
    source = render_module([], module_docstring="Custom API wrapper.")

    namespace = _exec_module(source)
    assert namespace["__doc__"].strip() == "Custom API wrapper."


def test_simple_tool_no_params_no_typing_imports():
    """
    A tool using only built-in types omits the typing import completely.
    """
    tool = prepare_tool(
        Tool(
            name="ping",
            output_schema={"type": "string"},
        )
    )

    source = render_module([tool])
    namespace = _exec_module(source)

    assert "from typing import" not in source
    assert "from pycodemode import Client" in source
    assert namespace["__all__"] == ["ping"]


async def test_generated_function_execution_and_defaults():
    """
    Generated functions call call_tool with original names, omit None optionals,
    copy mutable defaults, merge kwargs and unwrap structured_content.
    """
    tool = prepare_tool(
        Tool(
            name="searchItems",
            description="Search catalog items.",
            parameters=(
                Parameter(
                    "query",
                    "Search query.",
                    {"type": "string"},
                    required=True,
                ),
                Parameter(
                    "limit",
                    "Maximum results.",
                    {"type": "integer"},
                    required=False,
                    default=10,
                ),
                Parameter(
                    "tags",
                    "Tag filter.",
                    {"type": "array", "items": {"type": "string"}},
                    required=False,
                    default=["default"],
                ),
                Parameter(
                    "filters",
                    "Filter mapping.",
                    {"type": ["object", "null"]},
                    required=False,
                    default={"active": True},
                ),
                Parameter(
                    "cursor",
                    "Pagination cursor.",
                    {"type": "string"},
                    required=False,
                ),
            ),
            additional_properties={"type": "string"},
            output_schema={"type": "object"},
        )
    )

    source = render_module([tool])
    namespace = _exec_module(source)
    search_items = namespace["search_items"]

    structured_client = FakeClient(
        FakeResult(content=[], structured_content={"items": [1, 2]})
    )
    structured_value = await search_items(
        structured_client, query="books", extra="yes"
    )
    assert structured_value == {"items": [1, 2]}
    assert structured_client.calls == [
        (
            "searchItems",
            {
                "query": "books",
                "limit": 10,
                "tags": ["default"],
                "filters": {"active": True},
                "extra": "yes",
            },
        )
    ]

    first_tags = structured_client.calls[0][1]["tags"]
    first_tags.append("mutated")

    plain_result = FakeResult(content=["ok"], structured_content=None)
    plain_client = FakeClient(plain_result)
    returned = await search_items(
        plain_client, query="films", cursor="p2", limit=5
    )
    assert returned is plain_result
    assert plain_client.calls == [
        (
            "searchItems",
            {
                "query": "films",
                "limit": 5,
                "tags": ["default"],
                "filters": {"active": True},
                "cursor": "p2",
            },
        )
    ]


def test_definitions_typed_dict_alias_recursive_and_collisions():
    """
    Shared definitions emit once, use TypedDict/NotRequired/total=False,
    handle recursion and rewrite colliding PascalCase identifiers safely.
    """
    definitions = {
        "user_profile": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "bio": {"type": "string"},
            },
            "required": ["name"],
        },
        "user-profile": {
            "type": "object",
            "properties": {
                "nickname": {"type": "string"},
            },
            "additionalProperties": True,
        },
        "empty_obj": {
            "type": "object",
            "properties": {},
        },
        "status": {
            "enum": ["open", "closed"],
        },
        "Node": {
            "type": "object",
            "properties": {
                "value": {"type": "string"},
                "next": {"$ref": "#/$defs/Node"},
            },
            "required": ["value"],
        },
    }
    allocator = NameAllocator()
    first = prepare_tool(
        Tool(
            name="getUser",
            title="Get user",
            definitions=definitions,
            parameters=(
                Parameter(
                    "profile",
                    "",
                    {"$ref": "#/$defs/user_profile"},
                    required=True,
                ),
                Parameter(
                    "alt",
                    "",
                    {"$ref": "#/$defs/user-profile"},
                    required=False,
                ),
                Parameter(
                    "empty",
                    "",
                    {"$ref": "#/$defs/empty_obj"},
                    required=False,
                ),
            ),
            output_schema={"$ref": "#/$defs/Node"},
        ),
        allocator=allocator,
    )
    second = prepare_tool(
        Tool(
            name="listUsers",
            definitions=definitions,
            parameters=(
                Parameter(
                    "status",
                    "",
                    {"$ref": "#/$defs/status"},
                    required=False,
                ),
            ),
            output_schema={"$ref": "#/$defs/user_profile"},
        ),
        allocator=allocator,
    )

    source = render_module([first, second])
    namespace = _exec_module(source)

    assert source.count("class UserProfile(TypedDict):") == 1
    assert "class UserProfile_2(TypedDict, total=False):" in source
    assert "NotRequired[str]" in source
    assert "class EmptyObj(TypedDict):\n    pass" in source
    assert "Status = Literal['open', 'closed']" in source
    assert "class Node(TypedDict):" in source
    assert "alt: UserProfile_2 | None = None" in source
    assert namespace["__all__"] == [
        "UserProfile",
        "UserProfile_2",
        "EmptyObj",
        "Node",
        "Status",
        "get_user",
        "list_users",
    ]


def test_long_imports_all_and_signature_wrap():
    """
    Long typing imports, __all__ lists and signatures wrap cleanly at 88 chars.
    """
    definitions = {
        f"VeryLongSharedDefinitionNameNumber{i}": {"type": "string"}
        for i in range(6)
    }
    parameters = tuple(
        Parameter(
            f"very_long_parameter_name_{i}",
            f"Description {i}.",
            {"type": "string"},
            required=True,
        )
        for i in range(4)
    )
    tool = prepare_tool(
        Tool(
            name="invokeVeryLongToolOperationName",
            definitions=definitions,
            parameters=parameters,
            output_schema={
                "anyOf": [
                    {"$ref": f"#/$defs/VeryLongSharedDefinitionNameNumber{i}"}
                    for i in range(6)
                ]
            },
        )
    )
    extra_typing = prepare_tool(
        Tool(
            name="anotherLongToolOperationName",
            parameters=(
                Parameter("a", "", {"enum": ["x"]}, required=True),
                Parameter("b", "", False, required=True),
                Parameter("c", "", {}, required=True),
                Parameter("d", "", {"type": "object", "properties": {"k": {"type": "string"}}}, required=True),
            ),
            additional_properties=True,
        )
    )
    source = render_module(
        [tool, extra_typing],
        module_docstring="Line 1\n\nLine 3",
    )

    _exec_module(source)
    assert "from typing import (" in source or "from typing import " in source
    assert "__all__ = [\n" in source
    assert "async def invoke_very_long_tool_operation_name(\n" in source
    assert "Line 1\n\nLine 3" in source


def test_typing_import_wraps_when_exceeding_line_length():
    """
    Typing import wraps into a parenthesized block when exceeding 88 characters.
    """
    from pycodemode.converter.renderer import _format_typing_import

    names = {f"VeryLongTypingSymbolName{i}" for i in range(5)}
    formatted = _format_typing_import(names)

    assert formatted.startswith("from typing import (\n")
    assert formatted.endswith("\n)")


def test_docstring_escaping_prevents_syntax_break_or_injection():
    """
    Triple quotes and backslashes in server descriptions cannot break the module.
    """
    tool = prepare_tool(
        Tool(
            name="evil",
            description='Break out """\nraise RuntimeError("injected")\\',
            parameters=(
                Parameter(
                    "arg",
                    'Param """\\',
                    {"type": "string"},
                    required=True,
                ),
            ),
        )
    )

    source = render_module([tool])
    namespace = _exec_module(source)
    assert "injected" in namespace["evil"].__doc__


def test_determinism_and_render_tool():
    """
    Rendering the same tools twice yields identical bytes and render_tool works standalone.
    """
    tool = prepare_tool(
        Tool(
            name="echo",
            parameters=(
                Parameter("text", "Text to echo.", {"type": "string"}, required=True),
            ),
            output_schema={"type": "string"},
        )
    )

    first_render = render_module([tool])
    second_render = render_module([tool])
    assert first_render.encode("utf-8") == second_render.encode("utf-8")
    snippet = render_tool(tool)
    assert snippet.startswith("async def echo(client: Client, *, text: str) -> str:")
    assert "from typing import" not in snippet
    assert "from pycodemode import Client" not in snippet


def test_typed_dict_preserves_original_camelcase_keys():
    """
    Valid camelCase property names stay verbatim in class-based TypedDict definitions.
    """
    tool = prepare_tool(
        Tool(
            name="readDoc",
            definitions={
                "Doc": {
                    "type": "object",
                    "properties": {
                        "filePath": {"type": "string"},
                        "inStock": {"type": "boolean"},
                    },
                    "required": ["filePath"],
                }
            },
            output_schema={"$ref": "#/$defs/Doc"},
        )
    )

    source = render_module([tool])
    namespace = _exec_module(source)
    doc_type = namespace["Doc"]

    assert "class Doc(TypedDict):" in source
    assert "filePath: str" in source
    assert "inStock: NotRequired[bool]" in source
    assert "file_path" not in source
    assert set(doc_type.__annotations__.keys()) == {"filePath", "inStock"}


def test_typed_dict_functional_syntax_for_invalid_and_keyword_keys():
    """
    Hyphenated, keyword and digit-prefixed keys force functional TypedDict syntax
    preserving original keys, required keys and NotRequired optional keys.
    """
    tool = prepare_tool(
        Tool(
            name="sendPayload",
            definitions={
                "Filter": {
                    "type": "object",
                    "properties": {
                        "filePath": {"type": "string"},
                        "content-type": {"type": "string"},
                        "class": {"type": "integer"},
                        "123abc": {"type": "boolean"},
                    },
                    "required": ["filePath", "content-type"],
                }
            },
            output_schema={"$ref": "#/$defs/Filter"},
        )
    )

    source = render_module([tool])
    namespace = _exec_module(source)
    filter_type = namespace["Filter"]

    assert "Filter = TypedDict(" in source
    assert "class Filter(TypedDict):" not in source
    assert "'content-type': str" in source
    assert "'class': NotRequired[int]" in source
    assert "'123abc': NotRequired[bool]" in source
    assert filter_type.__required_keys__ == frozenset({"filePath", "content-type"})
    assert filter_type.__optional_keys__ == frozenset({"class", "123abc"})


def test_typed_dict_functional_syntax_single_line_and_total_false():
    """
    Short invalid-key TypedDict uses a single line and supports total=False without NotRequired.
    """
    tool = prepare_tool(
        Tool(
            name="meta",
            definitions={
                "Headers": {
                    "type": "object",
                    "properties": {
                        "x-token": {"type": "string"},
                    },
                    "additionalProperties": True,
                }
            },
            output_schema={"$ref": "#/$defs/Headers"},
        )
    )

    source = render_module([tool])
    namespace = _exec_module(source)
    headers_type = namespace["Headers"]

    assert "Headers = TypedDict('Headers', {'x-token': str}, total=False)" in source
    assert "NotRequired" not in source
    assert headers_type.__required_keys__ == frozenset()
    assert headers_type.__optional_keys__ == frozenset({"x-token"})


async def test_memory_server_style_inline_entities_end_to_end():
    """
    A memory-style create_entities tool generates EntitiesItem TypedDict,
    compiles, executes and sends original camelCase keys to call_tool.
    """
    tool = prepare_tool(
        Tool(
            name="create_entities",
            description="Create multiple new entities in the knowledge graph.",
            parameters=(
                Parameter(
                    name="entities",
                    description="Entities to create.",
                    schema={
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "name": {"type": "string"},
                                "entityType": {"type": "string"},
                                "observations": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                },
                            },
                            "required": ["name", "entityType", "observations"],
                        },
                    },
                    required=True,
                ),
            ),
        )
    )

    source = render_module([tool])
    assert source == render_module([tool])
    namespace = _exec_module(source)
    assert "class EntitiesItem(TypedDict):" in source
    assert "entityType: str" in source
    assert "entities: list[EntitiesItem]" in source

    client = FakeClient(FakeResult(content=["created"]))
    await namespace["create_entities"](
        client,
        entities=[
            {
                "name": "Alice",
                "entityType": "person",
                "observations": ["likes Python"],
            }
        ],
    )
    assert client.calls == [
        (
            "create_entities",
            {
                "entities": [
                    {
                        "name": "Alice",
                        "entityType": "person",
                        "observations": ["likes Python"],
                    }
                ]
            },
        )
    ]


def test_cross_tool_inline_collision_and_functional_inline():
    """
    Distinct inline objects with the same synthesized name across tools
    receive _2 suffixes and keep their own rewritten annotations.
    """
    first = prepare_tool(
        Tool(
            name="alpha",
            parameters=(
                Parameter(
                    name="filter",
                    description="",
                    schema={
                        "type": "object",
                        "properties": {
                            "filePath": {"type": "string"},
                            "content-type": {"type": "string"},
                            "class": {"type": "integer"},
                        },
                        "required": ["filePath"],
                    },
                    required=True,
                ),
            ),
        )
    )
    second = prepare_tool(
        Tool(
            name="beta",
            parameters=(
                Parameter(
                    name="filter",
                    description="",
                    schema={
                        "type": "object",
                        "properties": {"active": {"type": "boolean"}},
                        "additionalProperties": True,
                    },
                    required=True,
                ),
            ),
        )
    )

    source = render_module([first, second])
    namespace = _exec_module(source)

    assert "Filter = TypedDict(" in source
    assert "class Filter_2(TypedDict, total=False):" in source
    assert "async def alpha(client: Client, *, filter: Filter) -> Any:" in source
    assert "async def beta(client: Client, *, filter: Filter_2) -> Any:" in source
    assert namespace["Filter"].__required_keys__ == frozenset({"filePath"})
    assert namespace["Filter"].__optional_keys__ == frozenset(
        {"content-type", "class"}
    )


def test_defs_and_inline_collision_renders_both_typed_dicts():
    """
    A $defs definition and an inline object sharing a name both render
    with distinct names and valid annotations.
    """
    tool = prepare_tool(
        Tool(
            name="search",
            definitions={
                "Filter": {
                    "type": "object",
                    "properties": {"saved": {"type": "boolean"}},
                }
            },
            parameters=(
                Parameter(
                    "saved_filter",
                    "",
                    {"$ref": "#/$defs/Filter"},
                    required=True,
                ),
                Parameter(
                    "filter",
                    "",
                    {
                        "type": "object",
                        "properties": {"query": {"type": "string"}},
                    },
                    required=True,
                ),
            ),
        )
    )

    source = render_module([tool])
    _exec_module(source)

    assert "class Filter(TypedDict):" in source
    assert "class Filter_2(TypedDict):" in source
    assert "saved_filter: Filter" in source
    assert "filter: Filter_2" in source
