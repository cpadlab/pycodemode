import typing
from types import MappingProxyType

import pytest

from pycodemode.converter.types import TypeConverter, TypeResult


def _compile_annotation(result: TypeResult) -> None:
    """
    Verify that a converted annotation is syntactically and runtime valid Python.

    Args:
        result: Converted type result to evaluate with its declared imports.
    """
    namespace = {name: getattr(typing, name) for name in result.imports}
    compiled = compile(result.annotation, "<annotation>", "eval")
    eval(compiled, namespace)


@pytest.mark.parametrize(
    ("schema", "expected"),
    [
        ({"type": "string"}, TypeResult("str")),
        ({"type": "string", "format": "date-time"}, TypeResult("str")),
        ({"type": "string", "format": "date"}, TypeResult("str")),
        ({"type": "string", "format": "uuid"}, TypeResult("str")),
        ({"type": "string", "format": "email"}, TypeResult("str")),
        ({"type": "string", "format": "uri"}, TypeResult("str")),
        ({"type": "integer"}, TypeResult("int")),
        ({"type": "number"}, TypeResult("float")),
        ({"type": "boolean"}, TypeResult("bool")),
        ({"type": "null"}, TypeResult("None")),
        ({}, TypeResult("Any", frozenset({"Any"}))),
        (True, TypeResult("Any", frozenset({"Any"}))),
        (False, TypeResult("Never", frozenset({"Never"}))),
        ({"type": "unknown"}, TypeResult("Any", frozenset({"Any"}))),
        ("not-a-schema", TypeResult("Any", frozenset({"Any"}))),
        ({"type": 123}, TypeResult("Any", frozenset({"Any"}))),
    ],
)
def test_primitives_and_fallback_schemas(schema, expected):
    """
    Primitive types map directly and empty, boolean or unknown schemas degrade safely.
    """
    result = TypeConverter().convert(schema)

    assert result == expected
    _compile_annotation(result)


@pytest.mark.parametrize(
    ("schema", "expected"),
    [
        ({"type": ["string", "null"]}, TypeResult("str | None")),
        ({"type": ("integer", "string", "integer")}, TypeResult("int | str")),
        ({"type": ["string", "unknown"]}, TypeResult("Any", frozenset({"Any"}))),
        ({"type": [123]}, TypeResult("Any", frozenset({"Any"}))),
        ({"type": []}, TypeResult("Any", frozenset({"Any"}))),
    ],
)
def test_type_as_list(schema, expected):
    """
    A list of types becomes a deduplicated union.
    """
    result = TypeConverter().convert(schema)

    assert result == expected
    _compile_annotation(result)


@pytest.mark.parametrize(
    ("schema", "expected"),
    [
        (
            {"enum": ["a", "b"], "type": "string"},
            TypeResult("Literal['a', 'b']", frozenset({"Literal"})),
        ),
        (
            {"enum": (1, 2)},
            TypeResult("Literal[1, 2]", frozenset({"Literal"})),
        ),
        (
            {"enum": [True, False]},
            TypeResult("Literal[True, False]", frozenset({"Literal"})),
        ),
        (
            {"enum": [None]},
            TypeResult("Literal[None]", frozenset({"Literal"})),
        ),
        (
            {"enum": ["a", 1, True, None]},
            TypeResult("Literal['a', 1, True, None]", frozenset({"Literal"})),
        ),
        ({"enum": []}, TypeResult("Any", frozenset({"Any"}))),
        ({"enum": [{"a": 1}]}, TypeResult("Any", frozenset({"Any"}))),
        ({"enum": [["a"]]}, TypeResult("Any", frozenset({"Any"}))),
        ({"enum": "not-a-list"}, TypeResult("Any", frozenset({"Any"}))),
        (
            {"const": "fixed", "type": "string"},
            TypeResult("Literal['fixed']", frozenset({"Literal"})),
        ),
        (
            {"const": None},
            TypeResult("Literal[None]", frozenset({"Literal"})),
        ),
        ({"const": {"nested": True}}, TypeResult("Any", frozenset({"Any"}))),
    ],
)
def test_enum_and_const(schema, expected):
    """
    Valid enum and const schemas produce Literal annotations and override type.
    """
    result = TypeConverter().convert(schema)

    assert result == expected
    _compile_annotation(result)


@pytest.mark.parametrize(
    ("schema", "expected"),
    [
        (
            {"anyOf": [{"type": "string"}, {"type": "integer"}, {"type": "string"}]},
            TypeResult("str | int"),
        ),
        (
            {"oneOf": ({"type": "boolean"}, {"type": "null"}, {"type": "boolean"})},
            TypeResult("bool | None"),
        ),
        ({"anyOf": [{"type": "string"}]}, TypeResult("str")),
        ({"oneOf": [{"type": "integer"}]}, TypeResult("int")),
        (
            {"anyOf": [{"type": "string"}, {}]},
            TypeResult("Any", frozenset({"Any"})),
        ),
        ({"anyOf": "bad"}, TypeResult("Any", frozenset({"Any"}))),
        ({"type": "string", "nullable": True}, TypeResult("str | None")),
        (
            {"type": ["string", "null"], "nullable": True},
            TypeResult("str | None"),
        ),
    ],
)
def test_unions_and_nullable(schema, expected):
    """
    anyOf, oneOf and nullable produce deduplicated unions and collapse Any.
    """
    result = TypeConverter().convert(schema)

    assert result == expected
    _compile_annotation(result)


def test_all_of_cases():
    """
    allOf preserves single branches, merges object properties and degrades otherwise.
    """
    definitions = {"Item": {"type": "object"}}
    converter = TypeConverter(definitions)

    single = converter.convert({"allOf": [{"type": "string"}]})
    merged = converter.convert(
        {
            "allOf": [
                {"type": "object", "properties": {"id": {"type": "string"}}},
                {
                    "type": "object",
                    "properties": {"item": {"$ref": "#/$defs/Item"}},
                },
            ]
        }
    )
    mixed = converter.convert(
        {"allOf": [{"type": "string"}, {"type": "integer"}]}
    )
    non_mapping = converter.convert({"allOf": [True, {"properties": {}}]})
    empty = converter.convert({"allOf": []})

    assert single == TypeResult("str")
    assert merged == TypeResult(
        "dict[str, Any]", frozenset({"Any"}), frozenset({"Item"})
    )
    assert mixed == TypeResult("Any", frozenset({"Any"}))
    assert non_mapping == TypeResult("Any", frozenset({"Any"}))
    assert empty == TypeResult("Any", frozenset({"Any"}))
    for result in (single, merged, mixed, non_mapping, empty):
        _compile_annotation(result)


@pytest.mark.parametrize(
    ("schema", "expected"),
    [
        ({"type": "array", "items": {"type": "string"}}, TypeResult("list[str]")),
        ({"type": "array"}, TypeResult("list[Any]", frozenset({"Any"}))),
        (
            {"type": "array", "items": {"type": "array", "items": {"type": "integer"}}},
            TypeResult("list[list[int]]"),
        ),
        (
            {"type": "array", "prefixItems": [{"type": "string"}, {"type": "integer"}]},
            TypeResult("tuple[str, int]"),
        ),
        (
            {"type": "array", "items": ({"type": "boolean"}, {"type": "number"})},
            TypeResult("tuple[bool, float]"),
        ),
        (
            {
                "type": "array",
                "prefixItems": [{"type": "string"}],
                "items": {"type": "integer"},
            },
            TypeResult("tuple[str]"),
        ),
        ({"items": {"type": "string"}}, TypeResult("list[str]")),
    ],
)
def test_arrays(schema, expected):
    """
    Array schemas map to list or fixed-length tuple annotations.
    """
    result = TypeConverter().convert(schema)

    assert result == expected
    _compile_annotation(result)


def test_objects_and_nested_references():
    """
    Objects convert to dict annotations while preserving references inside properties.
    """
    definitions = {
        "Address": {"type": "object", "properties": {"city": {"type": "string"}}},
        "Tag": {"type": "string"},
    }
    converter = TypeConverter(definitions)

    with_props = converter.convert(
        MappingProxyType(
            {
                "type": "object",
                "properties": MappingProxyType(
                    {
                        "address": {"$ref": "#/$defs/Address"},
                        "tags": {"type": "array", "items": {"$ref": "#/definitions/Tag"}},
                    }
                ),
            }
        )
    )
    additional_schema = converter.convert(
        {"type": "object", "additionalProperties": {"type": "integer"}}
    )
    additional_true = converter.convert(
        {"type": "object", "additionalProperties": True}
    )
    additional_false = converter.convert(
        {"type": "object", "additionalProperties": False}
    )
    bare_object = converter.convert({"type": "object"})
    inferred_object = converter.convert({"additionalProperties": {"type": "string"}})

    assert with_props == TypeResult(
        "dict[str, Any]",
        frozenset({"Any"}),
        frozenset({"Address", "Tag"}),
    )
    assert additional_schema == TypeResult("dict[str, int]")
    assert additional_true == TypeResult("dict[str, Any]", frozenset({"Any"}))
    assert additional_false == TypeResult("dict[str, Any]", frozenset({"Any"}))
    assert bare_object == TypeResult("dict[str, Any]", frozenset({"Any"}))
    assert inferred_object == TypeResult("dict[str, str]")
    for result in (
        with_props,
        additional_schema,
        additional_true,
        additional_false,
        bare_object,
        inferred_object,
    ):
        _compile_annotation(result)


def test_references_and_recursion():
    """
    Local refs resolve to PascalCase names without expanding recursive definitions.
    """
    definitions = {
        "Foo": {"type": "object"},
        "foo_bar": {"type": "string"},
        "http-config": {"type": "object"},
        "2fa": {"type": "string"},
        "Node": {
            "type": "object",
            "properties": {"next": {"$ref": "#/$defs/Node"}},
        },
    }
    converter = TypeConverter(definitions)

    assert converter.convert({"$ref": "#/$defs/Foo", "description": "ignored"}) == TypeResult(
        "Foo", references=frozenset({"Foo"})
    )
    assert converter.convert({"$ref": "#/definitions/foo_bar"}) == TypeResult(
        "FooBar", references=frozenset({"foo_bar"})
    )
    assert converter.convert({"$ref": "#/$defs/http-config"}) == TypeResult(
        "HttpConfig", references=frozenset({"http-config"})
    )
    assert converter.convert({"$ref": "#/$defs/2fa"}) == TypeResult(
        "_2fa", references=frozenset({"2fa"})
    )
    assert converter.convert({"$ref": "#/$defs/Node"}) == TypeResult(
        "Node", references=frozenset({"Node"})
    )
    assert converter.convert({"$ref": "#/$defs/Missing"}) == TypeResult(
        "Any", frozenset({"Any"})
    )
    assert converter.convert({"$ref": "https://example.com/schema.json"}) == TypeResult(
        "Any", frozenset({"Any"})
    )
    assert converter.convert({"$ref": 42}) == TypeResult(
        "Any", frozenset({"Any"})
    )


def test_converters_are_independent():
    """
    Separate TypeConverter instances resolve refs against their own definitions.
    """
    first = TypeConverter({"Alpha": {"type": "string"}})
    second = TypeConverter({"Beta": {"type": "integer"}})

    assert first.convert({"$ref": "#/$defs/Alpha"}) == TypeResult(
        "Alpha", references=frozenset({"Alpha"})
    )
    assert first.convert({"$ref": "#/$defs/Beta"}) == TypeResult(
        "Any", frozenset({"Any"})
    )
    assert second.convert({"$ref": "#/$defs/Beta"}) == TypeResult(
        "Beta", references=frozenset({"Beta"})
    )
    assert second.convert({"$ref": "#/$defs/Alpha"}) == TypeResult(
        "Any", frozenset({"Any"})
    )


def test_nullable_ref_preserves_none_and_reference():
    """
    A $ref schema with nullable: true produces <Ref> | None and keeps the reference.
    """
    converter = TypeConverter({"Address": {"type": "object"}})

    result = converter.convert({"$ref": "#/$defs/Address", "nullable": True})

    assert result == TypeResult(
        "Address | None", references=frozenset({"Address"})
    )
    assert converter.convert({"$ref": "#/$defs/Missing", "nullable": True}) == TypeResult(
        "Any", frozenset({"Any"})
    )


def test_any_union_preserves_references_from_other_branches():
    """
    Collapsing a union to Any still retains references from sibling branches.
    """
    converter = TypeConverter({"Item": {"type": "object"}})

    result = converter.convert(
        {"anyOf": [{"$ref": "#/$defs/Item"}, {}]}
    )

    assert result == TypeResult(
        "Any", frozenset({"Any"}), frozenset({"Item"})
    )
    _compile_annotation(result)


def test_inline_object_naming_examples():
    """
    Context-driven inline object synthesis follows the exact PascalCase path rules.
    """
    converter = TypeConverter()

    entities = converter.convert(
        {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "observations": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {"text": {"type": "string"}},
                        },
                    },
                },
            },
        },
        context="Entities",
    )
    assert entities.annotation == "list[EntitiesItem]"
    assert [name for name, _ in entities.generated] == [
        "EntitiesItem",
        "EntitiesItemObservationsItem",
    ]
    assert entities.references == frozenset(
        {"EntitiesItem", "EntitiesItemObservationsItem"}
    )

    edits = converter.convert(
        {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"oldText": {"type": "string"}},
            },
        },
        context="Edits",
    )
    assert edits.annotation == "list[EditsItem]"
    assert [name for name, _ in edits.generated] == ["EditsItem"]

    filt = converter.convert(
        {"type": "object", "properties": {"active": {"type": "boolean"}}},
        context="Filter",
    )
    assert filt.annotation == "Filter"
    assert [name for name, _ in filt.generated] == ["Filter"]

    user = converter.convert(
        {
            "type": "object",
            "properties": {
                "address": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                }
            },
        },
        context="User",
    )
    assert user.annotation == "User"
    assert [name for name, _ in user.generated] == ["User", "UserAddress"]

    search_result = converter.convert(
        {"type": "object", "properties": {"total": {"type": "integer"}}},
        context="SearchResult",
    )
    assert search_result.annotation == "SearchResult"
    assert [name for name, _ in search_result.generated] == ["SearchResult"]


def test_inline_object_edge_cases():
    """
    Objects with typed additionalProperties, empty properties or no context stay dict.
    """
    converter = TypeConverter({"Tag": {"type": "string"}})

    with_typed_extra = converter.convert(
        {
            "type": "object",
            "properties": {
                "tag": {"$ref": "#/$defs/Tag"},
                "meta": {
                    "type": "object",
                    "properties": {"k": {"type": "string"}},
                },
            },
            "additionalProperties": {
                "type": "object",
                "properties": {"v": {"type": "integer"}},
            },
        },
        context="Record",
    )
    assert with_typed_extra.annotation == "dict[str, Any]"
    assert with_typed_extra.references == frozenset(
        {"Tag", "RecordMeta", "RecordValue"}
    )
    assert [name for name, _ in with_typed_extra.generated] == [
        "RecordMeta",
        "RecordValue",
    ]

    empty_props = converter.convert(
        {"type": "object", "properties": {}}, context="Empty"
    )
    assert empty_props == TypeResult("dict[str, Any]", frozenset({"Any"}))

    without_context = converter.convert(
        {"type": "object", "properties": {"a": {"type": "string"}}}
    )
    assert without_context == TypeResult("dict[str, Any]", frozenset({"Any"}))

    repeated = converter.convert(
        {
            "anyOf": [
                {"type": "object", "properties": {"a": {"type": "string"}}},
                {"type": "object", "properties": {"a": {"type": "string"}}},
            ]
        },
        context="Choice",
    )
    assert repeated.annotation == "Choice"
    assert len(repeated.generated) == 1
