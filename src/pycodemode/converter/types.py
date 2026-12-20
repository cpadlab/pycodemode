from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from pycodemode.converter.naming import to_python_name
from pycodemode.models import _freeze

_REF_PREFIXES = ("#/$defs/", "#/definitions/")


@dataclass(frozen=True)
class TypeResult:
    """
    Python type annotation produced from a JSON Schema fragment.

    Attributes:
        annotation: Source text of the Python type annotation, ready to be
            emitted into generated code.
        imports: Names that must be imported from ``typing`` so the
            annotation is valid. Empty when only built-in types are used.
        references: Original names of shared schema definitions referenced
            by the annotation. Empty when none are referenced.
        generated: Inline object definitions synthesized during conversion
            as ``(name, frozen_schema)`` pairs in first-appearance order.
    """

    annotation: str
    imports: frozenset[str] = field(default_factory=frozenset)
    references: frozenset[str] = field(default_factory=frozenset)
    generated: tuple[tuple[str, Mapping[str, Any]], ...] = field(
        default_factory=tuple
    )


_ANY = TypeResult("Any", frozenset({"Any"}))
_NEVER = TypeResult("Never", frozenset({"Never"}))
_NONE = TypeResult("None")
_PRIMITIVES: dict[str, TypeResult] = {
    "string": TypeResult("str"),
    "integer": TypeResult("int"),
    "number": TypeResult("float"),
    "boolean": TypeResult("bool"),
    "null": _NONE,
}


def _to_pascal_case(name: str) -> str:
    """
    Convert a definition name into a valid PascalCase Python identifier.

    Args:
        name: Original definition name from ``$defs`` or ``definitions``.

    Returns:
        A valid Python identifier in PascalCase.
    """
    snake = to_python_name(name)
    pascal = "".join(part.capitalize() for part in snake.split("_") if part)
    if not pascal or pascal[0].isdigit():
        return f"_{pascal}"
    return pascal


def _child_context(context: str | None, segment: str) -> str | None:
    """
    Append a PascalCase path segment to an inline naming context.

    Args:
        context: Parent PascalCase context name, or ``None`` when disabled.
        segment: Property name or ``"Item"`` segment to append.

    Returns:
        Extended context string, or ``None`` when ``context`` is ``None``.
    """
    if context is None:
        return None
    return f"{context}{_to_pascal_case(segment)}"


def _merge_generated(
    *sequences: tuple[tuple[str, Mapping[str, Any]], ...],
) -> tuple[tuple[str, Mapping[str, Any]], ...]:
    """
    Merge synthesized definition tuples preserving first-appearance order.

    Exact ``(name, schema)`` duplicates are emitted only once.

    Args:
        sequences: Tuples of ``(name, frozen_schema)`` pairs to combine.

    Returns:
        Deduplicated tuple of synthesized definitions in appearance order.
    """
    merged: list[tuple[str, Mapping[str, Any]]] = []
    for sequence in sequences:
        for entry in sequence:
            if entry not in merged:
                merged.append(entry)
    return tuple(merged)


def _is_literal_value(value: Any) -> bool:
    """
    Check whether a JSON value is valid inside ``typing.Literal``.

    Args:
        value: Candidate value from ``enum`` or ``const``.

    Returns:
        True when the value is a string, integer, boolean, bytes or None.
    """
    return value is None or isinstance(value, (str, int, bool, bytes))


def _merge_union(results: list[TypeResult]) -> TypeResult:
    """
    Combine multiple converted branches into a deduplicated union.

    Args:
        results: Converted type results for each union branch.

    Returns:
        ``Any`` when the list is empty or any branch is ``Any``, the single
        branch when only one unique annotation remains, or a ``|``-joined
        union preserving first-appearance order.
    """
    if not results:
        return _ANY

    annotations: list[str] = []
    seen: set[str] = set()
    imports: set[str] = set()
    references: set[str] = set()
    generated: tuple[tuple[str, Mapping[str, Any]], ...] = ()

    has_any = False
    for result in results:
        if result.annotation == "Any":
            has_any = True
        elif result.annotation not in seen:
            seen.add(result.annotation)
            annotations.append(result.annotation)
        imports.update(result.imports)
        references.update(result.references)
        generated = _merge_generated(generated, result.generated)

    if has_any:
        return TypeResult(
            "Any", frozenset({"Any"}), frozenset(references), generated
        )

    if len(annotations) == 1:
        return TypeResult(
            annotations[0], frozenset(imports), frozenset(references), generated
        )
    return TypeResult(
        " | ".join(annotations),
        frozenset(imports),
        frozenset(references),
        generated,
    )


def _merge_tuple(results: list[TypeResult]) -> TypeResult:
    """
    Combine element results into a fixed-length tuple annotation.

    Args:
        results: Converted type results for each positional item.

    Returns:
        A ``tuple[...]`` result carrying the union of imports, references
        and synthesized definitions.
    """
    imports: set[str] = set()
    references: set[str] = set()
    annotations: list[str] = []
    generated: tuple[tuple[str, Mapping[str, Any]], ...] = ()

    for result in results:
        annotations.append(result.annotation)
        imports.update(result.imports)
        references.update(result.references)
        generated = _merge_generated(generated, result.generated)

    return TypeResult(
        f"tuple[{', '.join(annotations)}]",
        frozenset(imports),
        frozenset(references),
        generated,
    )


class TypeConverter:
    """
    Translate JSON Schema fragments into Python type annotation source text.

    Instances are independent and do not share mutable state. Unresolved
    references, unknown keywords and malformed schemas degrade safely to
    ``Any``.

    Attributes:
        _definitions: Shared schema definitions used to validate ``$ref``
            targets without expanding them.
    """

    def __init__(self, definitions: Mapping[str, Any] | None = None) -> None:
        """
        Store the shared definitions available for ``$ref`` resolution.

        Args:
            definitions: Mapping of definition names to their JSON Schema
                fragments. Defaults to an empty mapping.
        """
        self._definitions: dict[str, Any] = (
            dict(definitions) if definitions else {}
        )


    def convert(
        self,
        schema: Mapping[str, Any] | bool,
        *,
        context: str | None = None,
    ) -> TypeResult:
        """
        Convert a JSON Schema fragment into its Python type annotation.

        When ``context`` is provided, inline object schemas with non-empty
        ``properties`` (and without a typed ``additionalProperties`` schema)
        are synthesized as named definitions under ``context`` and returned
        in ``TypeResult.generated``. When ``context`` is ``None``, inline
        objects degrade to ``dict[str, Any]``.

        Args:
            schema: Frozen or mutable JSON Schema mapping, or a boolean
                schema (``True`` accepts anything, ``False`` accepts nothing).
            context: Optional PascalCase naming context derived from the
                enclosing parameter, output or definition path.

        Returns:
            The resulting annotation along with required ``typing`` imports,
            referenced shared definition names and synthesized definitions.
        """
        if schema is True:
            return _ANY
        if schema is False:
            return _NEVER
        if not isinstance(schema, Mapping):
            return _ANY

        if "$ref" in schema:
            result = self._convert_ref(schema["$ref"])
            if schema.get("nullable") is True:
                return _merge_union([result, _NONE])
            return result

        return self._convert_schema_body(
            schema,
            include_none=schema.get("nullable") is True,
            context=context,
        )


    def _convert_schema_body(
        self,
        schema: Mapping[str, Any],
        include_none: bool,
        context: str | None,
    ) -> TypeResult:
        """
        Convert a non-reference mapping schema, optionally merging ``None``.

        Args:
            schema: JSON Schema mapping.
            include_none: Whether ``nullable: true`` requires merging ``None``
                into the resulting type or union.
            context: Optional PascalCase context for inline objects.

        Returns:
            The converted type result.
        """
        extra = [_NONE] if include_none else []

        if "const" in schema:
            return _merge_union([self._convert_literal([schema["const"]]), *extra])
        if "enum" in schema:
            return _merge_union([self._convert_literal(schema["enum"]), *extra])
        if "anyOf" in schema:
            return self._convert_union(schema["anyOf"], extra, context)
        if "oneOf" in schema:
            return self._convert_union(schema["oneOf"], extra, context)
        if "allOf" in schema:
            return _merge_union(
                [self._convert_all_of(schema["allOf"], context), *extra]
            )

        schema_type = schema.get("type")
        if isinstance(schema_type, (list, tuple)):
            branches = [
                self._convert_single_type(item, schema, context)
                for item in schema_type
            ]
            return _merge_union([*branches, *extra])
        if isinstance(schema_type, str):
            return _merge_union(
                [self._convert_single_type(schema_type, schema, context), *extra]
            )

        if "properties" in schema or "additionalProperties" in schema:
            return _merge_union([self._convert_object(schema, context), *extra])
        if "items" in schema or "prefixItems" in schema:
            return _merge_union([self._convert_array(schema, context), *extra])
        return _ANY


    def _convert_ref(self, ref: Any) -> TypeResult:
        """
        Resolve a local ``$ref`` against stored definitions without expanding.

        Args:
            ref: Raw ``$ref`` value from the schema.

        Returns:
            A reference to the PascalCase definition name when resolvable,
            otherwise ``Any``.
        """
        if not isinstance(ref, str):
            return _ANY
        for prefix in _REF_PREFIXES:
            if ref.startswith(prefix):
                name = ref[len(prefix):]
                if name in self._definitions:
                    return TypeResult(
                        _to_pascal_case(name),
                        references=frozenset({name}),
                    )
                return _ANY
        return _ANY


    def _convert_literal(self, values: Any) -> TypeResult:
        """
        Convert ``enum`` or ``const`` values into a ``Literal[...]`` type.

        Args:
            values: Sequence of candidate literal values.

        Returns:
            A ``Literal[...]`` result when all values are valid Python
            literals, otherwise ``Any``.
        """
        if not isinstance(values, (list, tuple)) or not values:
            return _ANY
        if not all(_is_literal_value(value) for value in values):
            return _ANY
        literals = ", ".join(repr(value) for value in values)
        return TypeResult(f"Literal[{literals}]", frozenset({"Literal"}))


    def _convert_union(
        self,
        branches: Any,
        extra: list[TypeResult],
        context: str | None,
    ) -> TypeResult:
        """
        Convert ``anyOf`` or ``oneOf`` branch sequences into a union.

        Args:
            branches: Sequence of branch schemas.
            extra: Additional branches to merge, such as ``None`` for
                ``nullable: true``.
            context: Optional PascalCase context for inline objects.

        Returns:
            The merged union result, or ``Any`` when malformed.
        """
        if not isinstance(branches, (list, tuple)):
            return _ANY
        return _merge_union(
            [
                *(self.convert(branch, context=context) for branch in branches),
                *extra,
            ]
        )


    def _convert_all_of(
        self, branches: Any, context: str | None
    ) -> TypeResult:
        """
        Convert ``allOf`` schemas, merging compatible object properties.

        Args:
            branches: Sequence of branch schemas.
            context: Optional PascalCase context for inline objects.

        Returns:
            The single branch, the merged object result when every branch
            is an object with ``properties``, or ``Any`` otherwise.
        """
        if not isinstance(branches, (list, tuple)) or not branches:
            return _ANY
        if len(branches) == 1:
            return self.convert(branches[0], context=context)

        merged_properties: dict[str, Any] = {}
        for branch in branches:
            if not isinstance(branch, Mapping):
                return _ANY
            properties = branch.get("properties")
            if not isinstance(properties, Mapping):
                return _ANY
            merged_properties.update(properties)
        return self._convert_object(
            {"type": "object", "properties": merged_properties},
            context,
        )


    def _convert_single_type(
        self,
        schema_type: Any,
        schema: Mapping[str, Any],
        context: str | None,
    ) -> TypeResult:
        """
        Convert a single JSON Schema ``type`` name.

        Args:
            schema_type: Declared JSON Schema type name.
            schema: Enclosing schema mapping for array/object details.
            context: Optional PascalCase context for inline objects.

        Returns:
            The converted type result, or ``Any`` for unknown types.
        """
        if not isinstance(schema_type, str):
            return _ANY
        primitive = _PRIMITIVES.get(schema_type)
        if primitive is not None:
            return primitive
        if schema_type == "array":
            return self._convert_array(schema, context)
        if schema_type == "object":
            return self._convert_object(schema, context)
        return _ANY


    def _convert_array(
        self, schema: Mapping[str, Any], context: str | None
    ) -> TypeResult:
        """
        Convert an array schema to ``list[...]`` or fixed-length ``tuple[...]``.

        Args:
            schema: Array schema mapping.
            context: Optional PascalCase context for inline item objects.

        Returns:
            The converted array type result.
        """
        item_context = _child_context(context, "Item")
        if "prefixItems" in schema:
            prefix_items = schema["prefixItems"]
            if isinstance(prefix_items, (list, tuple)) and prefix_items:
                return _merge_tuple(
                    [
                        self.convert(item, context=item_context)
                        for item in prefix_items
                    ]
                )
        if "items" in schema:
            items = schema["items"]
            if isinstance(items, (list, tuple)) and items:
                return _merge_tuple(
                    [self.convert(item, context=item_context) for item in items]
                )
            item_result = self.convert(items, context=item_context)
            return TypeResult(
                f"list[{item_result.annotation}]",
                item_result.imports,
                item_result.references,
                item_result.generated,
            )
        return TypeResult("list[Any]", frozenset({"Any"}))


    def _convert_object(
        self, schema: Mapping[str, Any], context: str | None
    ) -> TypeResult:
        """
        Convert an object schema, synthesizing inline definitions when named.

        Args:
            schema: Object schema mapping.
            context: Optional PascalCase context for inline objects.

        Returns:
            A reference to the synthesized definition when ``context`` is set
            and the schema has non-empty ``properties`` without typed
            ``additionalProperties``; ``dict[str, <value>]`` when only
            ``additionalProperties`` carries a schema; otherwise
            ``dict[str, Any]`` with nested references and generated definitions.
        """
        properties = schema.get("properties")
        additional = schema.get("additionalProperties")

        if isinstance(properties, Mapping) and properties:
            references: set[str] = set()
            nested_generated: tuple[tuple[str, Mapping[str, Any]], ...] = ()
            for prop_name, property_schema in properties.items():
                prop_result = self.convert(
                    property_schema,
                    context=_child_context(context, str(prop_name)),
                )
                references.update(prop_result.references)
                nested_generated = _merge_generated(
                    nested_generated, prop_result.generated
                )

            if isinstance(additional, Mapping):
                extra_result = self.convert(
                    additional, context=_child_context(context, "Value")
                )
                references.update(extra_result.references)
                nested_generated = _merge_generated(
                    nested_generated, extra_result.generated
                )
                return TypeResult(
                    "dict[str, Any]",
                    frozenset({"Any"}),
                    frozenset(references),
                    nested_generated,
                )

            if context is not None:
                frozen_schema = _freeze(schema)
                references.add(context)
                generated = _merge_generated(
                    ((context, frozen_schema),), nested_generated
                )
                return TypeResult(
                    context,
                    frozenset(),
                    frozenset(references),
                    generated,
                )

            return TypeResult(
                "dict[str, Any]",
                frozenset({"Any"}),
                frozenset(references),
                nested_generated,
            )

        if isinstance(properties, Mapping):
            return TypeResult("dict[str, Any]", frozenset({"Any"}))

        if isinstance(additional, Mapping):
            value_result = self.convert(
                additional, context=_child_context(context, "Value")
            )
            return TypeResult(
                f"dict[str, {value_result.annotation}]",
                value_result.imports,
                value_result.references,
                value_result.generated,
            )
        return TypeResult("dict[str, Any]", frozenset({"Any"}))
