import re
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from pycodemode.converter.naming import NameAllocator
from pycodemode.converter.types import (
    TypeConverter,
    _child_context,
    _to_pascal_case,
)
from pycodemode.models import MISSING, Tool

_REF_PREFIXES = ("#/$defs/", "#/definitions/")


@dataclass(frozen=True)
class PreparedParameter:
    """
    Tool parameter resolved and ready for code generation.

    Attributes:
        original_name: Parameter name as declared by the MCP server.
        python_name: Unique Python identifier within the tool signature.
        description: Human readable description, empty when absent.
        annotation: Final Python type annotation, adjusted for optionality.
        required: Whether the server requires this parameter.
        has_default: Whether the schema declares a default value.
        default: Declared default value, or ``MISSING`` when undeclared.
        imports: Names that must be imported from ``typing``.
        references: Shared schema definition names referenced by the type.
    """

    original_name: str
    python_name: str
    description: str
    annotation: str
    required: bool
    has_default: bool
    default: Any
    imports: frozenset[str]
    references: frozenset[str]


@dataclass(frozen=True)
class PreparedTool:
    """
    MCP tool resolved and ready for the renderer to emit Python source.

    Attributes:
        original_name: Tool name as declared by the MCP server.
        python_name: Unique Python function name within the server scope.
        title: Optional human readable title, empty when absent.
        description: Human readable description, empty when absent.
        parameters: Prepared parameters in server-declared order.
        accepts_kwargs: Whether the tool accepts extra keyword arguments.
        kwargs_annotation: Value annotation for ``**kwargs`` when accepted.
        return_annotation: Return type annotation, defaulting to ``"Any"``.
        imports: Union of all ``typing`` imports needed by the tool.
        references: Union of all shared definitions referenced by the tool.
        definitions: Transitive closure of reachable frozen definitions,
            ordered by first appearance.
        read_only: ``readOnlyHint`` annotation, ``None`` if absent.
        destructive: ``destructiveHint`` annotation, ``None`` if absent.
        idempotent: ``idempotentHint`` annotation, ``None`` if absent.
        open_world: ``openWorldHint`` annotation, ``None`` if absent.
    """

    original_name: str
    python_name: str
    title: str
    description: str
    parameters: tuple[PreparedParameter, ...]
    accepts_kwargs: bool
    kwargs_annotation: str | None
    return_annotation: str
    imports: frozenset[str]
    references: frozenset[str]
    definitions: Mapping[str, Any]
    read_only: bool | None
    destructive: bool | None
    idempotent: bool | None
    open_world: bool | None


def _make_optional(annotation: str) -> str:
    """
    Append ``| None`` to an annotation when it does not already accept None.

    Args:
        annotation: Base Python type annotation string.

    Returns:
        The annotation allowing ``None`` without duplicating ``| None``.
    """
    if annotation in ("Any", "None") or annotation.endswith(" | None"):
        return annotation
    return f"{annotation} | None"


def _collect_refs(value: Any) -> list[str]:
    """
    Recursively extract local definition names referenced inside a schema.

    Args:
        value: Frozen or mutable JSON-like schema fragment.

    Returns:
        List of referenced definition names in traversal order.
    """
    found: list[str] = []
    if isinstance(value, Mapping):
        raw_ref = value.get("$ref")
        if isinstance(raw_ref, str):
            for prefix in _REF_PREFIXES:
                if raw_ref.startswith(prefix):
                    found.append(raw_ref[len(prefix):])
                    break
        for item in value.values():
            found.extend(_collect_refs(item))
    elif isinstance(value, (list, tuple)):
        for item in value:
            found.extend(_collect_refs(item))
    return found


def _reachable_definitions(
    root_references: list[str], definitions: Mapping[str, Any]
) -> MappingProxyType[str, Any]:
    """
    Compute the transitive closure of reachable definitions in stable order.

    Args:
        root_references: Ordered definition names directly referenced by
            a tool's parameters, kwargs or return annotation.
        definitions: All shared definitions declared on the tool.

    Returns:
        Read-only mapping containing only reachable definitions, preserving
        their original frozen schema objects and first-appearance order.
    """
    ordered: dict[str, Any] = {}
    pending = list(root_references)
    while pending:
        name = pending.pop(0)
        if name in ordered or name not in definitions:
            continue
        definition = definitions[name]
        ordered[name] = definition
        pending.extend(_collect_refs(definition))
    return MappingProxyType(ordered)


def _rewrite_names(annotation: str, rename_map: Mapping[str, str]) -> str:
    """
    Replace colliding synthesized definition names using whole-word matching.

    Args:
        annotation: Source text of a Python type annotation.
        rename_map: Mapping from original synthesized name to resolved name.

    Returns:
        The annotation with whole-identifier replacements applied.
    """
    if not rename_map:
        return annotation
    pattern = re.compile(
        r"\b("
        + "|".join(
            re.escape(name) for name in sorted(rename_map, key=len, reverse=True)
        )
        + r")\b"
    )
    return pattern.sub(lambda match: rename_map[match.group(0)], annotation)


def _register_generated(
    generated: tuple[tuple[str, Mapping[str, Any]], ...],
    merged: dict[str, Any],
) -> dict[str, str]:
    """
    Register synthesized definitions into ``merged``, resolving name collisions.

    Identical ``(name, schema)`` entries are deduplicated. Distinct schemas
    sharing a name receive ``_2``, ``_3``, ... suffixes so neither overwrites
    the other silently.

    Args:
        generated: Synthesized ``(name, frozen_schema)`` pairs.
        merged: Mutable mapping accumulating definitions for a tool.

    Returns:
        Rename map of names that changed due to a collision.
    """
    rename_map: dict[str, str] = {}
    for name, schema in generated:
        if name in merged and merged[name] == schema:
            continue
        candidate = name
        suffix = 2
        while candidate in merged:
            candidate = f"{name}_{suffix}"
            suffix += 1
        merged[candidate] = schema
        if candidate != name:
            rename_map[name] = candidate
    return rename_map


def _apply_rename(
    refs: frozenset[str], rename_map: Mapping[str, str]
) -> frozenset[str]:
    """
    Apply a collision rename map to a set of reference names.

    Args:
        refs: Original reference names.
        rename_map: Mapping from original name to resolved unique name.

    Returns:
        Updated frozenset of reference names.
    """
    if not rename_map:
        return refs
    return frozenset(rename_map.get(name, name) for name in refs)


def _collect_def_generated(
    reachable: Mapping[str, Any],
    converter: TypeConverter,
) -> tuple[tuple[str, Mapping[str, Any]], ...]:
    """
    Collect inline object definitions nested inside reachable ``$defs``.

    Args:
        reachable: Reachable shared definitions in appearance order.
        converter: ``TypeConverter`` configured with tool definitions.

    Returns:
        Ordered tuple of synthesized ``(name, frozen_schema)`` pairs.
    """
    found: list[tuple[str, Mapping[str, Any]]] = []
    for def_name, def_schema in reachable.items():
        if not isinstance(def_schema, Mapping):
            continue
        properties = def_schema.get("properties")
        if not isinstance(properties, Mapping):
            continue
        def_context = _to_pascal_case(def_name)
        for prop_name, prop_schema in properties.items():
            prop_result = converter.convert(
                prop_schema,
                context=_child_context(def_context, str(prop_name)),
            )
            for entry in prop_result.generated:
                if entry not in found:
                    found.append(entry)
    return tuple(found)


def prepare_tool(
    tool: Tool, allocator: NameAllocator | None = None
) -> PreparedTool:
    """
    Resolve an internal ``Tool`` into a renderer-ready ``PreparedTool``.

    Args:
        tool: Internal tool model extracted from the MCP SDK.
        allocator: Server-scoped name allocator for tool function names.
            Creates an isolated allocator when omitted.

    Returns:
        A frozen ``PreparedTool`` with resolved Python names, annotations,
        imports, references and reachable shared plus synthesized definitions.
    """
    tool_allocator = allocator if allocator is not None else NameAllocator()
    python_name = tool_allocator.allocate(tool.name)
    parameter_allocator = NameAllocator()
    converter = TypeConverter(tool.definitions)

    prepared_parameters: list[PreparedParameter] = []
    imports: set[str] = set()
    references: set[str] = set()
    ordered_references: list[str] = []

    pending_params: list[tuple[Any, Any]] = []
    for parameter in tool.parameters:
        type_result = converter.convert(
            parameter.schema, context=_to_pascal_case(parameter.name)
        )
        pending_params.append((parameter, type_result))
        ordered_references.extend(
            sorted(r for r in type_result.references if r in tool.definitions)
        )

    accepts_kwargs = False
    kwargs_result = None
    if tool.additional_properties is True:
        accepts_kwargs = True
        imports.add("Any")
    elif isinstance(tool.additional_properties, Mapping):
        kwargs_result = converter.convert(
            tool.additional_properties,
            context=f"{_to_pascal_case(tool.name)}Kwargs",
        )
        accepts_kwargs = True
        ordered_references.extend(
            sorted(
                r for r in kwargs_result.references if r in tool.definitions
            )
        )

    return_result = None
    if tool.output_schema is not None:
        return_result = converter.convert(
            tool.output_schema,
            context=f"{_to_pascal_case(tool.name)}Result",
        )
        ordered_references.extend(
            sorted(
                r for r in return_result.references if r in tool.definitions
            )
        )

    merged_definitions: dict[str, Any] = dict(
        _reachable_definitions(ordered_references, tool.definitions)
    )

    for parameter, type_result in pending_params:
        rename_map = _register_generated(
            type_result.generated, merged_definitions
        )
        annotation = _rewrite_names(type_result.annotation, rename_map)
        if not parameter.required and not parameter.has_default:
            annotation = _make_optional(annotation)
        param_refs = _apply_rename(type_result.references, rename_map)

        prepared_parameters.append(
            PreparedParameter(
                original_name=parameter.name,
                python_name=parameter_allocator.allocate(parameter.name),
                description=parameter.description,
                annotation=annotation,
                required=parameter.required,
                has_default=parameter.has_default,
                default=parameter.default if parameter.has_default else MISSING,
                imports=type_result.imports,
                references=param_refs,
            )
        )
        imports.update(type_result.imports)
        references.update(param_refs)

    kwargs_annotation: str | None = None
    if tool.additional_properties is True:
        kwargs_annotation = "Any"
    elif kwargs_result is not None:
        rename_map = _register_generated(
            kwargs_result.generated, merged_definitions
        )
        kwargs_annotation = _rewrite_names(
            kwargs_result.annotation, rename_map
        )
        kwargs_refs = _apply_rename(kwargs_result.references, rename_map)
        imports.update(kwargs_result.imports)
        references.update(kwargs_refs)

    if return_result is not None:
        rename_map = _register_generated(
            return_result.generated, merged_definitions
        )
        return_annotation = _rewrite_names(
            return_result.annotation, rename_map
        )
        return_refs = _apply_rename(return_result.references, rename_map)
        imports.update(return_result.imports)
        references.update(return_refs)
    else:
        return_annotation = "Any"
        imports.add("Any")

    def_generated = _collect_def_generated(
        dict(merged_definitions), converter
    )
    _register_generated(def_generated, merged_definitions)

    return PreparedTool(
        original_name=tool.name,
        python_name=python_name,
        title=tool.title,
        description=tool.description,
        parameters=tuple(prepared_parameters),
        accepts_kwargs=accepts_kwargs,
        kwargs_annotation=kwargs_annotation,
        return_annotation=return_annotation,
        imports=frozenset(imports),
        references=frozenset(references),
        definitions=MappingProxyType(merged_definitions),
        read_only=tool.read_only,
        destructive=tool.destructive,
        idempotent=tool.idempotent,
        open_world=tool.open_world,
    )
