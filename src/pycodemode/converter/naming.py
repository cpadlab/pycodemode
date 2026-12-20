import keyword
import re

_ACRONYM_BOUNDARY = re.compile(r"([A-Z]+)([A-Z][a-z])")
_WORD_BOUNDARY = re.compile(r"([a-z0-9])([A-Z])")
_INVALID_CHARS = re.compile(r"[^\w]+")
_REPEATED_UNDERSCORES = re.compile(r"_+")


def to_python_name(name: str) -> str:
    """
    Convert a server-declared name into a valid snake_case Python identifier.

    Preserves Unicode letters that are valid in Python identifiers, collapses
    invalid characters and repeated underscores, strips outer underscores,
    prefixes leading digits with an underscore, and appends an underscore to
    Python keywords.

    Args:
        name: Raw tool or parameter name as declared by the MCP server.

    Returns:
        A deterministic, valid Python identifier in snake_case. Returns
        ``"_"`` when the input is empty or contains only invalid characters.
    """
    normalized = _ACRONYM_BOUNDARY.sub(r"\1_\2", name)
    normalized = _WORD_BOUNDARY.sub(r"\1_\2", normalized)
    normalized = normalized.lower()
    normalized = _INVALID_CHARS.sub("_", normalized)
    normalized = _REPEATED_UNDERSCORES.sub("_", normalized)
    normalized = normalized.strip("_")

    if not normalized:
        return "_"
    if normalized[0].isdigit():
        normalized = f"_{normalized}"
    if keyword.iskeyword(normalized):
        normalized = f"{normalized}_"
    return normalized


class NameAllocator:
    """
    Allocate unique Python identifiers within a single naming scope.

    Collisions between distinct server names are resolved deterministically
    by appending an increasing numeric suffix starting at ``_2``. Repeating
    the same original name returns its previously allocated identifier
    without consuming a new suffix.

    Attributes:
        _by_original: Maps each original server name to its Python name.
        _by_python: Maps each allocated Python name back to its original name.
    """

    def __init__(self) -> None:
        """
        Initialize an empty, independent allocator scope.
        """
        self._by_original: dict[str, str] = {}
        self._by_python: dict[str, str] = {}


    def allocate(self, name: str) -> str:
        """
        Return a unique Python identifier for the given server name.

        Args:
            name: Original tool or parameter name declared by the server.

        Returns:
            The allocated Python identifier. Repeated calls with the same
            original name return the same identifier.
        """
        existing = self._by_original.get(name)
        if existing is not None:
            return existing

        base = to_python_name(name)
        candidate = base
        suffix = 2
        while candidate in self._by_python:
            candidate = f"{base}_{suffix}"
            suffix += 1

        self._by_original[name] = candidate
        self._by_python[candidate] = name
        return candidate


    def mapping(self) -> dict[str, str]:
        """
        Return a copy of the allocated Python-to-original name mapping.

        Returns:
            A new dictionary mapping each allocated Python identifier to
            the original server name it represents.
        """
        return dict(self._by_python)
