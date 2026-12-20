import pytest

from pycodemode.converter.naming import NameAllocator, to_python_name


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("readFile", "read_file"),
        ("ReadFile", "read_file"),
        ("HTTPServer", "http_server"),
        ("getHTTPResponse", "get_http_response"),
        ("max-results", "max_results"),
        ("foo.bar/baz", "foo_bar_baz"),
        ("hello world", "hello_world"),
        ("foo__bar___baz", "foo_bar_baz"),
        ("__leading_and_trailing__", "leading_and_trailing"),
        ("2fa_enabled", "_2fa_enabled"),
        ("class", "class_"),
        ("from", "from_"),
        ("import", "import_"),
        ("None", "none"),
        ("True", "true"),
        ("", "_"),
        ("---", "_"),
        ("___", "_"),
        ("café", "café"),
    ],
)
def test_to_python_name(raw, expected):
    """
    Converting server names produces deterministic valid Python identifiers.
    """
    result = to_python_name(raw)

    assert result == expected
    assert result.isidentifier()
    assert to_python_name(raw) == result


def test_allocator_resolves_collisions_deterministically():
    """
    Distinct server names that normalize alike receive _2, _3 suffixes.
    """
    allocator = NameAllocator()

    assert allocator.allocate("readFile") == "read_file"
    assert allocator.allocate("read_file") == "read_file_2"
    assert allocator.allocate("read-file") == "read_file_3"


def test_allocator_is_idempotent_for_same_original_name():
    """
    Allocating the same original name twice reuses its identifier without consuming a suffix.
    """
    allocator = NameAllocator()

    assert allocator.allocate("readFile") == "read_file"
    assert allocator.allocate("readFile") == "read_file"
    assert allocator.allocate("read_file") == "read_file_2"


def test_allocator_mapping_returns_copy():
    """
    mapping() returns Python-to-original pairs and mutating it does not affect the allocator.
    """
    allocator = NameAllocator()
    allocator.allocate("readFile")
    allocator.allocate("read_file")

    result = allocator.mapping()

    assert result == {
        "read_file": "readFile",
        "read_file_2": "read_file",
    }
    result["injected"] = "other"
    assert allocator.mapping() == {
        "read_file": "readFile",
        "read_file_2": "read_file",
    }


def test_allocators_are_independent():
    """
    Separate NameAllocator instances do not share state.
    """
    first = NameAllocator()
    second = NameAllocator()

    assert first.allocate("readFile") == "read_file"
    assert second.allocate("readFile") == "read_file"
    assert second.allocate("read_file") == "read_file_2"
    assert first.mapping() == {"read_file": "readFile"}
