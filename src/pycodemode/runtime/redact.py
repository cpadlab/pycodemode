import re
from typing import Any

REDACTION_MARKER = "[REDACTED]"

_PEM_PATTERN = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?"
    r"-----END [A-Z0-9 ]*PRIVATE KEY-----"
)
_SK_KEY_PATTERN = re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b")
_BEARER_PATTERN = re.compile(r"(?i)(\bBearer\s+)[A-Za-z0-9._~+/=-]{8,}")
_KEY_VALUE_PATTERN = re.compile(
    r"(?i)(\b(?:api_key|apikey|token|secret|password|passwd)\b\s*[:=]\s*)"
    r"(['\"]?)[^\s,'\"]+\2"
)


def redact_text(text: str) -> str:
    """
    Replace obvious credential patterns inside a string with ``[REDACTED]``.

    This is a best-effort pattern-based safety net covering PEM private keys,
    ``sk-`` keys, Bearer tokens and common key/value secrets, not a guarantee
    against all credential formats.

    Args:
        text: Input string to scan.

    Returns:
        String with matching secret values replaced by ``[REDACTED]``.
    """
    redacted = _PEM_PATTERN.sub(REDACTION_MARKER, text)
    redacted = _SK_KEY_PATTERN.sub(REDACTION_MARKER, redacted)
    redacted = _BEARER_PATTERN.sub(rf"\1{REDACTION_MARKER}", redacted)
    redacted = _KEY_VALUE_PATTERN.sub(rf"\1\2{REDACTION_MARKER}\2", redacted)
    return redacted


def redact_value(value: Any) -> Any:
    """
    Recursively redact credential patterns inside JSON-like structures.

    Args:
        value: Arbitrary scalar, string, dict, list or tuple.

    Returns:
        Copy of the structure with matching string segments redacted.
    """
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, dict):
        return {key: redact_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [redact_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(redact_value(item) for item in value)
    return value
