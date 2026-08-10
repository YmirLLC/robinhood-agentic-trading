from __future__ import annotations

from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from .models import mask_identifier


SENSITIVE_IDENTIFIER_KEYS = frozenset(
    {
        "account_number",
        "rhs_account_number",
        "rhc_account_number",
    }
)


def redact_for_persistence(value: Any, *, key: str | None = None) -> Any:
    """Recursively redact broker account identifiers before writing snapshots."""
    if key in SENSITIVE_IDENTIFIER_KEYS and isinstance(value, str):
        return mask_identifier(value)

    if isinstance(value, dict):
        return {
            k: redact_for_persistence(v, key=str(k))
            for k, v in value.items()
        }

    if isinstance(value, list):
        return [redact_for_persistence(item) for item in value]

    if isinstance(value, tuple):
        return [redact_for_persistence(item) for item in value]

    if isinstance(value, str) and "account_number=" in value:
        return _redact_account_number_query_param(value)

    return value


def _redact_account_number_query_param(value: str) -> str:
    try:
        parts = urlsplit(value)
        query = parse_qsl(parts.query, keep_blank_values=True)
        if not query:
            return value
        redacted = [
            (k, mask_identifier(v) if k == "account_number" else v)
            for k, v in query
        ]
        return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(redacted), parts.fragment))
    except ValueError:
        return value
