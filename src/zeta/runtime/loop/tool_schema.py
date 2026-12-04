"""Provider-visible tool schema canonicalization."""

from __future__ import annotations

from collections.abc import Sequence
from operator import itemgetter

from ...protocol.types import ToolSchema

_SCHEMA_NAME = itemgetter("name")


def canonical_tool_schemas(schemas: Sequence[ToolSchema]) -> list[ToolSchema]:
    """Validate, deduplicate, and order schemas at the provider boundary."""

    seen: set[str] = set()
    for schema in schemas:
        name = schema.get("name")
        if type(name) is not str or not name:
            raise ValueError("provider-visible tool schema name must be a non-empty string")
        if name in seen:
            raise ValueError("duplicate provider-visible tool schema name")
        seen.add(name)
    return sorted(schemas, key=_SCHEMA_NAME)
