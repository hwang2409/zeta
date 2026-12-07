"""The one owner of the top-level tool parameter shape every provider accepts."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

_COMBINATORS = ("allOf", "anyOf", "oneOf")
_TOP_LEVEL_FORBIDDEN = (*_COMBINATORS, "enum", "not")


def wire_parameters(schema: Mapping[str, Any]) -> dict[str, Any]:
    """Return ``schema`` as a plain object schema with no top-level combinator, enum, or not.

    Anthropic answers HTTP 400 for the whole request when one tool has these at the top
    level. A top-level combinator is lifted: branch properties merge, ``required`` keeps the
    names every branch requires, and the removed constraint stays in ``description`` for the
    model. Raise ValueError when the schema cannot describe an object argument.
    """
    if schema.get("type", "object") != "object":
        raise ValueError(f"tool parameters must be an object schema, not type {schema['type']!r}")
    removed = {key: schema[key] for key in _TOP_LEVEL_FORBIDDEN if key in schema}
    lifted = {key: value for key, value in schema.items() if key not in removed}
    lifted["type"] = "object"
    if not removed:
        return lifted
    properties = lifted.get("properties", {})
    required = lifted.get("required", [])
    if not isinstance(properties, Mapping) or type(required) is not list:
        raise ValueError("tool parameters properties must be an object and required an array")
    merged: dict[str, list[Any]] = {name: [child] for name, child in properties.items()}
    required = list(required)
    for key in _COMBINATORS:
        branches = removed.get(key)
        if branches is None:
            continue
        if type(branches) is not list or not branches or any(type(branch) is not dict for branch in branches):
            raise ValueError(f"top-level {key} must be a nonempty array of schemas")
        common: set[str] | None = None
        for branch in branches:
            if branch.get("type", "object") != "object" or not isinstance(branch.get("properties", {}), Mapping):
                raise ValueError(f"top-level {key} has a branch that is not an object schema")
            for name, child in branch.get("properties", {}).items():
                choices = merged.setdefault(name, [])
                if name not in properties and child not in choices:
                    choices.append(child)
            names = branch.get("required")
            names = set(names) if type(names) is list and all(type(name) is str for name in names) else set()
            common = names if common is None else common & names
        required += sorted((common or set()) - set(required))
    # Branches that disagree on one property keep every choice below the top level.
    lifted["properties"] = {name: choices[0] if len(choices) == 1 else {"anyOf": choices} for name, choices in merged.items()}
    if required:
        lifted["required"] = required
    constraint = "Arguments must also match this JSON schema: " + json.dumps(removed, separators=(",", ":"))
    description = lifted.get("description")
    lifted["description"] = f"{description}\n{constraint}" if type(description) is str and description else constraint
    return lifted
