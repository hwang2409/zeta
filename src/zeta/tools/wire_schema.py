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
    names the combinator guarantees, and the removed constraint stays in ``description`` for
    the model. Raise ValueError when the schema cannot describe an object argument.
    """
    properties, required = _object_shape(schema, "tool parameters")
    removed = {key: schema[key] for key in _TOP_LEVEL_FORBIDDEN if key in schema}
    lifted = {key: value for key, value in schema.items() if key not in removed}
    lifted["type"] = "object"
    if not removed:
        return lifted
    merged: dict[str, list[Any]] = {name: [child] for name, child in properties.items()}
    for key in _COMBINATORS:
        if key in removed:
            required += sorted(_merge_branches(key, removed[key], merged, set(properties)) - set(required))
    # Branches that disagree on one property keep every choice below the top level.
    lifted["properties"] = {name: choices[0] if len(choices) == 1 else {"anyOf": choices} for name, choices in merged.items()}
    if required:
        lifted["required"] = required
    constraint = "Arguments must also match this JSON schema: " + json.dumps(removed, separators=(",", ":"))
    description = lifted.get("description")
    lifted["description"] = f"{description}\n{constraint}" if type(description) is str and description else constraint
    return lifted


def _object_shape(schema: object, where: str) -> tuple[dict[str, Any], list[str]]:
    """Validate the parts of one schema from outside input that the lift reads."""
    if type(schema) is bool:
        return {}, []  # a boolean schema names no properties and requires none
    if not isinstance(schema, Mapping) or schema.get("type", "object") != "object":
        raise ValueError(f"{where} is not an object schema")
    properties = schema.get("properties", {})
    required = schema.get("required", [])
    if not isinstance(properties, Mapping):
        raise ValueError(f"{where} properties must be an object")  # noqa: TRY004 - _filter_tools catches ValueError only
    if type(required) is not list or any(type(name) is not str for name in required):
        raise ValueError(f"{where} required must be an array of strings")
    return dict(properties), list(required)


def _merge_branches(key: str, branches: object, merged: dict[str, list[Any]], fixed: set[str]) -> set[str]:
    """Merge branch properties into ``merged`` and return the names ``key`` makes required."""
    if type(branches) is not list or not branches:
        raise ValueError(f"top-level {key} must be a nonempty array of schemas")
    shapes = [_object_shape(branch, f"top-level {key} branch") for branch in branches]
    for properties, _required in shapes:
        for name, child in properties.items():
            choices = merged.setdefault(name, [])
            if name not in fixed and child not in choices:
                choices.append(child)
    names = [set(required) for _properties, required in shapes]
    # allOf holds every branch at once; anyOf/oneOf guarantee only what all branches share.
    return set.union(*names) if key == "allOf" else set.intersection(*names)
