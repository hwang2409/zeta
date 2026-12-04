"""Validation for tool results and parameter schemas."""

from __future__ import annotations

import copy
import functools
import json
import math
import re
from collections.abc import Mapping
from typing import Any

from ..protocol.types import StructuredToolResult, validate_tool_content_block

MAX_STRUCTURED_CONTENT_DEPTH = 32
_EXPECTED_RESULT_KEYS = frozenset({"content", "isError", "structuredContent"})
_ALLOWED_RESULT_KEYS = frozenset(
    {"content", "isError", "structuredContent", "isCanceled"}
)
_SCALAR_TYPES = frozenset({str, int, bool})
_NUMERIC_TYPES = frozenset({int, float})
_JSON_SCALAR_TYPES = frozenset({bool, float, int, str})


@functools.lru_cache(maxsize=256)
def _compile_pattern(pattern: str) -> re.Pattern[str]:
    return re.compile(pattern)


def validate_tool_result(result: object) -> StructuredToolResult:
    """Validate one complete MCP-compatible structured tool result."""

    if type(result) is not dict:
        raise ValueError("expected a structured result object")
    n = len(result)
    if not (
        (
            n == 3
            and "content" in result
            and "isError" in result
            and "structuredContent" in result
        )
        or (
            n == 4
            and "content" in result
            and "isError" in result
            and "structuredContent" in result
            and "isCanceled" in result
        )
    ):
        if any(type(key) is not str for key in result):
            raise ValueError("top-level keys must be strings")
        result_keys = set(result)
        if "content_blocks" in result_keys:
            raise ValueError("legacy content_blocks is not allowed")
        missing_keys = _EXPECTED_RESULT_KEYS - result_keys
        if missing_keys:
            missing = ", ".join(sorted(missing_keys))
            raise ValueError(f"missing top-level keys: {missing}")
        extra_keys = result_keys - _ALLOWED_RESULT_KEYS
        if extra_keys:
            extra = ", ".join(sorted(extra_keys))
            raise ValueError(f"unexpected top-level keys: {extra}")

    content = result["content"]
    if type(content) is not list:
        raise ValueError("content must be an array")
    is_error = result["isError"]
    if type(is_error) is not bool:
        raise ValueError("isError must be a boolean")
    is_canceled = result.get("isCanceled", False)
    if type(is_canceled) is not bool:
        raise ValueError("isCanceled must be a boolean")
    structured_content = result["structuredContent"]
    if structured_content is not None:
        if type(structured_content) is not dict:
            raise ValueError("structuredContent must be an object or null")
        _validate_structured_content(structured_content)

    normalized_content = [
        validate_tool_content_block(index, block) for index, block in enumerate(content)
    ]
    return {**result, "content": normalized_content}


def _validate_structured_content(
    value: object, depth: int = 0, active: set[int] | None = None
) -> None:
    if depth > MAX_STRUCTURED_CONTENT_DEPTH:
        raise ValueError(
            f"structuredContent depth > {MAX_STRUCTURED_CONTENT_DEPTH}"
        )
    if value is None:
        return
    t = type(value)
    if t is str or t is int or t is bool:
        return
    if t is float:
        if not math.isfinite(value):
            raise ValueError("structuredContent must contain finite numbers")
        return
    if t is dict:
        current_id = id(value)
        if active is None:
            active = {current_id}
        else:
            if current_id in active:
                raise ValueError("cyclic structuredContent")
            active.add(current_id)
        next_depth = depth + 1
        try:
            for key, item in value.items():
                if type(key) is not str:
                    raise ValueError("structuredContent object keys must be strings")
                if item is None:
                    continue
                it = type(item)
                if it is str or it is int or it is bool:
                    continue
                _validate_structured_content(item, next_depth, active)
        finally:
            active.remove(current_id)
        return
    if t is list:
        current_id = id(value)
        if active is None:
            active = {current_id}
        else:
            if current_id in active:
                raise ValueError("cyclic structuredContent")
            active.add(current_id)
        next_depth = depth + 1
        try:
            for item in value:
                if item is None:
                    continue
                it = type(item)
                if it is str or it is int or it is bool:
                    continue
                _validate_structured_content(item, next_depth, active)
        finally:
            active.remove(current_id)
        return
    raise ValueError("structuredContent must contain JSON values")


def _normalize_schema(
    schema: Mapping[str, Any] | None,
    *,
    validate_definition: bool = True,
) -> dict[str, Any]:
    if schema is None:
        return {"type": "object", "properties": {}}
    if not isinstance(schema, Mapping):
        raise TypeError("tool parameter schema must be an object")
    try:
        normalized = copy.deepcopy(dict(schema))
    except Exception as exc:
        raise ValueError("schema must contain JSON data") from exc
    if validate_definition:
        _validate_schema_definition(normalized, "schema")
    _validate_json_data(normalized, "schema")
    try:
        json.dumps(normalized, allow_nan=False)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("schema must contain JSON data") from exc
    return normalized


def _validate_json_data(value: Any, path: str) -> None:
    if value is None or type(value) in _JSON_SCALAR_TYPES:
        return
    if type(value) is list:
        for index, item in enumerate(value):
            _validate_json_data(item, f"{path}[{index}]")
        return
    if type(value) is dict:
        for key, item in value.items():
            if type(key) is not str:
                raise ValueError(f"schema must contain JSON data at {path}")
            _validate_json_data(item, f"{path}.{key}")
        return
    raise ValueError(f"schema must contain JSON data at {path}")


def _reject_context_placeholder(arguments: object) -> None:
    # Evicted calls show {"eviction_receipt": ...} as their arguments; models copy it.
    if (
        type(arguments) is dict
        and len(arguments) == 1
        and "eviction_receipt" in arguments
    ):
        raise ValueError("you copied a context placeholder; send the real arguments")


def _validate_arguments(arguments: object, schema: Mapping[str, Any]) -> dict[str, Any]:
    _reject_context_placeholder(arguments)
    if type(arguments) is not dict:
        raise ValueError("arguments must be an object")
    _validate_finite_numbers(arguments, "arguments")
    _validate_schema(arguments, schema, "arguments")
    return dict(arguments)


def _coerce_arguments(arguments: object) -> dict[str, Any]:
    _reject_context_placeholder(arguments)
    if type(arguments) is not dict:
        raise ValueError("arguments must be an object")
    _validate_finite_numbers(arguments, "arguments")
    return dict(arguments)


def _validate_finite_numbers(value: Any, path: str) -> None:
    t = type(value)
    if t is str or t is int or t is bool or value is None:
        return
    if t is float:
        if not math.isfinite(value):
            raise ValueError(f"{path} must contain only finite numbers")
        return
    if t is dict:
        for key, child in value.items():
            ct = type(child)
            if ct is str or ct is int or ct is bool or child is None:
                continue
            _validate_finite_numbers(child, f"{path}.{key}")
        return
    if t is list or t is tuple:
        for index, child in enumerate(value):
            ct = type(child)
            if ct is str or ct is int or ct is bool or child is None:
                continue
            _validate_finite_numbers(child, f"{path}[{index}]")
        return
    if isinstance(value, Mapping):
        for key, child in value.items():
            _validate_finite_numbers(child, f"{path}.{key}")


def _validate_schema(value: Any, schema: Mapping[str, Any], path: str) -> None:
    expected_type = schema.get("type")
    if expected_type is not None and not _matches_type(value, expected_type):
        raise ValueError(f"{path} must be {expected_type}")
    t = type(value)
    if t is float and not math.isfinite(value):
        raise ValueError(f"{path} must be finite")
    if "const" in schema and not _schema_equal(value, schema["const"]):
        raise ValueError(f"{path} must equal the declared constant")
    if "enum" in schema and not any(
        _schema_equal(value, option) for option in schema["enum"]
    ):
        raise ValueError(f"{path} is not an allowed value")
    if t is str or isinstance(value, str):
        min_length = schema.get("minLength")
        if min_length is not None and len(value) < min_length:
            raise ValueError(
                f"{path} is too short ({len(value)} < {min_length} characters)"
            )
        max_length = schema.get("maxLength")
        if max_length is not None and len(value) > max_length:
            raise ValueError(
                f"{path} is too long ({len(value)} > {max_length} characters)"
            )
        pattern = schema.get("pattern")
        if pattern is not None and _compile_pattern(pattern).fullmatch(value) is None:
            raise ValueError(f"{path} does not match the required pattern")
        return
    if t is int or t is float:
        if "minimum" in schema and value < schema["minimum"]:
            raise ValueError(f"{path} is below the minimum")
        if "exclusiveMinimum" in schema and value <= schema["exclusiveMinimum"]:
            raise ValueError(f"{path} is not above the exclusive minimum")
        if "maximum" in schema and value > schema["maximum"]:
            raise ValueError(f"{path} is above the maximum")
        return
    if t is bool or value is None:
        return
    if t is dict or isinstance(value, Mapping):
        properties = schema.get("properties")
        required = schema.get("required")
        if required:
            for key in required:
                if key not in value:
                    raise ValueError(f"{path}.{key} is required")
        if schema.get("additionalProperties") is False:
            if properties:
                for key in value:
                    if key not in properties:
                        extra = sorted(set(value) - set(properties))
                        raise ValueError(
                            f"{path} has unexpected properties: {', '.join(extra)}"
                        )
            elif value:
                extra = sorted(value)
                raise ValueError(
                    f"{path} has unexpected properties: {', '.join(extra)}"
                )
        if properties:
            for key, child_schema in properties.items():
                if key in value:
                    _validate_schema(value[key], child_schema, f"{path}.{key}")
        return
    if t is list or isinstance(value, list):
        min_items = schema.get("minItems")
        if min_items is not None and len(value) < min_items:
            raise ValueError(f"{path} has too few items")
        max_items = schema.get("maxItems")
        if max_items is not None and len(value) > max_items:
            raise ValueError(
                f"{path} has too many items ({len(value)} > {max_items})"
            )
        item_schema = schema.get("items")
        if item_schema is not None and (
            type(item_schema) is dict or isinstance(item_schema, Mapping)
        ):
            for index, item in enumerate(value):
                _validate_schema(item, item_schema, f"{path}[{index}]")


def _matches_type(value: Any, expected: object) -> bool:
    if expected == "string":
        return type(value) is str or isinstance(value, str)
    if expected == "object":
        return type(value) is dict or isinstance(value, dict)
    if expected == "array":
        return type(value) is list or isinstance(value, list)
    if expected == "boolean":
        return type(value) is bool
    if expected == "integer":
        return type(value) is int
    if expected == "number":
        return type(value) in _NUMERIC_TYPES
    if expected == "null":
        return value is None
    return False


def _schema_equal(left: Any, right: Any) -> bool:
    if type(left) is bool or type(right) is bool:
        return type(left) is type(right) and left == right
    if type(left) in {int, float} and type(right) in {int, float}:
        return left == right
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        return set(left) == set(right) and all(
            _schema_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            _schema_equal(left_item, right_item)
            for left_item, right_item in zip(left, right, strict=True)
        )
    return type(left) is type(right) and left == right


_SCHEMA_KEYS = {
    "description",
    "type",
    "properties",
    "required",
    "additionalProperties",
    "items",
    "minLength",
    "maxLength",
    "pattern",
    "minimum",
    "exclusiveMinimum",
    "maximum",
    "minItems",
    "maxItems",
    "enum",
    "const",
}
_SCHEMA_TYPES = {"array", "boolean", "integer", "null", "number", "object", "string"}


def _validate_schema_definition(schema: Mapping[str, Any], path: str) -> None:
    unsupported = set(schema) - _SCHEMA_KEYS
    if unsupported:
        names = ", ".join(sorted(unsupported))
        raise ValueError(f"unsupported schema keywords at {path}: {names}")
    expected_type = schema.get("type")
    if expected_type is not None and (
        type(expected_type) is not str or expected_type not in _SCHEMA_TYPES
    ):
        raise ValueError(f"unsupported schema type at {path}")
    description = schema.get("description")
    if description is not None and type(description) is not str:
        raise ValueError(f"schema description must be a string at {path}")
    properties = schema.get("properties")
    if properties is not None:
        if not isinstance(properties, Mapping):
            raise ValueError(f"schema properties must be an object at {path}")
        for name, child in properties.items():
            if type(name) is not str or not isinstance(child, Mapping):
                raise ValueError(f"invalid schema property at {path}")
            _validate_schema_definition(child, f"{path}.{name}")
    required = schema.get("required")
    if required is not None and (
        type(required) is not list or any(type(name) is not str for name in required)
    ):
        raise ValueError(f"schema required must be a string array at {path}")
    additional = schema.get("additionalProperties")
    if additional is not None and type(additional) is not bool:
        raise ValueError(f"schema additionalProperties must be boolean at {path}")
    items = schema.get("items")
    if items is not None:
        if not isinstance(items, Mapping):
            raise ValueError(f"schema items must be an object at {path}")
        _validate_schema_definition(items, f"{path}.items")
    enum = schema.get("enum")
    if enum is not None and type(enum) is not list:
        raise ValueError(f"schema enum must be an array at {path}")
    pattern = schema.get("pattern")
    if pattern is not None:
        if type(pattern) is not str:
            raise ValueError(f"schema pattern must be a string at {path}")
        try:
            re.compile(pattern)
        except re.error as exc:
            raise ValueError(f"schema pattern is invalid at {path}") from exc
    for key in (
        "minLength",
        "maxLength",
        "minItems",
        "maxItems",
    ):
        value = schema.get(key)
        if value is not None and (type(value) is not int or value < 0):
            raise ValueError(f"schema {key} must be a nonnegative integer at {path}")
    for key in ("minimum", "exclusiveMinimum", "maximum"):
        value = schema.get(key)
        if value is not None and (
            type(value) not in {int, float} or type(value) is bool
        ):
            raise ValueError(f"schema {key} must be numeric at {path}")
    if expected_type == "object" and schema.get("items") is not None:
        raise ValueError(f"schema items is not valid for an object at {path}")
    if expected_type != "object" and schema.get("properties") is not None:
        raise ValueError(f"schema properties is only valid for an object at {path}")
    if expected_type != "array" and schema.get("items") is not None:
        raise ValueError(f"schema items is only valid for an array at {path}")
