"""The bounded, flat MCP 2025-06-18 elicitation subset."""
from __future__ import annotations

import json
import math
import re
import unicodedata
from datetime import date, datetime
from urllib.parse import urlsplit

FORM_BYTES = 16 * 1024
ANSWER_BYTES = 8 * 1024
_PRIVATE = re.compile(r"password|passphrase|passcode|credential|secret|token|apikey|accesskey|privatekey|authorization|bearer|otp|pin(?:code)?$|seedphrase", re.IGNORECASE)


class FormError(ValueError):
    """Safe, fixed text suitable for an operator or a peer."""


def _require(ok: bool) -> None:
    if not ok:
        raise FormError("Invalid or unsupported server form")


def _bounded(value: object, limit: int) -> bool:
    try:
        return len(json.dumps(value, ensure_ascii=False, allow_nan=False).encode()) <= limit
    except (ValueError, TypeError, UnicodeError, RecursionError):
        return False


def _text(value: object, limit: int) -> bool:
    return (type(value) is str and len(value) <= limit
            and all(not unicodedata.category(c).startswith("C") for c in value))


def _number(value: object) -> bool:
    return type(value) in (int, float) and abs(value) <= 2**53 and math.isfinite(value)


def parse_form(params: object) -> tuple[str, dict[str, object]]:
    _require(type(params) is dict and _bounded(params, FORM_BYTES))
    _require(params.keys() <= {"mode", "message", "requestedSchema", "_meta"}
             and params.get("mode", "form") == "form")
    message = params.get("message")
    _require(_text(message, 2048) and bool(message) and not _private_text(message))
    schema = params.get("requestedSchema")
    _require(type(schema) is dict and schema.keys() <= {"type", "properties", "required"}
             and schema.get("type") == "object")
    props, required = schema.get("properties"), schema.get("required", [])
    _require(type(props) is dict and len(props) <= 12 and type(required) is list
             and all(type(k) is str and k in props for k in required)
             and len(set(required)) == len(required))
    for key, field in props.items():
        _require(_text(key, 80) and bool(key.strip()) and not _private_text(key))
        _require(type(field) is dict)
        kind = field.get("type")
        _require(type(kind) is str and kind in ("string", "number", "integer", "boolean"))
        common = {"type", "title", "description", "default"}
        for label in ("title", "description"):
            if label in field:
                _require(_text(field[label], 512) and not _private_text(field[label]))
        if kind == "string":
            _require(field.keys() <= common | {"minLength", "maxLength", "format", "enum", "enumNames"})
            lo, hi = field.get("minLength", 0), field.get("maxLength", 4096)
            _require(type(lo) is int and type(hi) is int and 0 <= lo <= hi <= 4096)
            _require("format" not in field or field["format"] in ("email", "uri", "date", "date-time"))
            if "enum" in field:
                choices = field["enum"]
                _require(type(choices) is list and 0 < len(choices) <= 32
                         and all(_text(x, 256) and _value_ok(field, x) for x in choices)
                         and len(set(choices)) == len(choices))
            if "enumNames" in field:
                labels = field["enumNames"]
                _require("enum" in field and type(labels) is list and len(labels) == len(field["enum"])
                         and all(_text(x, 256) for x in labels))
        elif kind in ("number", "integer"):
            _require(field.keys() <= common | {"minimum", "maximum"})
            lo, hi = field.get("minimum", -(2**53)), field.get("maximum", 2**53)
            _require(_number(lo) and _number(hi) and lo <= hi)
        else:
            _require(field.keys() <= common)
        _require("default" not in field or _value_ok(field, field["default"]))
    return message, schema


def _private_text(text: str) -> bool:
    return _PRIVATE.search(re.sub(r"[^a-z0-9]", "", text.lower())) is not None


def _value_ok(field: dict, value: object) -> bool:
    kind = field["type"]
    if kind == "boolean":
        return type(value) is bool
    if kind in ("number", "integer"):
        return (_number(value) and (kind != "integer" or type(value) is int)
                and field.get("minimum", -(2**53)) <= value <= field.get("maximum", 2**53))
    if not (_text(value, field.get("maxLength", 4096)) and len(value) >= field.get("minLength", 0)):
        return False
    if "enum" in field and value not in field["enum"]:
        return False
    match field.get("format"):
        case "email":
            return re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", value) is not None
        case "uri":
            try:
                parts = urlsplit(value)
                return bool(parts.scheme) and not any(c.isspace() for c in value)
            except ValueError:
                return False
        case "date" | "date-time" as fmt:
            try:
                if fmt == "date":
                    return date.fromisoformat(value).isoformat() == value
                return "T" in value and datetime.fromisoformat(value).tzinfo is not None
            except ValueError:
                return False
    return True


def form_answer(schema: dict, action: object, content: object) -> dict:
    if action in ("cancel", "decline") and content is None:
        return {"action": action}
    if action != "accept" or type(content) is not dict or not _bounded(content, ANSWER_BYTES):
        raise FormError("Send a bounded set of field values, or decline or cancel")
    props = schema["properties"]
    if (not content.keys() <= props.keys() or not set(schema.get("required", ())) <= content.keys()
            or not all(_value_ok(props[key], value) for key, value in content.items())):
        raise FormError("Check required fields, types, and allowed values")
    return {"action": "accept", "content": dict(content)}
