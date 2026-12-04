"""Fast JSON helpers backed by orjson with stdlib fallback for edge cases."""

from __future__ import annotations

import json
from typing import Any

import orjson

_SORT_KEYS = orjson.OPT_SORT_KEYS


def loads(data: bytes | bytearray | memoryview | str) -> Any:
    """Decode JSON bytes or str using orjson."""

    return orjson.loads(data)


def dumps_bytes(obj: Any, *, sort_keys: bool = False) -> bytes:
    """Encode a compact UTF-8 JSON payload as bytes."""

    try:
        if sort_keys:
            return orjson.dumps(obj, option=_SORT_KEYS)
        return orjson.dumps(obj)
    except TypeError:
        try:
            return json.dumps(
                obj,
                ensure_ascii=False,
                separators=(",", ":"),
                sort_keys=sort_keys,
            ).encode("utf-8")
        except UnicodeEncodeError:
            return json.dumps(
                obj,
                ensure_ascii=True,
                separators=(",", ":"),
                sort_keys=sort_keys,
            ).encode("utf-8")


def dumps_str(obj: Any, *, sort_keys: bool = False) -> str:
    """Encode a compact UTF-8 JSON payload as str."""

    try:
        if sort_keys:
            return orjson.dumps(obj, option=_SORT_KEYS).decode("utf-8")
        return orjson.dumps(obj).decode("utf-8")
    except TypeError:
        return json.dumps(
            obj,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=sort_keys,
        )
