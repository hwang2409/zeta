"""JSON-RPC line encoding and result budgets shared by serve and local readers."""

from __future__ import annotations

import json


def encode_json_line(value: object) -> bytes:
    return (
        json.dumps(value, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
        + "\n"
    ).encode("utf-8")


def result_response(request_id: str | int | None, result: object) -> dict[str, object]:
    return {"jsonrpc": "2.0", "id": request_id, "result": result}


def result_fits(request_id: str | int | None, result: object, max_bytes: int) -> bool:
    """Check the exact UTF-8 response size, including its envelope and newline."""

    try:
        return len(encode_json_line(result_response(request_id, result))) <= max_bytes
    except (TypeError, UnicodeEncodeError, ValueError, RecursionError):
        return False
