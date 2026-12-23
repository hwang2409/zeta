"""Built-in requests cross the same validated status owner as serve."""

from functools import partial

from ..authority import wire as w
from ..tools._results import _error_result, _success_result, text_block
from . import projection

_EMPTY = {"type": "object", "properties": {}, "additionalProperties": False}
_REVISION = {"type": "integer", "minimum": 0, "maximum": w.MAX_INTEGER}
_INPUTS = {
    "publish": {"expected_revision": _REVISION, "lanes": {"type": "array", "maxItems": 32},
                "blockers": {"type": "array", "maxItems": 32}, "recent_merges": {"type": "array", "maxItems": 16}},
    "rotate": {"expected_revision": _REVISION},
    "recover": {"expected_state": {"type": "string", "enum": ["absent", "corrupt"]}, "confirm": {"type": "boolean"}},
    "get": {}, "verified_list": {}, "verified_get": {"device_id": {"type": "string"}},
}


async def _call(owner, operation, arguments, abort_signal):
    import asyncio

    try:
        if operation == "verified_list":
            w.exact(arguments, "")
            result = {"statuses": await asyncio.to_thread(owner.receiver.list_verified)}
        elif operation == "verified_get":
            w.exact(arguments, "device_id")
            value = await asyncio.to_thread(owner.receiver.get_verified, arguments["device_id"])
            result = {"status": value}
        else:
            result = await owner.request(operation, projection.request(operation, arguments))
    except w.AuthorityRefusal as exc:
        return _error_result(exc.code)
    except OSError:
        return _error_result("mesh status unavailable")
    return _success_result(text_block(w.canonical(result).decode("ascii")), structured_content=result)


def register(registry, owner):
    for operation, fields in _INPUTS.items():
        registry.register("mesh_status_" + operation, partial(_call, owner, operation),
                          description="Signed mesh status: " + operation.replace("_", " "),
                          requires_approval=operation in ("publish", "rotate", "recover"),
                          parameters={**_EMPTY, "properties": fields, "required": list(fields)})
