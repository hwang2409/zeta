"""`session_takeover`: ask the zeta host that holds a session to let go of it."""

from __future__ import annotations

from typing import Any

from ..resource_protocol import Access, ResourceMethod, require_params

FEATURE = "session_takeover_v1"


def _holder(holder: tuple[str | None, int] | None) -> dict[str, object] | None:
    return None if holder is None else {"surface": holder[0], "pid": holder[1]}


async def session_takeover(
    client: Any, request_id: Any, params: dict[str, Any], controller: Any
) -> dict[str, object]:
    from ...upgrade import release
    from ..protocol import ErrorDescriptor, ProtocolError, invalid_resource_params
    from ..session_visibility import require_session_visible

    del request_id, controller
    require_params(params, "session_id", "when")
    session_id, when = params["session_id"], params["when"]
    if type(session_id) is not str or not session_id or when not in ("now", "idle"):
        raise invalid_resource_params()
    server = client.server
    await require_session_visible(server, session_id)  # -32602 session_not_found, or out of scope
    home = server.home.resolve()
    sessions = server.manager.sessions_dir
    try:
        outcome = await release.take_over(
            home, session_id, when, lambda: release.lease_owner(sessions, session_id), by="serve",
        )
    except release.HolderUnreachable as exc:
        descriptor = ErrorDescriptor.HOLDER_UNREACHABLE
        raise ProtocolError(descriptor, descriptor.meaning, {"holder": _holder(exc.holder)}) from None
    except ValueError:
        raise invalid_resource_params() from None
    result: dict[str, object] = {"state": outcome.state, "holder": _holder(outcome.holder)}
    if outcome.work is not None:
        result["work"] = outcome.work
    if outcome.reason is not None:
        result["reason"] = outcome.reason
    return result


METHODS = (
    ResourceMethod("session_takeover", Access.CONTROLLER_WRITE, session_takeover, since="1.2"),
)
