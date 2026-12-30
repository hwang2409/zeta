"""Watch actions for the attached session tree."""

from __future__ import annotations

from ...resource_protocol import Access, ResourceMethod

FEATURE = "watch_v1"


async def watch(client, request_id, params, controller):
    from ....core.store._child_runs import parse_child_run_id
    from ....runtime.role_resume import RoleOpenedSession
    from ....watch.authority import WatchAccessRefused
    from ....watch.polling import RateLimited
    from ....watch.reader import list_watches
    from ...protocol import ErrorDescriptor, ProtocolError
    from ...session_visibility import read_watch_references
    from ..registry import _require_attached_session

    runtime = controller.runtime
    _require_attached_session(runtime, params)
    target = params.get("child_run_id")
    loop = runtime.loop
    if loop is None:
        raise ProtocolError(ErrorDescriptor.INVALID_PARAMS, "watch owner is unavailable")
    store = loop.store
    arguments = {key: value for key, value in params.items() if key not in {"session_id", "child_run_id"}}
    try:
        if target is not None:
            parse_child_run_id(store.session_id, target)
        if arguments == {"action": "list"}:
            rows = await list_watches(store, store.session_id, target, owner=getattr(loop, "_background_owner", None))
            opened = getattr(loop, "_role_opened", None)
            if target is None and isinstance(opened, RoleOpenedSession):
                rows += await read_watch_references(runtime, opened, local=client._peer.transport == "unix")
            return {"watches": list(rows)}
        if target is not None:
            loop = loop._background_owner.loop_for_run(target)
            if loop is None:
                raise ProtocolError(ErrorDescriptor.INVALID_PARAMS, "watch owner is unavailable")
        return {"watches": await loop.watch_action(arguments)}
    except WatchAccessRefused as exc:
        raise ProtocolError(ErrorDescriptor.WATCH_ACCESS_REFUSED, ErrorDescriptor.WATCH_ACCESS_REFUSED.meaning) from exc
    except ValueError as exc:
        raise ProtocolError(ErrorDescriptor.INVALID_PARAMS, str(exc)) from exc
    except (OSError, RateLimited) as exc:
        raise ProtocolError(ErrorDescriptor.INTERNAL_ERROR, "watch state is unavailable") from exc


METHODS = (ResourceMethod("watch", Access.CONTROLLER_WRITE, watch, since="1.2"),)
