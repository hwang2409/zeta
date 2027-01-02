"""The first-screen resume choice: recent sessions of serve's launch scope with unfinished
children a resume recovers. The TUI shows the same projection (``zeta.core.resume_candidates``).

A row is emitted only when serve's session visibility rule (``ListedSessions.in_scope``,
one registry snapshot) says this connection may read it, project-less scope included;
an unknown scope fails the request closed. Concurrent requests share one scan on its own
thread, never a serve read worker; the scan stops between file reads once no request waits.
"""

from __future__ import annotations

import asyncio
import os
import threading
import weakref

from ....core.resume_candidates import ResumeScan
from ....core.resume_candidates import resume_candidates as read_candidates
from ....project_registry import ProjectRegistryError
from ...resource_protocol import Access, ResourceMethod, require_params

FEATURE = "resume_candidates_v1"


class _SharedScan:
    def __init__(self, future: asyncio.Future[ResumeScan], stop: threading.Event) -> None:
        self.future = future
        self.stop = stop
        self.waiters = 0


# One shared scan per serve process, keyed by its event loop.
_scans: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, _SharedScan] = weakref.WeakKeyDictionary()


def _scan(server, stop: threading.Event) -> ResumeScan:
    from ...protocol import ErrorDescriptor, resource_error
    from ...session_visibility import ListedSessions

    scope = server.read_scope()
    listed = ListedSessions.read(server.manager.project_registry, scope)
    try:
        scope_id = listed.scope_project()
    except ProjectRegistryError:
        raise resource_error(ErrorDescriptor.STATE_READ_UNAVAILABLE) from None
    here = os.path.realpath(scope.launch_cwd) if scope.launch_cwd else None

    def visible(metadata) -> bool:
        if listed.in_scope(metadata) is not True:
            return False
        # project-less: the rows stored at serve's launch directory only
        return scope.is_home or scope_id is not None or (here is not None and os.path.realpath(metadata.cwd) == here)

    return read_candidates(server.manager, visible=visible, cancelled=stop.is_set)


async def resume_candidates(client, request_id, params, controller):
    del request_id, controller
    require_params(params)
    server = client.server
    loop = asyncio.get_running_loop()
    shared = _scans.get(loop)
    # a stopped scan ends with no result: a new request starts its own
    if shared is None or shared.future.done() or shared.stop.is_set():
        shared = _scans[loop] = _SharedScan(loop.create_future(), threading.Event())
        _start(server, shared)
    shared.waiters += 1
    gone = asyncio.ensure_future(client.connections.peer_gone(client))
    try:
        # the peer's EOF unsubscribes this request at once; others keep the scan
        await asyncio.wait({shared.future, gone}, return_when=asyncio.FIRST_COMPLETED)
        if not shared.future.done():
            return {"sessions": [], "complete": False}  # nobody will receive it
        scan = shared.future.result()
    finally:
        gone.cancel()
        shared.waiters -= 1
        if shared.waiters == 0 and not shared.future.done():
            shared.stop.set()  # nobody waits: the scan stops at its next file read
    return {"sessions": [row.to_dict() for row in scan.sessions], "complete": scan.complete}


def _start(server, shared: _SharedScan) -> None:
    loop = asyncio.get_running_loop()

    def settle(result: ResumeScan | None, error: BaseException | None) -> None:
        if shared.future.done():
            return
        if error is None:
            shared.future.set_result(result)
            return
        shared.future.set_exception(error)
        shared.future.exception()  # retrieved: no warning when nobody waits

    def run() -> None:
        try:
            result, error = _scan(server, shared.stop), None
        except BaseException as exc:  # noqa: BLE001 - delivered to the waiters
            result, error = None, exc
        try:
            loop.call_soon_threadsafe(settle, result, error)
        except RuntimeError:
            pass  # the loop closed first: nobody waits

    threading.Thread(target=run, name="zeta-resume-candidates", daemon=True).start()


METHODS = (ResourceMethod("resume_candidates", Access.READ, resume_candidates),)
