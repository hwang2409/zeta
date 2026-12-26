"""Owner request for one idle-time compaction of the attached root session."""

from ...resource_protocol import Access, ResourceMethod, require_params

FEATURE = "session_compact_v1"


async def session_compact(client, request_id, params, controller):
    from ...protocol import ErrorDescriptor, invalid_resource_params, resource_error

    del client, request_id
    require_params(params, "session_id")
    session_id = params["session_id"]
    if type(session_id) is not str or not session_id:
        raise invalid_resource_params()
    runtime = controller.runtime
    if runtime.opened is None or runtime.loop is None:
        raise resource_error(ErrorDescriptor.NO_ACTIVE_SESSION)
    if runtime.session_id != session_id:
        raise resource_error(ErrorDescriptor.SESSION_MISMATCH)
    # returns at once; the run reports through compaction_start and compaction_end
    return runtime.loop.idle_compaction.request()


METHODS = (ResourceMethod("session_compact", Access.SESSION_MUTATION, session_compact, since="1.2"),)
