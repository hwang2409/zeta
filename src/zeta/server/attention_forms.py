"""Direct controller access to one ephemeral MCP form."""

from contextlib import contextmanager

from .resource_protocol import Access, ResourceMethod

FEATURE = "attention_form_v1"


async def attention_form(client, request_id, params, controller):
    from ..mcp.forms.schema import FormError
    from .handlers import validation
    from .protocol import ErrorDescriptor, ProtocolError

    operation = params.get("operation")
    base = {"session_id", "id", "operation"}
    item_id = params.get("id")
    if (type(item_id) is not str or len(item_id) != 32 or not item_id.isascii()
            or operation not in ("detail", "submit")
            or params.keys() - (base if operation == "detail" else base | {"action", "content"})):
        raise ProtocolError(ErrorDescriptor.INVALID_PARAMS, "Invalid server form request")
    runtime = controller.runtime
    validation.active(runtime, params)
    client.server.controllers.require_current(client, controller, runtime.session_id)
    if not controller.is_current_binding(client) or client.role != "controller" or client.peer_closed():
        raise ProtocolError(ErrorDescriptor.NO_ACTIVE_SESSION, "session is not active")
    if runtime.loop is None:
        raise ProtocolError(ErrorDescriptor.NO_ACTIVE_SESSION, "session is not active")
    forms = runtime.loop.tool_registry.mcp_forms
    try:
        if operation == "detail":
            return {"form": forms.detail(item_id)}
        forms.submit(item_id, params.get("action"), params.get("content"))
    except FormError as exc:
        raise ProtocolError(ErrorDescriptor.INVALID_PARAMS, str(exc)) from None
    return {"state": "claimed"}


METHODS = (ResourceMethod("attention_form", Access.SESSION_MUTATION, attention_form, "1.1", control_lane=True),)


def detach_attention_forms(client) -> None:
    forms, client._attention_forms = client._attention_forms, None
    if forms is not None:
        forms.detach(client)


def _can_answer(client) -> bool:
    return FEATURE in client.features and client.role == "controller" and not client.peer_closed()


@contextmanager
def stage_attention_forms(client, control):
    """Authorize the lifecycle caller's incoming loop before MCP discovery.

    The swap holds an exclusive setup lease, but has not published that loop
    for RPC access yet. Keep the outgoing binding intact until commit.
    """
    staged = None

    def bind() -> None:
        nonlocal staged
        if _can_answer(client):
            staged = _attach(client, control)

    with control.runtime.before_activate(bind):
        try:
            yield
        finally:
            if staged is not None and staged is not client._attention_forms:
                staged.detach(client)


def _is_current_binding(client, controller) -> bool:
    if hasattr(controller, "is_current_binding"):
        return controller.is_current_binding(client)
    session_id = controller.runtime.session_id
    return (
        not client.server.controllers.is_closing(controller.control)
        and session_id is not None
        and client.server.controllers.event_owner(controller.control.event_source(session_id)) is client
    )


def bind_attention_forms(client, controller) -> None:
    if (not _can_answer(client) or controller.runtime.loop is None
            or not _is_current_binding(client, controller)):
        return
    forms = controller.runtime.loop.tool_registry.mcp_forms
    if forms is not client._attention_forms:
        detach_attention_forms(client)
        client._attention_forms = _attach(client, controller.control)


def _attach(client, control):
    from .protocol import EventDescriptor

    runtime = control.runtime
    forms = runtime.loop.tool_registry.mcp_forms
    session_id = runtime.session_id

    def refresh() -> None:
        if (client.peer_closed() or runtime.session_id != session_id
                or client.server.controllers.event_owner(control.event_source(session_id)) is not client):
            return
        client.connections.publish_session(
            client, EventDescriptor.ATTENTION_FORMS_CHANGED, session_id, owner_only=True,
            data={"count": len(forms.list())},
        )

    forms.attach(client, refresh)
    return forms
