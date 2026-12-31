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
    forms = visible_attention_forms(client, runtime)
    if forms is None:
        raise ProtocolError(ErrorDescriptor.NO_ACTIVE_SESSION, "session is not active")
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
    staged, client._staged_attention_forms = client._staged_attention_forms, None
    if forms is not None:
        forms.detach(client)
    if staged is not None:
        staged.detach(client)


def _can_answer(client) -> bool:
    return FEATURE in client.features and client.role == "controller" and not client.peer_closed()


def visible_attention_forms(client, runtime):
    if _can_answer(client) and runtime.loop is not None:
        forms = runtime.loop.tool_registry.mcp_forms
        if forms is client._attention_forms:
            return forms
    return None


@contextmanager
def stage_attention_forms(client, control, *, existing=False):
    """Authorize MCP discovery, not controller access, while setup owns the loop."""
    staged = None

    def stage() -> None:
        nonlocal staged
        if not _can_answer(client):
            return
        staged = control.runtime.loop.tool_registry.mcp_forms
        assert client._staged_attention_forms is None
        if client._attention_forms is staged:
            client._attention_forms = None
        client._staged_attention_forms = staged
        _attach(client, control)

    try:
        if existing:
            stage()
            yield
        else:
            with control.runtime.before_activate(stage):
                yield
    finally:
        if staged is not None and staged is client._staged_attention_forms:
            client._staged_attention_forms = None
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


def bind_attention_forms(client, controller, *, commit=False) -> None:
    if (not _can_answer(client) or controller.runtime.loop is None
            or not _is_current_binding(client, controller)):
        return
    forms = controller.runtime.loop.tool_registry.mcp_forms
    staged = forms is client._staged_attention_forms
    if forms is client._attention_forms or (staged and not commit):
        return
    previous, client._attention_forms = client._attention_forms, forms
    if previous is not None:
        previous.detach(client)
    if staged:
        client._staged_attention_forms = None
        if forms.list():
            _refresh(client, controller.control, forms, controller.runtime.session_id)
    else:
        _attach(client, controller.control)


def _attach(client, control) -> None:
    runtime = control.runtime
    forms = runtime.loop.tool_registry.mcp_forms
    session_id = runtime.session_id
    forms.attach(client, lambda: _refresh(client, control, forms, session_id))


def _refresh(client, control, forms, session_id) -> None:
    from .protocol import EventDescriptor

    runtime = control.runtime
    if (visible_attention_forms(client, runtime) is not forms or runtime.session_id != session_id
            or client.server.controllers.event_owner(control.event_source(session_id)) is not client):
        return
    client.connections.publish_session(
        client, EventDescriptor.ATTENTION_FORMS_CHANGED, session_id, owner_only=True,
        data={"count": len(forms.list())},
    )
