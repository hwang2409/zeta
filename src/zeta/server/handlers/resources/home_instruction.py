"""Managed read, CAS write/delete, and idle resident refresh of ``$ZETA_HOME/AGENTS.md``."""

from __future__ import annotations

from typing import Any

from ....config import home_instruction
from ....memory.safety import redact_secrets
from ...resource_protocol import (
    Access,
    ResourceMethod,
    require_params,
    require_revision,
    require_secret_refusal,
)

FEATURE = "home_instruction_v1"
_MAX_SESSION_ID_BYTES = 256


def _map_error(exc: home_instruction.HomeInstructionError):
    from ...protocol import (
        ErrorDescriptor,
        closed_error,
        invalid_resource_params,
        resource_error,
        stale_resource_revision,
    )

    code = exc.code
    if code == "stale_revision":
        return stale_resource_revision("home_instruction")
    if code == "busy":
        return resource_error(ErrorDescriptor.RESOURCE_BUSY)
    if code == "result_too_large":
        return resource_error(ErrorDescriptor.RESULT_TOO_LARGE)
    if code == "unsafe_path":
        return resource_error(ErrorDescriptor.HOME_INSTRUCTION_UNSAFE)
    if code in {
        "resource_not_found",
        "contains_redaction_marker",
        "document_too_large",
        "invalid_document",
    }:
        return invalid_resource_params(reason=code)
    return closed_error(ErrorDescriptor.INTERNAL_ERROR)


def _session_id(params: dict[str, Any]) -> str:
    from ...protocol import invalid_resource_params

    value = params["session_id"]
    if type(value) is not str or not value.strip() or value != value.strip() or "\0" in value:
        raise invalid_resource_params()
    try:
        size = len(value.encode("utf-8"))
    except UnicodeError:
        raise invalid_resource_params() from None
    if size > _MAX_SESSION_ID_BYTES:
        raise invalid_resource_params()
    return value


async def refresh_resident_home_instruction(runtime: Any, control: Any):
    """Run the runtime's idle refresh owner for one attached resident session."""
    return await runtime.refresh_home_instruction(control)


async def home_instruction_read(client, request_id, params, controller):
    from ...protocol import ErrorDescriptor, resource_error

    require_params(params)
    home = client.server.home

    def run():
        try:
            return home_instruction.read(home)
        except home_instruction.HomeInstructionError as exc:
            raise _map_error(exc) from None

    instruction = await client.connections.run_blocking(run)
    redacted = redact_secrets(instruction.text) != instruction.text
    result: dict[str, object] = {
        "revision": instruction.revision,
        "redacted": redacted,
    }
    if not redacted:
        result["document"] = instruction.text
    state = getattr(controller.runtime, "state", None) if controller is not None else None
    active_revision = getattr(state, "home_instruction_revision", None)
    if isinstance(active_revision, str):
        result["active_revision"] = active_revision
    if not client.codec.response_fits(request_id, result):
        raise resource_error(ErrorDescriptor.RESULT_TOO_LARGE)
    return result


async def home_instruction_write(client, request_id, params, controller):
    from ...protocol import invalid_resource_params

    require_params(params, "mutation", optional=("revision", "refuse_secrets"))
    mutation = params["mutation"]
    if (
        type(mutation) is not dict
        or mutation.keys() != {"document"}
        or type(mutation["document"]) is not str
    ):
        raise invalid_resource_params()
    revision = params.get("revision")
    if revision is not None:
        require_revision(revision)
    document = mutation["document"]
    try:
        home_instruction.validate_document(document)
    except home_instruction.HomeInstructionError as exc:
        raise _map_error(exc) from None
    require_secret_refusal(client, params, document)
    home = client.server.home

    def run():
        try:
            written = home_instruction.write(
                home, revision=revision, document=document
            )
        except home_instruction.HomeInstructionError as exc:
            raise _map_error(exc) from None
        return {
            "revision": written,
            "redacted": redact_secrets(document) != document,
        }

    return await client.connections.run_blocking(run)


async def home_instruction_delete(client, request_id, params, controller):
    require_params(params, "revision")
    revision = params["revision"]
    require_revision(revision)
    home = client.server.home

    def run():
        try:
            home_instruction.delete(home, revision=revision)
        except home_instruction.HomeInstructionError as exc:
            raise _map_error(exc) from None
        return {}

    return await client.connections.run_blocking(run)


async def home_instruction_refresh(client, request_id, params, controller):
    from ...protocol import ErrorDescriptor, closed_error, resource_error

    require_params(params, "session_id")
    session_id = _session_id(params)
    runtime = controller.runtime
    if (
        runtime.opened is None
        or runtime.loop is None
        or getattr(runtime, "state", None) is None
    ):
        raise resource_error(ErrorDescriptor.NO_ACTIVE_SESSION)
    if runtime.session_id != session_id:
        raise resource_error(ErrorDescriptor.SESSION_MISMATCH)
    controller.control._reject_if_unhealthy()
    try:
        outcome = await refresh_resident_home_instruction(runtime, controller.control)
    except home_instruction.HomeInstructionError as exc:
        raise _map_error(exc) from None
    if outcome.status == "not_applicable":
        raise resource_error(ErrorDescriptor.HOME_INSTRUCTION_NOT_APPLICABLE)
    if outcome.status == "not_committed":
        if outcome.error is not None:
            raise outcome.error
        raise closed_error(ErrorDescriptor.INTERNAL_ERROR)
    assert outcome.active_revision is not None
    return {"active_revision": outcome.active_revision}


METHODS = (
    ResourceMethod("home_instruction_read", Access.READ, home_instruction_read),
    ResourceMethod("home_instruction_write", Access.CONTROLLER_WRITE, home_instruction_write),
    ResourceMethod("home_instruction_delete", Access.CONTROLLER_WRITE, home_instruction_delete),
    ResourceMethod("home_instruction_refresh", Access.CONTROLLER_WRITE, home_instruction_refresh),
)
