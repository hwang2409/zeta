"""Read-only methods negotiated under ``state_read_v1``."""

from ...read_page import InvalidParams, TooLarge
from ..protocol import ErrorDescriptor, MethodDescriptor, ProtocolError
from ..read_home_state import (
    accounts_page,
    retention_result,
    settings_page,
    storage_page,
)
from ..read_sessions import read_session_groups, read_session_page
from ..session_visibility import list_scope


async def state_catalog(client, request_id, params, controller):
    try:
        return await client.connections.state_reader.catalog(
            client.server.home, params, lambda result: client.codec.response_fits(request_id, result),
        )
    except InvalidParams:
        raise ProtocolError(ErrorDescriptor.INVALID_STATE_PARAMS, "invalid params") from None
    except TooLarge:
        raise ProtocolError(ErrorDescriptor.RESULT_TOO_LARGE, "result exceeds frame limit") from None


def _attention_card(client) -> bool:
    # options, default, and why are item context: controllers only, like inbox bodies
    return "attention_card_v1" in client.features and client.role != "observer"


def _project_state_handler(collection):
    async def read(client, request_id, params, controller):
        try:
            return await client.connections.state_reader.project_state(
                client.server.home, collection, params, lambda result: client.codec.response_fits(request_id, result),
                profile_kinds="memory_profile_kinds" in client.features,
                attention_card=_attention_card(client),
                fyi_noted="attention_fyi_noted_v1" in client.features,
                reply_cause="inbox_reply_cause_v1" in client.features,
                retire_reason=client.role != "observer",  # free-text operator reason: controllers only
            )
        except InvalidParams:
            raise ProtocolError(ErrorDescriptor.INVALID_STATE_PARAMS, "invalid params") from None
        except TooLarge:
            raise ProtocolError(ErrorDescriptor.RESULT_TOO_LARGE, "result exceeds frame limit") from None

    return read


state_projects = _project_state_handler("projects")
state_memory = _project_state_handler("memory")
state_memory_detail = _project_state_handler("memory_detail")
state_inbox = _project_state_handler("inbox")
state_inbox_detail = _project_state_handler("inbox_detail")
state_attention = _project_state_handler("attention")


async def _session_read(client, request_id, params, method, *, collection=None, detail=False):
    server = client.server
    snapshot = server.session_statuses()
    # by-id reads check visibility; the session list only flags each row's scope
    in_scope = collection is None and not detail and "session_in_scope" in client.features
    session_query = collection is None and not detail and "state_sessions_query_v1" in client.features
    session_groups = collection is None and not detail and SESSION_GROUPS_FEATURE in client.features
    read_scope = (lambda: list_scope(server)) if in_scope else server.read_scope

    try:
        return await client.connections.run_blocking(lambda: read_session_page(
            server.home, method, params, lambda result: client.codec.response_fits(request_id, result), snapshot,
            collection=collection, detail=detail, read_scope=read_scope,
            registry=server.manager.project_registry, in_scope=in_scope,
            attention_card=_attention_card(client), session_query=session_query, session_groups=session_groups,
        ))
    except InvalidParams:
        raise ProtocolError(ErrorDescriptor.INVALID_STATE_PARAMS, "invalid params") from None
    except TooLarge:
        raise ProtocolError(ErrorDescriptor.RESULT_TOO_LARGE, "result exceeds frame limit") from None


SESSION_GROUPS_FEATURE = "state_session_groups_v1"  # resources/__init__.py negotiates it


async def state_session_groups(client, request_id, params, controller):
    server = client.server
    snapshot = server.session_statuses()
    try:
        return await client.connections.run_blocking(lambda: read_session_groups(
            server.home, params, lambda result: client.codec.response_fits(request_id, result), snapshot,
            scope=list_scope(server), registry=server.manager.project_registry,
        ))
    except InvalidParams:
        raise ProtocolError(ErrorDescriptor.INVALID_STATE_PARAMS, "invalid params") from None
    except TooLarge:
        raise ProtocolError(ErrorDescriptor.RESULT_TOO_LARGE, "result exceeds frame limit") from None


async def state_sessions(client, request_id, params, controller):
    return await _session_read(client, request_id, params, MethodDescriptor.STATE_SESSIONS)


async def state_session(client, request_id, params, controller):
    return await _session_read(client, request_id, params, MethodDescriptor.STATE_SESSION, detail=True)


async def state_agents(client, request_id, params, controller):
    return await _session_read(client, request_id, params, MethodDescriptor.STATE_AGENTS, collection="agents")


async def state_background_tasks(client, request_id, params, controller):
    return await _session_read(client, request_id, params, MethodDescriptor.STATE_BACKGROUND_TASKS, collection="background_tasks")


def _home_state_handler(owner_read):
    async def read(client, request_id, params, controller):
        try:
            return await client.connections.run_blocking(lambda: owner_read(
                client.server.home, params, lambda result: client.codec.response_fits(request_id, result),
            ))
        except InvalidParams:
            raise ProtocolError(ErrorDescriptor.INVALID_STATE_PARAMS, "invalid params") from None
        except TooLarge:
            raise ProtocolError(ErrorDescriptor.RESULT_TOO_LARGE, "result exceeds frame limit") from None

    return read


state_settings = _home_state_handler(settings_page)
state_accounts = _home_state_handler(accounts_page)
state_storage = _home_state_handler(storage_page)
state_retention = _home_state_handler(retention_result)
