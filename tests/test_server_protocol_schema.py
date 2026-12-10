import json

import pytest
from jsonschema import Draft202012Validator

from zeta.server.protocol_schema import BUNDLE, DOC, WRITE_COMMAND, bundle, render


def test_generated_doc_tables_match_the_registry() -> None:
    document = DOC.read_text(encoding="utf-8")
    assert render(document) == document, f"docs/serve-protocol.md tables are stale; run `{WRITE_COMMAND}`"


def test_schema_bundle_matches_the_registry() -> None:
    committed = BUNDLE.read_text(encoding="utf-8")
    assert committed == bundle(), f"docs/serve-protocol.schema.json is stale; run `{WRITE_COMMAND}`"
    Draft202012Validator.check_schema(json.loads(committed))


def test_serve_contract_checks_method_params_and_results() -> None:
    from tests.support.serve_contract import validate_reply

    params = {"name": "page"}
    validate_reply("mcp_auth_status", params, {"result": {"data": {"state": "idle"}}})
    with pytest.raises(AssertionError, match="required property"):
        validate_reply("mcp_auth_status", params, {"result": {"data": {}}})
    with pytest.raises(AssertionError, match="Additional properties"):
        validate_reply("mcp_auth_status", {**params, "scope": "user"}, {"result": {"data": {"state": "idle"}}})
    # an error reply carries no result, so its request params are not checked
    validate_reply("mcp_auth_status", {"name": 1}, {"error": {"code": -32602, "message": "invalid params"}})


_HEX = "0123456789abcdef0123456789abcdef"
_CHILD = {"child_instance_id": "c1", "child_session_path": "agents/1", "description": "d", "text": "t"}


# real payloads the server accepts or sends; each was rejected by an earlier bundle
@pytest.mark.parametrize(("pointer", "value"), [
    # docs/serve-protocol.md params examples; read_page.resume reads a null cursor as the first page
    ("/methods/telemetry_sessions/params", {"limit": 50, "cursor": None, "start_ns": None, "end_ns": None,
                                            "status": "all", "profile": None, "model": None, "session_id": _HEX}),
    ("/methods/telemetry_trace/params", {"trace_id": _HEX, "cursor": None, "limit": 500}),
    ("/methods/telemetry_overview/params", {"start_ns": None, "end_ns": None, "bucket": "hour", "limit": 200,
                                            "cursor": None}),
    ("/methods/state_sessions/params", {"limit": 50, "cursor": None}),
    ("/methods/session_history_read/params", {"session_id": "s", "cursor": None}),
    # runtime/loop/relay.py relay status notice
    ("/events/sub_agent_receipt/params", {"event": "sub_agent_receipt", "session_id": "s", "data": {
        "kind": "harness_notice", "notification_id": "n1", "text": "relay connected"}}),
    # handlers/lifecycle.py project registry notice, an unmapped kind
    ("/events/sub_agent_receipt/params", {"event": "sub_agent_receipt", "session_id": "s", "data": {
        "kind": "project_registry_busy", "notification_id": "n2", "text": "busy"}}),
    # validation.optional_string accepts an explicit null
    ("/methods/new_session/params", {"model": None, "provider": None, "approval_mode": None}),
    ("/methods/project_init/params", {"directory": "/tmp/p", "name": None}),
    # a duplicate delivery id returns the stored outcome of another method
    ("/methods/send/result", {"accepted": True, "duplicate": True}),
    ("/methods/send/result", {"accepted": False, "duplicate": True, "status": "dropped"}),
    ("/methods/send_images/result", {"accepted": True, "duplicate": True}),
    # a notice stored before origin existed
    ("/events/child_idle/params", {"event": "child_idle", "session_id": "s", "data": {
        **_CHILD, "kind": "child_idle", "status": "child_idle"}}),
    # core/session.py SessionManager.delete returns its index repair warning as text
    ("/methods/delete_session/result", {"session_id": "s", "index_repair": "index entry was repaired"}),
    # connections.py rewrites user_message attachments as handle rows under content_read
    ("/events/user_message/params", {"event": "user_message", "session_id": "s", "text": "look", "mode": "send", "attachments": [
        {"type": "attachment", "name": "a.png", "size": 2, "handle": "r1.row.mc.1"}]}),
])
def test_schema_accepts_real_wire_payloads(pointer: str, value: dict[str, object]) -> None:
    from tests.support.serve_contract import check_schema

    check_schema(value, pointer)
