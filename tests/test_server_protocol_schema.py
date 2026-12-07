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
