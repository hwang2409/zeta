import json

from jsonschema import Draft202012Validator

from zeta.server.protocol_schema import BUNDLE, DOC, WRITE_COMMAND, bundle, render


def test_generated_doc_tables_match_the_registry() -> None:
    document = DOC.read_text(encoding="utf-8")
    assert render(document) == document, f"docs/serve-protocol.md tables are stale; run `{WRITE_COMMAND}`"


def test_schema_bundle_matches_the_registry() -> None:
    committed = BUNDLE.read_text(encoding="utf-8")
    assert committed == bundle(), f"docs/serve-protocol.schema.json is stale; run `{WRITE_COMMAND}`"
    Draft202012Validator.check_schema(json.loads(committed))
