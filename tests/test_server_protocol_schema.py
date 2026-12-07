from zeta.server.protocol_schema import DOC, WRITE_COMMAND, render


def test_generated_doc_tables_match_the_registry() -> None:
    document = DOC.read_text(encoding="utf-8")
    assert render(document) == document, f"docs/serve-protocol.md tables are stale; run `{WRITE_COMMAND}`"
