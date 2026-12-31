def test_known_model_names_lists_live_and_static_model_once(monkeypatch) -> None:
    from zeta.models import catalog

    # test-contract: seam isolate the process-wide live catalog from other tests
    monkeypatch.setattr(catalog, "_LISTINGS", {})
    catalog.publish_listing(catalog.ModelListing("claude", frozenset({"claude-sonnet-4-6"})))

    assert catalog.known_model_names().count("claude-sonnet-4-6") == 1
