"""Tests for model classes, frontmatter rules, and TUI/serve catalog rendering (ZETA-630 S1)."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from tests.support.serve_contract import ServeContract
from zeta.accounts import model_admission
from zeta.agent.presets import AgentPreset
from zeta.config.settings import load_settings, resolve
from zeta.core.session import SessionManager
from zeta.core.store import ConversationStore
from zeta.models import catalog
from zeta.models.catalog import (
    DEFAULT_MODELS,
    CatalogRoute,
    HomeIdentity,
    ModelListing,
    publish_listing,
)
from zeta.models.classes import (
    DEFAULT_MODEL_CLASS,
    resolve_model_class,
)
from zeta.protocol.types import StreamEvent, ToolCall
from zeta.skills.agent_catalog import AgentCatalog, build_agent, discover_session_agents
from zeta.skills.discovery import MarkdownDocument
from zeta.tui.agent_card import AgentNavigation

HOME_ID = HomeIdentity(1, 200, "/homes/classes")
NOW = 2_000_000_000.0


@pytest.fixture(autouse=True)
def _isolated_listings(monkeypatch: pytest.MonkeyPatch) -> None:
    # test-contract: seam isolate process-wide model listings
    monkeypatch.setattr(catalog, "_LISTINGS", {})
    # test-contract: seam isolate process-wide successor dedupe set
    monkeypatch.setattr(model_admission, "_NOTICED", set())


def _doc(tmp_path: Path, metadata: dict[str, object]) -> MarkdownDocument:
    path = tmp_path / f"{metadata['name']}.md"
    return MarkdownDocument(path=path, entry_path=path, root=tmp_path, metadata=metadata, body="body", raw=b"")


def test_settings_model_classes_parsing_and_resolution(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home = tmp_path / "home"
    home.mkdir()
    (home / "settings.toml").write_text(
        """
provider = "codex"

[model_classes]
frontier = ["claude-opus-5-5", "gpt-6.2-sol", "claude-opus-5-5", "not-a-real-model"]
empty = []
wrong_type = "claude-opus-5-5"
bad_entry = ["claude-opus-5-5", 42]
blank_entry = ["   "]
""",
        encoding="utf-8",
    )
    loaded = load_settings(home=home)
    assert loaded.settings.model_classes == {
        "frontier": ("claude-opus-5-5", "gpt-6.2-sol", "not-a-real-model"),
    }
    joined = "\n".join(loaded.notices)
    assert "duplicate model 'claude-opus-5-5'" in joined
    assert "model_classes.empty" in joined
    assert "model_classes.wrong_type" in joined
    assert "model_classes.bad_entry" in joined
    assert "model_classes.blank_entry" in joined

    resolved_cfg = resolve(
        loaded.settings,
        cli_provider=None,
        cli_model=None,
        cli_yolo=None,
        cli_token_budget=None,
    )
    assert resolved_cfg.model_classes == loaded.settings.model_classes

    # Non-table model_classes produces a notice without crashing.
    bad_home = tmp_path / "bad-home"
    bad_home.mkdir()
    (bad_home / "settings.toml").write_text('model_classes = "oops"\n', encoding="utf-8")
    bad_loaded = load_settings(home=bad_home)
    assert bad_loaded.settings.model_classes == {}
    assert any("model_classes" in notice and "expected table" in notice for notice in bad_loaded.notices)

    # Packaged default class uses the default claude and codex models.
    default_notices: list[str] = []
    assert resolve_model_class(DEFAULT_MODEL_CLASS, loaded.settings.model_classes, notices=default_notices) == (
        DEFAULT_MODELS["claude"],
        DEFAULT_MODELS["codex"],
    )
    assert default_notices == []

    # Unknown model is dropped with one discovery notice.
    notices: list[str] = []
    assert resolve_model_class("frontier", loaded.settings.model_classes, notices=notices) == (
        "claude-opus-5-5",
        "gpt-6.2-sol",
    )
    assert len(notices) == 1 and "not-a-real-model" in notices[0]

    # ZETA-617 successor rule and listing refusal apply to class entries.
    monkeypatch.setattr(catalog.time, "time", lambda: NOW)
    claude_route = CatalogRoute(HOME_ID, "claude", "anthropic:work", "a" * 32)
    codex_route = CatalogRoute(HOME_ID, "codex", "codex:work", "b" * 32)
    publish_listing(ModelListing("claude", frozenset({"claude-opus-5-5"}), claude_route, True, NOW - 10, NOW + 600))
    publish_listing(ModelListing("codex", frozenset({"gpt-6.2-luna"}), codex_route, True, NOW - 10, NOW + 600))
    events: list[StreamEvent] = []
    refusal_notices: list[str] = []
    models = resolve_model_class(
        "mix",
        {"mix": ("claude-opus-4-5", "gpt-5.6-sol")},
        notices=refusal_notices,
        on_successor=events.append,
    )
    # claude-opus-4-5 succeeds to claude-opus-5-5; gpt-5.6-sol is refused everywhere with no sol successor.
    assert models == ("claude-opus-5-5",)
    assert len(events) == 1 and events[0].data["successor_model"] == "claude-opus-5-5"
    assert len(refusal_notices) == 1 and "gpt-5.6-sol" in refusal_notices[0]


def test_frontmatter_model_and_model_class_conflict(tmp_path: Path) -> None:
    doc = _doc(tmp_path, {
        "name": "worker",
        "description": "w",
        "model": "gpt-6.2-sol",
        "model_class": "frontier",
    })
    with pytest.raises(ValueError, match="both model and model_class"):
        build_agent(doc, "home", [])


def test_stale_fallback_model_notice_and_no_behavior(tmp_path: Path) -> None:
    notices: list[str] = []
    doc = _doc(tmp_path, {
        "name": "worker",
        "description": "w",
        "model_class": "frontier",
        "fallback_model": "claude-opus-5-5",
    })
    preset = build_agent(doc, "home", notices)
    assert preset.model_class == "frontier"
    assert not hasattr(preset, "fallback_model")
    assert len(notices) == 1
    assert str(notices[0]).startswith("agent ")
    assert "fallback_model was removed; use model_class" in str(notices[0])
    snapshot = AgentCatalog((preset,)).to_snapshot()
    assert snapshot[0]["model_class"] == "frontier"
    assert "fallback_model" not in snapshot[0]
    # Persisted meta.json snapshots from older builds stay readable.
    legacy = [{**snapshot[0], "fallback_model": "claude-opus-5-5"}]
    restored = AgentCatalog.from_snapshot(legacy)
    assert restored.find("worker").model_class == "frontier"


def test_discovery_notices_unknown_model_class(tmp_path: Path) -> None:
    home = tmp_path / "home"
    agents_dir = home / "agents"
    agents_dir.mkdir(parents=True)
    (home / "settings.toml").write_text(
        '[model_classes]\nfrontier = ["claude-opus-5-5", "gpt-6.2-sol"]\n',
        encoding="utf-8",
    )
    (agents_dir / "known.md").write_text(
        "---\nname: known\ndescription: k\nmodel_class: frontier\n---\nWork.\n",
        encoding="utf-8",
    )
    (agents_dir / "packaged.md").write_text(
        "---\nname: packaged\ndescription: p\nmodel_class: default\n---\nWork.\n",
        encoding="utf-8",
    )
    (agents_dir / "typo.md").write_text(
        "---\nname: typo\ndescription: t\nmodel_class: frontire\n---\nWork.\n",
        encoding="utf-8",
    )
    discovered = discover_session_agents(home=home)
    assert discovered.find("known").model_class == "frontier"
    assert discovered.find("packaged").model_class == "default"
    assert discovered.find("typo").model_class == "frontire"
    assert len(discovered.notices) == 1
    assert "unknown model_class 'frontire'" in discovered.notices[0]
    assert discovered.notices[0].startswith("agent ")


def test_external_harness_rejects_model_class(tmp_path: Path) -> None:
    doc = _doc(tmp_path, {
        "name": "agy",
        "description": "external worker",
        "harness": "agy",
        "model_class": "frontier",
    })
    with pytest.raises(ValueError, match="model_class"):
        build_agent(doc, "home", [])


@pytest.mark.asyncio
async def test_catalog_row_renders_model_class_in_serve_and_tui(tmp_path: Path) -> None:
    agents_dir = tmp_path / "home" / "agents"
    agents_dir.parent.mkdir(mode=0o700)
    agents_dir.mkdir()
    (agents_dir / "worker.md").write_text(
        "---\nname: worker\ndescription: frontier worker\nmodel_class: frontier\n---\nWork.\n",
        encoding="utf-8",
    )
    contract = await ServeContract.start(tmp_path, "websocket")
    try:
        observer = await contract.connect("observer")
        await observer.request("hello", "hello", {
            "protocol_version": "1.2",
            "role": "observer",
            "features": ["serve_observers", "library_read_v1"],
        })
        items = (await observer.request("profiles", "agent_profile_catalog"))["result"]["data"]["items"]
        worker_row = next(item for item in items if item["name"] == "worker")
        general_row = next(item for item in items if item["name"] == "general")
        assert worker_row["model_class"] == "frontier"
        assert worker_row["model"] is None
        assert general_row["model_class"] is None
    finally:
        await contract.close()

    # Real TUI AgentListControl render path (run off-loop to respect off-loop session locks).
    def render_tui_rows() -> list[str]:
        opened = SessionManager(tmp_path / "tui-home").create(provider="codex", model="offline", cwd=tmp_path)
        with opened.store as store:
            with ConversationStore(store.session_dir / "agents", session_id="1"):
                store.register_agent_child(
                    ToolCall("call-1", "agent", {"prompt": "work", "description": "frontier task"}),
                    child_session_path=str(store.session_dir / "agents" / "1"),
                    description="frontier task",
                    agent_type="worker",
                    background=True,
                    child_instance_id=f"{store.session_id}:1",
                )
            worker_preset = AgentPreset(
                name="worker",
                tool_names=None,
                preamble="",
                selection_guidance="frontier worker",
                model_class="frontier",
                source="home",
            )
            nav = AgentNavigation(store)
            nav.agent_catalog = AgentCatalog((worker_preset,))
            content = nav.list_control.create_content(120, 42)
            return ["".join(fragment[1] for fragment in content.get_line(i)) for i in range(content.line_count)]

    rows = await asyncio.to_thread(render_tui_rows)
    assert any("frontier task · worker · class:frontier · running" in row for row in rows), rows
