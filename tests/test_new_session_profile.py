"""Serve new_session root profile/model_class table test and session metadata round trip."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from tests.support.fake_backend import FakeBackend
from tests.support.serve_close import close_serve
from tests.support.server_client import open_serve_tcp, request
from zeta.core.session import SessionManager, read_session_metadata
from zeta.core.session_metadata import SessionMetadata
from zeta.server import ZetaServer


def _seed_home(home: Path) -> None:
    home.mkdir(parents=True, exist_ok=True)
    home.chmod(0o700)
    (home / "settings.toml").write_text(
        '[model_classes]\nfast = ["claude-haiku-4-5", "gpt-5.4-mini"]\n',
        encoding="utf-8",
    )
    agents = home / "agents"
    agents.mkdir(exist_ok=True)
    (agents / "auditor.md").write_text(
        "---\n"
        "name: auditor\n"
        "description: read-only auditor\n"
        "model: claude-sonnet-4-6\n"
        "tools: [read, search]\n"
        "allow_delegation: false\n"
        "---\n"
        "Audit carefully before reporting.\n",
        encoding="utf-8",
    )
    (agents / "external.md").write_text(
        "---\n"
        "name: external\n"
        "description: external harness profile\n"
        "harness: agy\n"
        "---\n"
        "External worker.\n",
        encoding="utf-8",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("params", "expected"),
    [
        pytest.param(
            {"profile": "auditor"},
            {
                "ok": True,
                "provider": "claude",
                "model": "claude-sonnet-4-6",
                "profile": "auditor",
                "model_class": None,
                "tool_allow": ["read", "search"],
                "deny_agent": True,
                "prompt_contains": "Audit carefully before reporting.",
            },
            id="profile-ok",
        ),
        pytest.param(
            {"profile": "missing"},
            {"ok": False, "code": -32602, "reason": "profile_not_found"},
            id="unknown-profile",
        ),
        pytest.param(
            {"profile": "external"},
            {"ok": False, "code": -32602, "reason": "invalid_profile"},
            id="invalid-profile",
        ),
        pytest.param(
            {"model_class": "fast"},
            {
                "ok": True,
                "provider": "claude",
                "model": "claude-haiku-4-5",
                "profile": None,
                "model_class": "fast",
                "tool_allow": None,
                "deny_agent": False,
                "prompt_contains": None,
            },
            id="class-ok",
        ),
        pytest.param(
            {"model_class": "fast"},
            {
                "ok": True,
                "provider": "claude",
                "model": "claude-haiku-4-5",
                "profile": None,
                "model_class": "fast",
                "tool_allow": None,
                "deny_agent": False,
                "prompt_contains": None,
                "resume": True,
            },
            id="class-resume",
        ),
        pytest.param(
            {"model_class": "missing"},
            {"ok": False, "code": -32602, "reason": "model_class_not_found"},
            id="unknown-class",
        ),
        pytest.param(
            {"profile": "auditor", "model_class": "fast", "model": "gpt-5.4-mini"},
            {
                "ok": True,
                "provider": "codex",
                "model": "gpt-5.4-mini",
                "profile": "auditor",
                "model_class": None,
                "tool_allow": ["read", "search"],
                "deny_agent": True,
                "prompt_contains": "Audit carefully before reporting.",
            },
            id="model-wins",
        ),
    ],
)
async def test_serve_new_session_profile_and_model_class(
    tmp_path: Path, params: dict[str, Any], expected: dict[str, Any],
) -> None:
    home = tmp_path / "home"
    cwd = tmp_path / "work"
    cwd.mkdir()
    _seed_home(home)
    def _make_server() -> ZetaServer:
        return ZetaServer(
            home=home,
            cwd=cwd,
            port=0,
            provider="codex",
            auto_memory=False,
            backend_factory=lambda _provider, model, _home: (FakeBackend([]), model or "gpt-5.4-mini"),
        )

    server = _make_server()
    await server.start()
    reader, writer = await open_serve_tcp(server)
    session_id: str | None = None
    try:
        hello = (await request(reader, writer, 1, "hello", {
            "protocol_version": "1.2",
            "features": ["new_session_profile_v1", "state_read_v1"],
        }))[-1]
        assert "new_session_profile_v1" in hello["result"]["capabilities"]["features"]

        response = (await request(reader, writer, 2, "new_session", params))[-1]
        if not expected["ok"]:
            assert response["error"]["code"] == expected["code"]
            assert response["error"]["data"]["reason"] == expected["reason"]
            assert server.controllers.attached().runtime.opened is None
            return

        session = response["result"]["session"]
        session_id = session["session_id"]
        assert session["provider"] == expected["provider"]
        assert session["model"] == expected["model"]
        assert session.get("profile") == expected["profile"]
        assert session.get("model_class") == expected["model_class"]
        assert session["tool_allow"] == expected["tool_allow"]
        if expected["deny_agent"]:
            assert "agent" in session["tool_deny"]
        if expected["prompt_contains"] is not None:
            assert expected["prompt_contains"] in session["system_prompt"]

        runtime = server.controllers.attached().runtime
        assert runtime.loop is not None
        assert runtime.loop.root_failover is not None
        assert runtime.loop.root_failover.model_class == expected["model_class"]

        listed = (await request(reader, writer, 3, "state_sessions", {}))[-1]
        row = next(
            item for item in listed["result"]["items"]
            if item["session_id"] == session_id
        )
        assert row["profile"] == expected["profile"]
    finally:
        await close_serve(server, writer)

    if expected.get("resume"):
        assert session_id is not None
        reopened = _make_server()
        await reopened.start()
        reader2, writer2 = await open_serve_tcp(reopened)
        try:
            await request(reader2, writer2, 1, "hello", {
                "protocol_version": "1.2",
                "features": ["new_session_profile_v1", "state_read_v1"],
            })
            resumed = (await request(reader2, writer2, 2, "resume", {"session_id": session_id}))[-1]
            assert resumed["result"]["session"]["session_id"] == session_id
            assert resumed["result"]["session"].get("model_class") == expected["model_class"]
            resumed_runtime = reopened.controllers.attached().runtime
            assert resumed_runtime.loop is not None
            assert resumed_runtime.loop.root_failover is not None
            assert resumed_runtime.loop.root_failover.model_class == expected["model_class"]
        finally:
            await close_serve(reopened, writer2)


def test_session_meta_profile_and_model_class_round_trip(tmp_path: Path) -> None:
    home = tmp_path / "home"
    cwd = tmp_path / "work"
    cwd.mkdir()
    manager = SessionManager(home, user_home=tmp_path)
    try:
        opened = manager.create(
            provider="claude",
            model="claude-sonnet-4-6",
            cwd=cwd,
            profile="auditor",
            model_class="fast",
            auto_project=False,
        )
        session_id = opened.metadata.session_id
        meta_path = opened.store.session_dir / "meta.json"
        opened.store.close()

        loaded = read_session_metadata(home / "sessions", session_id)
        assert loaded.profile == "auditor"
        assert loaded.model_class == "fast"
        raw = json.loads(meta_path.read_text(encoding="utf-8"))
        assert raw["profile"] == "auditor"
        assert raw["model_class"] == "fast"

        legacy = {k: v for k, v in raw.items() if k not in {"profile", "model_class"}}
        restored = SessionMetadata.from_dict(legacy, path=meta_path)
        assert restored.profile is None
        assert restored.model_class is None
        assert "profile" not in restored.to_dict()
        assert "model_class" not in restored.to_dict()
    finally:
        manager._storage_lease.close()
