"""Acceptance tests for negotiated ``home_instruction_v1`` read/write/delete and idle refresh."""

from __future__ import annotations

import asyncio
import fcntl
import hashlib
import json
import os
import stat
import threading
from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from typing import Any

import pytest
from rich.text import Text

from tests.support.fake_backend import FakeBackend, OfflineBackend
from tests.support.owned import await_or_fail, hang_guard
from tests.support.serve_close import close_serve
from tests.support.serve_contract import ServeContract, validate_frame, validate_reply
from tests.support.server_client import send
from tests.support.sockets import short_socket_path
from tests.test_server import _connect, _read, _request
from zeta.agent.plan_mode import plan_mode_prompt
from zeta.config import home_instruction
from zeta.core.project_context import load_project_context
from zeta.core.session import SessionManager
from zeta.core.session_files import read_session_file
from zeta.memory import safety as memory_safety
from zeta.memory.safety import REDACTED_SECRET
from zeta.project_schema import MAX_MEMORY_FILE_SIZE
from zeta.prompts import load_packaged_identity
from zeta.protocol.types import (
    Message,
    MessageRole,
    StreamEvent,
    StreamEventType,
    TextContent,
    ToolSchema,
)
from zeta.providers.completion import owned_completion
from zeta.runtime.project_registry_state import ProjectRegistryState
from zeta.runtime.prompt_resume import resume_prompt
from zeta.server import ZetaServer
from zeta.server.protocol import EventDescriptor, FrameCodec
from zeta.skills import SkillCatalog
from zeta.tui.render import render_event

_FEATURES = ["serve_observers", "live_config_changed", "home_instruction_v1"]
_STALE = {
    "code": "stale_home_instruction_revision",
    "reason": "stale_home_instruction_revision",
}
_UNSAFE = {"code": "unsafe_path", "reason": "unsafe_path"}
_BUSY = {"code": "home_instruction_refresh_busy", "reason": "home_instruction_refresh_busy"}
_NOT_APPLICABLE = {
    "code": "home_instruction_not_applicable",
    "reason": "home_instruction_not_applicable",
}


def _prompt_text(prompt: object) -> str:
    if isinstance(prompt, str):
        return prompt
    if isinstance(prompt, Message):
        return "".join(
            block.text for block in prompt.content if isinstance(block, TextContent)
        )
    raise AssertionError(f"unexpected system prompt type: {type(prompt)!r}")


def _sha(raw: bytes | str) -> str:
    data = raw.encode("utf-8") if isinstance(raw, str) else raw
    return hashlib.sha256(data).hexdigest()


def _reason(reply: dict[str, Any]) -> str | None:
    assert reply["error"]["code"] == -32602, reply
    return reply["error"]["data"].get("reason")


def _make_home(parent: Path, name: str = "home") -> Path:
    home = parent / name
    home.mkdir(mode=0o700)
    os.chmod(home, 0o700)
    return home


def _server(tmp_path: Path, backend_factory=None) -> ZetaServer:
    return ZetaServer(
        provider="codex",
        home=tmp_path,
        socket_path=short_socket_path(tmp_path),
        backend_factory=backend_factory
        or (lambda provider, model, home: (FakeBackend([]), model or "offline")),
    )


async def _hello(
    reader,
    writer,
    *,
    features: list[str] | None = None,
    role: str | None = None,
) -> dict[str, Any]:
    params: dict[str, Any] = {
        "protocol_version": "1.2",
        "features": _FEATURES if features is None else features,
    }
    if role is not None:
        params["role"] = role
    return (await _request(reader, writer, "hello", "hello", params))[-1]


class _GatedBackend(OfflineBackend):
    """Deterministic backend that pauses turn execution on an asyncio Event."""

    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.system_prompts: list[str] = []

    @owned_completion
    async def complete(
        self,
        messages: Sequence[Message],
        tool_schemas: Sequence[ToolSchema],
    ) -> AsyncIterator[StreamEvent]:
        del tool_schemas
        system = "".join(
            block.text
            for message in messages
            if message.role is MessageRole.SYSTEM
            for block in message.content
            if isinstance(block, TextContent)
        )
        self.system_prompts.append(system)
        self.started.set()
        await await_or_fail(self.release.wait(), what="gated turn release")
        yield StreamEvent(StreamEventType.MESSAGE_START)
        yield StreamEvent(StreamEventType.MESSAGE_UPDATE, delta="ok")
        yield StreamEvent(
            StreamEventType.MESSAGE_END,
            message=Message(MessageRole.ASSISTANT, [TextContent("ok")]),
        )


@pytest.mark.platform
@pytest.mark.asyncio
async def test_fixed_resource_cas_safety_redaction_and_ownership(tmp_path: Path) -> None:
    home = tmp_path / "home"
    outside = tmp_path / "outside"
    outside.mkdir()
    contract = await ServeContract.start(tmp_path, "websocket")
    try:
        # Unnegotiated calls (including home_instruction_v1 without live_config_changed) stay -32601
        unnegotiated = await contract.connect("controller")
        no_dep = await unnegotiated.request(
            "hello-no-dep",
            "hello",
            {"protocol_version": "1.2", "features": ["home_instruction_v1"]},
        )
        assert "home_instruction_v1" not in no_dep["result"]["capabilities"]["features"]
        for method in (
            "home_instruction_read",
            "home_instruction_write",
            "home_instruction_delete",
            "home_instruction_refresh",
        ):
            denied = await unnegotiated.request(f"un-{method}", method, {})
            assert denied["error"]["code"] == -32601

        observer = await contract.connect("observer")
        await observer.request(
            "obs-hello",
            "hello",
            {"protocol_version": "1.2", "role": "observer", "features": _FEATURES},
        )
        for method, params in (
            ("home_instruction_write", {"mutation": {"document": "x"}}),
            ("home_instruction_delete", {"revision": "0" * 64}),
            ("home_instruction_refresh", {"session_id": "s1"}),
        ):
            reply = await observer.request(f"obs-{method}", method, params)
            assert reply["error"]["code"] == -32008
            assert reply["error"]["data"] == {
                "code": "observer_read_only",
                "reason": "observer_read_only",
                "method": method,
            }

        await unnegotiated.close()
        client = await contract.connect("controller")
        hello = await client.request(
            "ctrl-hello", "hello", {"protocol_version": "1.2", "features": _FEATURES}
        )
        assert "home_instruction_v1" in hello["result"]["capabilities"]["features"]

        # Absent read does not seed
        missing = await client.request("read-missing", "home_instruction_read", {})
        assert _reason(missing) == "resource_not_found"
        assert not (home / "AGENTS.md").exists()

        # Absent delete -> resource_not_found
        missing_del = await client.request(
            "del-missing", "home_instruction_delete", {"revision": "0" * 64}
        )
        assert _reason(missing_del) == "resource_not_found"

        # Redaction marker rejected before lock
        marker = await client.request(
            "marker",
            "home_instruction_write",
            {"mutation": {"document": f"keep {REDACTED_SECRET} away"}},
        )
        assert _reason(marker) == "contains_redaction_marker"
        assert not (home / "AGENTS.md").exists()

        # 128 KiB exact boundary succeeds; 128 KiB + 1 byte refused
        exact_128k = "a" * MAX_MEMORY_FILE_SIZE
        created_exact = await client.request(
            "create-128k",
            "home_instruction_write",
            {"mutation": {"document": exact_128k}},
        )
        assert created_exact["result"] == {
            "revision": _sha(exact_128k),
            "redacted": False,
        }
        assert stat.S_IMODE((home / "AGENTS.md").stat().st_mode) == 0o600
        read_exact = await client.request("read-128k", "home_instruction_read", {})
        assert read_exact["result"] == {
            "revision": _sha(exact_128k),
            "document": exact_128k,
            "redacted": False,
        }
        assert "active_revision" not in read_exact["result"]

        too_big = await client.request(
            "write-too-big",
            "home_instruction_write",
            {
                "revision": _sha(exact_128k),
                "mutation": {"document": "b" * (MAX_MEMORY_FILE_SIZE + 1)},
            },
        )
        assert _reason(too_big) == "document_too_large"

        # Create-if-absent when present -> stale
        dup_create = await client.request(
            "dup-create",
            "home_instruction_write",
            {"mutation": {"document": "other"}},
        )
        assert dup_create["error"]["code"] == -32009
        assert dup_create["error"]["data"] == _STALE

        # Replace existing 0644 file produces 0600 (never inherits old unsafe mode)
        os.chmod(home / "AGENTS.md", 0o644)
        token = "sk_home_instruction_secret_98765"
        secret_doc = f"# Instructions\nAPI key: {token}\n"
        replaced = await client.request(
            "replace-secret",
            "home_instruction_write",
            {"revision": _sha(exact_128k), "mutation": {"document": secret_doc}},
        )
        assert replaced["result"] == {"revision": _sha(secret_doc), "redacted": True}
        assert token not in json.dumps(replaced)
        assert stat.S_IMODE((home / "AGENTS.md").stat().st_mode) == 0o600
        assert (home / "AGENTS.md").read_text(encoding="utf-8") == secret_doc

        # Secret-bearing read omits document completely (no masked field)
        secret_read = await client.request("read-secret", "home_instruction_read", {})
        assert secret_read["result"] == {"revision": _sha(secret_doc), "redacted": True}
        assert "document" not in secret_read["result"]
        assert token not in json.dumps(secret_read)

        # Observer can read and sees identical redacted projection
        obs_read = await observer.request("obs-read-secret", "home_instruction_read", {})
        assert obs_read["result"] == secret_read["result"]

        # Stale replace & stale delete
        stale_write = await client.request(
            "stale-write",
            "home_instruction_write",
            {"revision": _sha(exact_128k), "mutation": {"document": "stale"}},
        )
        assert stale_write["error"]["code"] == -32009 and stale_write["error"]["data"] == _STALE
        stale_del = await client.request(
            "stale-del", "home_instruction_delete", {"revision": _sha(exact_128k)}
        )
        assert stale_del["error"]["code"] == -32009 and stale_del["error"]["data"] == _STALE

        # Held lock -> -32004 operation_busy
        with (home / ".home-instruction.lock").open("a+") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            busy = await client.request(
                "lock-busy", "home_instruction_delete", {"revision": _sha(secret_doc)}
            )
        assert busy["error"]["code"] == -32004
        assert busy["error"]["data"] == {"code": "operation_busy", "reason": "operation_busy"}

        # Delete exact revision -> {}
        deleted = await client.request(
            "delete-ok", "home_instruction_delete", {"revision": _sha(secret_doc)}
        )
        assert deleted["result"] == {}
        assert not (home / "AGENTS.md").exists()

        # Sessionless refresh -> no_active_session
        no_sess = await client.request(
            "refresh-no-sess", "home_instruction_refresh", {"session_id": "abc"}
        )
        assert no_sess["error"]["code"] == -32003
        assert no_sess["error"]["data"]["code"] == "no_active_session"
    finally:
        await contract.close()


@pytest.mark.platform
@pytest.mark.asyncio
async def test_strict_read_and_refresh_identical_errors_and_growth_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "target.md").write_text("outside", encoding="utf-8")

    home = _make_home(tmp_path)
    agents_path = home / "AGENTS.md"
    agents_path.write_text("initial home\n", encoding="utf-8")

    server = _server(home)
    reader, writer = await _connect(server)
    try:
        await _hello(reader, writer)
        created = (await _request(reader, writer, "new", "new_session", {"provider": "codex"}))[-1]
        session_id = created["result"]["session"]["session_id"]

        # Verify wrong/prefix session_id refused
        mismatch = (
            await _request(
                reader,
                writer,
                "prefix",
                "home_instruction_refresh",
                {"session_id": session_id[:8]},
            )
        )[-1]
        assert mismatch["error"]["code"] == -32003
        assert mismatch["error"]["data"]["code"] == "session_mismatch"

        async def check_identical(label: str, expected_code: int, expected_data: dict[str, str]) -> None:
            r_err = (await _request(reader, writer, f"r-{label}", "home_instruction_read", {}))[-1]["error"]
            f_err = (
                await _request(
                    reader,
                    writer,
                    f"f-{label}",
                    "home_instruction_refresh",
                    {"session_id": session_id},
                )
            )[-1]["error"]
            assert r_err == f_err, f"{label}: read={r_err} refresh={f_err}"
            assert r_err["code"] == expected_code
            assert r_err["data"] == expected_data

        # 1. Valid symlink
        agents_path.unlink()
        agents_path.symlink_to(outside / "target.md")
        await check_identical("symlink", -32000, _UNSAFE)

        # 2. Dangling symlink
        agents_path.unlink()
        agents_path.symlink_to(outside / "missing.md")
        await check_identical("dangling-symlink", -32000, _UNSAFE)

        # 3. Directory
        agents_path.unlink()
        agents_path.mkdir()
        await check_identical("dir", -32000, _UNSAFE)

        # 4. FIFO
        agents_path.rmdir()
        os.mkfifo(agents_path)
        await check_identical("fifo", -32000, _UNSAFE)

        # 5. Hard link (st_nlink > 1)
        agents_path.unlink()
        agents_path.write_text("shared\n", encoding="utf-8")
        link_copy = home / "AGENTS.hardlink"
        os.link(agents_path, link_copy)
        await check_identical("hardlink", -32000, _UNSAFE)
        link_copy.unlink()

        # 6. Invalid UTF-8
        agents_path.write_bytes(b"\xff\xfe\xfd")
        await check_identical("utf8", -32000, _UNSAFE)

        # 7. Oversized > 128 KiB
        agents_path.write_bytes(b"x" * (MAX_MEMORY_FILE_SIZE + 1))
        await check_identical(
            "oversize",
            -32007,
            {"code": "result_too_large", "reason": "result_too_large"},
        )

        # 8. File growth during bounded read past 128 KiB
        agents_path.write_bytes(b"a" * 16)
        real_read_session = read_session_file

        def growing_read(directory_fd: int, name: str, *, limit: int | None = None, check=None) -> bytes:
            if name == "AGENTS.md":
                def grow_check(_info: os.stat_result) -> None:
                    with agents_path.open("ab") as fh:
                        fh.write(b"z" * (MAX_MEMORY_FILE_SIZE + 64))
                return real_read_session(directory_fd, name, limit=limit, check=grow_check)
            return real_read_session(directory_fd, name, limit=limit, check=check)

        monkeypatch.setattr(home_instruction, "read_session_file", growing_read)
        await check_identical(
            "growth",
            -32007,
            {"code": "result_too_large", "reason": "result_too_large"},
        )
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_refresh_injects_exact_read_bytes_even_under_concurrent_replacement_and_seeds_on_delete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = _make_home(tmp_path)
    agents_path = home / "AGENTS.md"
    first_text = "first managed instructions\n"
    agents_path.write_text(first_text, encoding="utf-8")

    server = _server(home)
    reader, writer = await _connect(server)
    try:
        await _hello(reader, writer)
        created = (await _request(reader, writer, "new", "new_session", {"provider": "codex"}))[-1]
        session_id = created["result"]["session"]["session_id"]

        # Write second text: mutation must NOT alter resident prompt or emit event
        second_text = "second managed instructions\n"
        wrote = (
            await _request(
                reader,
                writer,
                "write-2",
                "home_instruction_write",
                {"revision": _sha(first_text), "mutation": {"document": second_text}},
            )
        )[-1]
        assert wrote["result"] == {"revision": _sha(second_text), "redacted": False}
        state = server.controllers.attached().runtime.state
        assert state is not None
        assert state.home_instruction_revision == _sha(first_text)
        assert second_text.strip() not in _prompt_text(state.loop.context_assembler.system_prompt)

        # Replace AGENTS.md on disk immediately AFTER read_or_seed_for_composition returns;
        # composition must inject the exact bytes read, NEVER reopen AGENTS.md.
        racer_text = "racer bytes written after read\n"
        real_read_or_seed = home_instruction.read_or_seed_for_composition

        def read_then_race(target_home: Path) -> home_instruction.HomeInstruction:
            value = real_read_or_seed(target_home)
            agents_path.write_text(racer_text, encoding="utf-8")
            return value

        monkeypatch.setattr(home_instruction, "read_or_seed_for_composition", read_then_race)
        refreshed = (
            await _request(
                reader,
                writer,
                "refresh-race",
                "home_instruction_refresh",
                {"session_id": session_id},
            )
        )[-1]
        assert refreshed["result"] == {"active_revision": _sha(second_text)}
        assert second_text.strip() in _prompt_text(state.loop.context_assembler.system_prompt)
        assert racer_text.strip() not in _prompt_text(state.loop.context_assembler.system_prompt)
        assert state.home_instruction_revision == _sha(second_text)

        # Delete then refresh: atomically seeds packaged identity under lock and consumes it
        monkeypatch.setattr(home_instruction, "read_or_seed_for_composition", real_read_or_seed)
        deleted = (
            await _request(
                reader,
                writer,
                "delete-racer",
                "home_instruction_delete",
                {"revision": _sha(racer_text)},
            )
        )[-1]
        assert deleted["result"] == {}
        assert not agents_path.exists()

        seeded_refresh = (
            await _request(
                reader,
                writer,
                "refresh-seed",
                "home_instruction_refresh",
                {"session_id": session_id},
            )
        )[-1]
        packaged = load_packaged_identity()
        assert seeded_refresh["result"] == {"active_revision": _sha(packaged)}
        assert agents_path.read_text(encoding="utf-8") == packaged
        assert stat.S_IMODE(agents_path.stat().st_mode) == 0o600
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_create_race_and_interrupted_publish_atomicity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = _make_home(tmp_path)
    target = home / "AGENTS.md"
    winner = "winner instructions\n"

    # Create race loses with stale_home_instruction_revision
    real_write_if_absent = home_instruction.write_session_file_if_absent

    def race_before_create(home_fd: int, filename: str, raw: bytes) -> bool:
        target.write_text(winner, encoding="utf-8")
        return real_write_if_absent(home_fd, filename, raw)

    release = threading.Event()
    server = _server(home)
    reader, writer = await _connect(server)
    try:
        await _hello(reader, writer)
        with monkeypatch.context() as mp:
            mp.setattr(home_instruction, "write_session_file_if_absent", race_before_create)
            raced = (
                await _request(
                    reader,
                    writer,
                    "create-race",
                    "home_instruction_write",
                    {"mutation": {"document": "loser"}},
                )
            )[-1]
        assert raced["error"]["code"] == -32009 and raced["error"]["data"] == _STALE
        assert target.read_text(encoding="utf-8") == winner
        assert not any(p.name.startswith(".AGENTS.md.") for p in home.iterdir())

        # Interrupted publish leaves old or new file, never partial or temp junk
        real_replace = os.replace
        entered, finished = threading.Event(), threading.Event()
        mode = {"fail": True}

        def publish(src, dst, **kwargs):
            if dst != "AGENTS.md":
                return real_replace(src, dst, **kwargs)
            if mode["fail"]:
                raise OSError("interrupted at publish")
            entered.set()
            release.wait(hang_guard())
            try:
                return real_replace(src, dst, **kwargs)
            finally:
                finished.set()

        monkeypatch.setattr(os, "replace", publish)
        failed = (
            await _request(
                reader,
                writer,
                "fail-replace",
                "home_instruction_write",
                {"revision": _sha(winner), "mutation": {"document": "new-v1"}},
            )
        )[-1]
        assert failed["error"] == {
            "code": -32000,
            "message": "unexpected server or storage failure",
        }
        assert target.read_text(encoding="utf-8") == winner

        mode["fail"] = False
        replacement = "new-v2\n"
        frame = {
            "jsonrpc": "2.0",
            "id": "cancel-write",
            "method": "home_instruction_write",
            "params": {"revision": _sha(winner), "mutation": {"document": replacement}},
        }
        writer.write((json.dumps(frame) + "\n").encode("utf-8"))
        await await_or_fail(writer.drain(), what="send write frame")
        assert await await_or_fail(
            asyncio.to_thread(entered.wait, hang_guard()), what="write reached replace"
        )
        writer.close()
        release.set()
        assert await await_or_fail(
            asyncio.to_thread(finished.wait, hang_guard()), what="replace finished"
        )
        assert target.read_text(encoding="utf-8") in (winner, replacement)
        assert not any(p.name.startswith(".AGENTS.md.") for p in home.iterdir())
    finally:
        release.set()
        await close_serve(server)


@pytest.mark.platform
def test_ordinary_resume_keeps_legacy_home_compatibility_while_strict_reader_rejects(
    tmp_path: Path,
) -> None:
    cwd = tmp_path / "work"
    cwd.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    legacy_text = "legacy symlink instructions\n"
    (outside / "legacy_agents.md").write_text(legacy_text, encoding="utf-8")

    # 1. Symlinked AGENTS.md
    home_sym = tmp_path / "home_sym"
    home_sym.mkdir()
    (home_sym / "AGENTS.md").symlink_to(outside / "legacy_agents.md")
    with pytest.raises(home_instruction.HomeInstructionError) as exc_sym:
        home_instruction.read(home_sym)
    assert exc_sym.value.code == "unsafe_path"
    ctx_sym = load_project_context(
        cwd=cwd,
        repo_root=cwd,
        zeta_home=home_sym,
        catalog=SkillCatalog.empty(),
        registry=ProjectRegistryState(None),
    )
    assert legacy_text.strip() in ctx_sym.system_prompt
    assert ctx_sym.prompt_recipe == "default"

    # 2. Oversized >128 KiB AGENTS.md accepted by ordinary resume
    home_big = _make_home(tmp_path, "home_big")
    big_text = "L" * (MAX_MEMORY_FILE_SIZE + 512)
    (home_big / "AGENTS.md").write_text(big_text, encoding="utf-8")
    with pytest.raises(home_instruction.HomeInstructionError) as exc_big:
        home_instruction.read(home_big)
    assert exc_big.value.code == "result_too_large"
    manager = SessionManager(home_big)
    opened = manager.create(
        provider="codex",
        model="gpt-5.6-luna",
        cwd=cwd,
        system_prompt="old",
        context_files=[],
        prompt_recipe="default",
        prompt_components={},
    )
    session_id = opened.metadata.session_id
    opened.store.close()
    reopened = manager.open(session_id)
    try:
        resumed = resume_prompt(
            reopened.metadata,
            manager=manager,
            store=reopened.store,
            home=home_big,
            repo_root=cwd,
            inbox_enabled=False,
            registry=ProjectRegistryState(None),
        )
        assert big_text in resumed.context.system_prompt
        assert resumed.context.prompt_recipe == "default"
    finally:
        reopened.store.close()


@pytest.mark.asyncio
async def test_recipe_transitions_and_non_default_refusals(tmp_path: Path) -> None:
    home = _make_home(tmp_path)
    initial = "default home instructions\n"
    (home / "AGENTS.md").write_text(initial, encoding="utf-8")

    server = _server(home)
    reader, writer = await _connect(server)
    try:
        await _hello(reader, writer)
        created = (await _request(reader, writer, "new", "new_session", {"provider": "codex"}))[-1]
        session_id = created["result"]["session"]["session_id"]
        record = server.controllers.attached()
        manager = record.runtime.manager
        state = record.runtime.state
        assert state is not None
        before_prompt = _prompt_text(state.loop.context_assembler.system_prompt)
        before_meta = await asyncio.to_thread(manager.read_metadata, session_id)
        before_rev = state.home_instruction_revision
        assert before_rev == _sha(initial)

        # Update AGENTS.md, then create SYSTEM.md -> candidate becomes custom -> not_applicable
        updated = "updated home instructions\n"
        (home / "AGENTS.md").write_text(updated, encoding="utf-8")
        (home / "SYSTEM.md").write_text("custom system override\n", encoding="utf-8")
        res_sys = (
            await _request(
                reader,
                writer,
                "ref-sys",
                "home_instruction_refresh",
                {"session_id": session_id},
            )
        )[-1]
        assert res_sys["error"]["code"] == -32005
        assert res_sys["error"]["data"] == _NOT_APPLICABLE
        assert _prompt_text(state.loop.context_assembler.system_prompt) == before_prompt
        assert state.home_instruction_revision == before_rev
        assert (await asyncio.to_thread(manager.read_metadata, session_id)).system_prompt == before_meta.system_prompt
        (home / "SYSTEM.md").unlink()

        # Repeat separately for newly created APPEND_SYSTEM.md
        (home / "APPEND_SYSTEM.md").write_text("custom append\n", encoding="utf-8")
        res_app = (
            await _request(
                reader,
                writer,
                "ref-app",
                "home_instruction_refresh",
                {"session_id": session_id},
            )
        )[-1]
        assert res_app["error"]["code"] == -32005
        assert res_app["error"]["data"] == _NOT_APPLICABLE
        assert _prompt_text(state.loop.context_assembler.system_prompt) == before_prompt
        assert state.home_instruction_revision == before_rev
        assert (await asyncio.to_thread(manager.read_metadata, session_id)).system_prompt == before_meta.system_prompt
        (home / "APPEND_SYSTEM.md").unlink()

        # Test current persisted custom, legacy None, and conservative (None + non-empty prompt):
        # Must fail BEFORE reading/seeding AGENTS.md (remove AGENTS.md and confirm it is NOT seeded!)
        for label, persisted_recipe in (("custom", "custom"), ("legacy_none", None)):
            def _set_recipe(meta, target_recipe=persisted_recipe):
                meta.prompt_recipe = target_recipe
                if target_recipe is None:
                    meta.prompt_components = {}
                return meta

            await asyncio.to_thread(
                manager._mutate,
                session_id,
                _set_recipe,
                execution_lease=state.opened.store.execution_lease,
            )
            if (home / "AGENTS.md").exists():
                (home / "AGENTS.md").unlink()
            res = (
                await _request(
                    reader,
                    writer,
                    f"ref-{label}",
                    "home_instruction_refresh",
                    {"session_id": session_id},
                )
            )[-1]
            assert res["error"]["code"] == -32005
            assert res["error"]["data"] == _NOT_APPLICABLE
            assert not (home / "AGENTS.md").exists(), f"{label} must not seed AGENTS.md"
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_idle_ordering_send_wins_refresh_wins_and_admitted_wake(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = _make_home(tmp_path)
    v1 = "order-v1 instructions\n"
    v2 = "order-v2 instructions\n"
    (home / "AGENTS.md").write_text(v1, encoding="utf-8")

    backend = _GatedBackend()
    server = _server(home, backend_factory=lambda provider, model, home: (backend, model or "offline"))
    reader, writer = await _connect(server)
    try:
        await _hello(reader, writer)
        created = (await _request(reader, writer, "new", "new_session", {"provider": "codex"}))[-1]
        session_id = created["result"]["session"]["session_id"]
        control = server.controllers.attached().control

        # 1. Send wins -> refresh immediately returns home_instruction_refresh_busy without interrupting turn
        await send(reader, writer, "send-1", "send", {"text": "hello"})
        reply = None
        while reply is None:
            frame = await await_or_fail(_read(reader), what="send-1 reply")
            if frame.get("id") == "send-1":
                reply = frame
        assert reply["result"]["accepted"] is True
        await await_or_fail(backend.started.wait(), what="turn started")

        (home / "AGENTS.md").write_text(v2, encoding="utf-8")
        await send(reader, writer, "ref-busy", "home_instruction_refresh", {"session_id": session_id})
        busy_reply = None
        while busy_reply is None:
            frame = await await_or_fail(_read(reader), what="refresh busy reply")
            if frame.get("id") == "ref-busy":
                busy_reply = frame
        assert busy_reply["error"]["code"] == -32004
        assert busy_reply["error"]["data"] == _BUSY

        # Running turn completes cleanly with v1
        backend.release.set()
        while True:
            frame = await await_or_fail(_read(reader), what="turn-1 end")
            if frame.get("params", {}).get("event") == "agent_end":
                break
        assert v1.strip() in backend.system_prompts[0]
        assert v2.strip() not in backend.system_prompts[0]
        # Wait briefly for turn handoff task to settle
        if control._turn_handoff_task is not None:
            await await_or_fail(control._turn_handoff_task, what="turn-1 handoff")

        # 2. Admitted wake -> refresh returns home_instruction_refresh_busy
        wake_done = asyncio.Event()

        async def fake_wake():
            await await_or_fail(wake_done.wait(), what="fake wake release")

        fake_task = asyncio.create_task(fake_wake())
        control._turn_task = control._notification_task = fake_task
        control._wake_admitted = True
        try:
            wake_busy = (
                await _request(
                    reader,
                    writer,
                    "ref-wake-busy",
                    "home_instruction_refresh",
                    {"session_id": session_id},
                )
            )[-1]
            assert wake_busy["error"]["code"] == -32004
            assert wake_busy["error"]["data"] == _BUSY
        finally:
            control._wake_admitted = False
            control._turn_task = control._notification_task = None
            wake_done.set()
            await await_or_fail(fake_task, what="fake wake cleanup")

        # 3. Refresh wins -> concurrent send waits on _turn_guard and observes v2!
        backend.started.clear()
        backend.release.set()
        entered = threading.Event()
        release_refresh = threading.Event()
        manager = server.controllers.attached().runtime.manager
        real_replace_prompt = manager.replace_prompt_composition

        def slow_replace(metadata, store, compose):
            entered.set()
            assert release_refresh.wait(hang_guard()), "refresh replace hook timed out"
            return real_replace_prompt(metadata, store, compose)

        monkeypatch.setattr(manager, "replace_prompt_composition", slow_replace)
        refresh_task = asyncio.create_task(
            server.controllers.attached().runtime.refresh_home_instruction(control)
        )
        assert await await_or_fail(
            asyncio.to_thread(entered.wait, hang_guard()),
            what="refresh entered replace_prompt_composition",
        )
        assert control.deliveries._turn_guard.locked()
        assert control._state_changes > 0

        # Launch send while refresh holds the guards; send must wait until refresh installs v2
        send_task = asyncio.create_task(
            control.deliveries._guarded(
                control.deliveries._send, {"text": "after-refresh"}, frozenset()
            )
        )
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert not send_task.done(), "send must wait for in-progress refresh"

        release_refresh.set()
        outcome = await await_or_fail(refresh_task, what="refresh completed")
        assert outcome.status == "committed" and outcome.active_revision == _sha(v2)

        send_result = await await_or_fail(send_task, what="send after refresh")
        assert send_result["accepted"] is True
        await await_or_fail(backend.started.wait(), what="turn-2 started")
        assert v2.strip() in backend.system_prompts[-1]
        if control._turn_task is not None:
            await await_or_fail(control._turn_task, what="turn-2 finished")
    finally:
        backend.release.set()
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_cancellation_immediately_before_and_after_write_unlocked_and_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = _make_home(tmp_path)
    v1 = "cancel-v1\n"
    v2 = "cancel-v2\n"
    v3 = "cancel-v3\n"
    v4 = "cancel-v4\n"
    v5 = "cancel-v5\n"
    (home / "AGENTS.md").write_text(v1, encoding="utf-8")

    server = _server(home)
    reader, writer = await _connect(server)
    try:
        await _hello(reader, writer)
        created = (await _request(reader, writer, "new", "new_session", {"provider": "codex"}))[-1]
        session_id = created["result"]["session"]["session_id"]
        record = server.controllers.attached()
        runtime = record.runtime
        control = record.control
        state = runtime.state
        assert state is not None
        manager = runtime.manager
        real_write_unlocked = manager._write_unlocked

        # --- Case A: Cancel immediately BEFORE _write_unlocked ---
        (home / "AGENTS.md").write_text(v2, encoding="utf-8")
        entered_before = threading.Event()
        release_before = threading.Event()

        def hook_before(metadata, *, directory_fd: int) -> None:
            entered_before.set()
            assert release_before.wait(hang_guard()), "before-write hook timed out"
            real_write_unlocked(metadata, directory_fd=directory_fd)

        with monkeypatch.context() as mp:
            # test-contract: durability pause immediately before atomic metadata write to observe cancellation drain
            mp.setattr(manager, "_write_unlocked", hook_before)
            task_a = asyncio.create_task(runtime.refresh_home_instruction(control))
            assert await await_or_fail(
                asyncio.to_thread(entered_before.wait, hang_guard()),
                what="reached before _write_unlocked",
            )
            assert control.deliveries._turn_guard.locked()
            assert state.loop._live_config_lock.locked()
            task_a.cancel()
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            # Guards MUST remain held while worker is draining!
            assert not task_a.done()
            assert control.deliveries._turn_guard.locked()
            assert state.loop._live_config_lock.locked()
            release_before.set()
            with pytest.raises(asyncio.CancelledError):
                await await_or_fail(task_a, what="task_a cancel after drain")
        assert not control.deliveries._turn_guard.locked()
        assert not state.loop._live_config_lock.locked()
        assert v2.strip() in (await asyncio.to_thread(manager.read_metadata, session_id)).system_prompt
        assert v2.strip() in _prompt_text(state.loop.context_assembler.system_prompt)
        assert state.home_instruction_revision == _sha(v2)
        # Confirm config_changed event was published for v2
        await send(reader, writer, "probe-a", "home_instruction_read", {})
        events_a = []
        while (frame := await await_or_fail(_read(reader), what="probe-a")).get("id") != "probe-a":
            if frame.get("params", {}).get("event") == "config_changed":
                events_a.append(frame["params"]["data"])
        assert events_a and events_a[-1]["changes"]["home_instruction"]["active_revision"] == _sha(v2)

        # --- Case B: Cancel immediately AFTER _write_unlocked ---
        (home / "AGENTS.md").write_text(v3, encoding="utf-8")
        entered_after = threading.Event()
        release_after = threading.Event()

        def hook_after(metadata, *, directory_fd: int) -> None:
            real_write_unlocked(metadata, directory_fd=directory_fd)
            entered_after.set()
            assert release_after.wait(hang_guard()), "after-write hook timed out"

        with monkeypatch.context() as mp:
            # test-contract: durability pause immediately after atomic metadata write to observe cancellation drain
            mp.setattr(manager, "_write_unlocked", hook_after)
            task_b = asyncio.create_task(runtime.refresh_home_instruction(control))
            assert await await_or_fail(
                asyncio.to_thread(entered_after.wait, hang_guard()),
                what="reached after _write_unlocked",
            )
            task_b.cancel()
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            assert not task_b.done()
            assert control.deliveries._turn_guard.locked()
            assert state.loop._live_config_lock.locked()
            release_after.set()
            with pytest.raises(asyncio.CancelledError):
                await await_or_fail(task_b, what="task_b cancel after drain")
        assert v3.strip() in (await asyncio.to_thread(manager.read_metadata, session_id)).system_prompt
        assert v3.strip() in _prompt_text(state.loop.context_assembler.system_prompt)
        assert state.home_instruction_revision == _sha(v3)

        # --- Case C: Failure BEFORE publication -> not_committed, no install/event/revision update ---
        (home / "AGENTS.md").write_text(v4, encoding="utf-8")

        def fail_before(metadata, *, directory_fd: int) -> None:
            raise OSError("disk full before write")

        with monkeypatch.context() as mp:
            # test-contract: durability inject failure before durable metadata publication
            mp.setattr(manager, "_write_unlocked", fail_before)
            failed_reply = (
                await _request(
                    reader,
                    writer,
                    "fail-pre",
                    "home_instruction_refresh",
                    {"session_id": session_id},
                )
            )[-1]
        assert failed_reply["error"] == {
            "code": -32000,
            "message": "unexpected server or storage failure",
        }
        assert v3.strip() in (await asyncio.to_thread(manager.read_metadata, session_id)).system_prompt
        assert v3.strip() in _prompt_text(state.loop.context_assembler.system_prompt)
        assert v4.strip() not in _prompt_text(state.loop.context_assembler.system_prompt)
        assert state.home_instruction_revision == _sha(v3)

        # --- Case D: Error AFTER durable publication -> recovery reread proves committed ---
        (home / "AGENTS.md").write_text(v5, encoding="utf-8")

        def write_then_fail(metadata, *, directory_fd: int) -> None:
            real_write_unlocked(metadata, directory_fd=directory_fd)
            raise OSError("post-publish fsync error")

        with monkeypatch.context() as mp:
            # test-contract: durability inject error after durable metadata publication to test recovery reread
            mp.setattr(manager, "_write_unlocked", write_then_fail)
            recovered_reply = (
                await _request(
                    reader,
                    writer,
                    "recover-post",
                    "home_instruction_refresh",
                    {"session_id": session_id},
                )
            )[-1]
        assert recovered_reply["result"] == {"active_revision": _sha(v5)}
        assert v5.strip() in (await asyncio.to_thread(manager.read_metadata, session_id)).system_prompt
        assert v5.strip() in _prompt_text(state.loop.context_assembler.system_prompt)
        assert state.home_instruction_revision == _sha(v5)

        # --- Case E: Post-publication bookkeeping exception (_copy_metadata) still commits live ---
        v6 = "cancel-v6\n"
        (home / "AGENTS.md").write_text(v6, encoding="utf-8")

        def fail_copy(_target, _source) -> None:
            raise RuntimeError("bookkeeping failure after write")

        with monkeypatch.context() as mp:
            # test-contract: durability inject post-publication metadata copy failure after durable write
            mp.setattr(manager, "_copy_metadata", fail_copy)
            bookkeeping_reply = (
                await _request(
                    reader,
                    writer,
                    "recover-bookkeeping",
                    "home_instruction_refresh",
                    {"session_id": session_id},
                )
            )[-1]
        assert bookkeeping_reply["result"] == {"active_revision": _sha(v6)}
        assert v6.strip() in (await asyncio.to_thread(manager.read_metadata, session_id)).system_prompt
        assert v6.strip() in _prompt_text(state.loop.context_assembler.system_prompt)
        assert state.home_instruction_revision == _sha(v6)
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_plan_mode_refresh_preserves_wrapper_prior_prompt_and_exit_and_no_new_meta_key(
    tmp_path: Path,
) -> None:
    home = _make_home(tmp_path)
    v1 = "plan-v1 instructions\n"
    v2 = "plan-v2 instructions\n"
    (home / "AGENTS.md").write_text(v1, encoding="utf-8")

    server = _server(home)
    reader, writer = await _connect(server)
    try:
        await _hello(reader, writer)
        created = (await _request(reader, writer, "new", "new_session", {"provider": "codex"}))[-1]
        session_id = created["result"]["session"]["session_id"]
        state = server.controllers.attached().runtime.state
        assert state is not None
        loop = state.loop

        meta_path = home / "sessions" / session_id / "meta.json"
        keys_before = set(json.loads(meta_path.read_text(encoding="utf-8")).keys())

        # Enter plan mode
        pending = loop.set_plan_mode(True)
        if pending is not None:
            await await_or_fail(pending, what="persist plan mode on")
        assert loop.plan_mode is True

        # Write v2 and refresh while in plan mode
        wrote = (
            await _request(
                reader,
                writer,
                "write-v2",
                "home_instruction_write",
                {"revision": _sha(v1), "mutation": {"document": v2}},
            )
        )[-1]
        assert wrote["result"]["revision"] == _sha(v2)

        refreshed = (
            await _request(
                reader,
                writer,
                "ref-plan",
                "home_instruction_refresh",
                {"session_id": session_id},
            )
        )[-1]
        assert refreshed["result"] == {"active_revision": _sha(v2)}

        # Persisted system_prompt is the UNWRAPPED candidate base, with NO new metadata keys
        raw_meta_after = json.loads(meta_path.read_text(encoding="utf-8"))
        assert set(raw_meta_after.keys()) == keys_before
        assert "home_instruction_revision" not in raw_meta_after
        persisted_base = raw_meta_after["system_prompt"]
        assert v2.strip() in persisted_base

        # In memory: plan mode still enabled, prior prompt is exact base, displayed is wrapped
        assert loop.plan_mode is True
        assert loop._plan_mode_prior_prompt is not None
        assert _prompt_text(loop._plan_mode_prior_prompt.system_prompt) == persisted_base
        expected_wrapped = plan_mode_prompt(loop._plan_mode_prior_prompt.system_prompt)
        assert loop._runtime_prompt.system_prompt == expected_wrapped
        assert loop.context_assembler.system_prompt == expected_wrapped
        assert _prompt_text(expected_wrapped) != persisted_base
        assert loop._runtime_prompt.prompt_components == raw_meta_after["prompt_components"]
        assert state.home_instruction_revision == _sha(v2)

        # Exit plan mode: exact unwrapped base becomes displayed, active_revision unchanged
        pending_off = loop.set_plan_mode(False)
        if pending_off is not None:
            await await_or_fail(pending_off, what="persist plan mode off")
        assert loop.plan_mode is False
        assert loop._plan_mode_prior_prompt is None
        assert _prompt_text(loop._runtime_prompt.system_prompt) == persisted_base
        assert _prompt_text(loop.context_assembler.system_prompt) == persisted_base
        assert state.home_instruction_revision == _sha(v2)
    finally:
        await close_serve(server, writer)

    # After server closes, verify ordinary resume reconstructs cleanly (off-loop)
    def verify_resume() -> None:
        manager = SessionManager(home)
        opened = manager.open(session_id)
        try:
            resumed = resume_prompt(
                opened.metadata,
                manager=manager,
                store=opened.store,
                home=home,
                repo_root=Path(opened.metadata.cwd),
                inbox_enabled=False,
                registry=ProjectRegistryState(None),
            )
            assert v2.strip() in resumed.context.system_prompt
            assert resumed.context.prompt_recipe == "default"
            assert resumed.context.home_instruction_revision == _sha(v2)
        finally:
            opened.store.close()

    await asyncio.to_thread(verify_resume)


@pytest.mark.asyncio
async def test_surfaces_negotiation_event_projection_frame_codec_and_tui_render(
    tmp_path: Path,
) -> None:
    home = _make_home(tmp_path)
    v1 = "surface-v1\n"
    v2 = "surface-v2\n"
    (home / "AGENTS.md").write_text(v1, encoding="utf-8")

    server = _server(home)
    ctrl_r, ctrl_w = await _connect(server)
    obs_new_w = obs_old_w = None
    try:
        obs_new_r, obs_new_w = await await_or_fail(
            asyncio.open_unix_connection(str(server.socket_path)), what="connect obs_new"
        )
        obs_old_r, obs_old_w = await await_or_fail(
            asyncio.open_unix_connection(str(server.socket_path)), what="connect obs_old"
        )
        await _hello(ctrl_r, ctrl_w, features=_FEATURES)
        await _hello(
            obs_new_r,
            obs_new_w,
            role="observer",
            features=[*_FEATURES, "session_replay_seq"],
        )
        await _hello(
            obs_old_r,
            obs_old_w,
            role="observer",
            features=["serve_observers", "session_replay_seq", "live_config_changed"],
        )

        created = (await _request(ctrl_r, ctrl_w, "new", "new_session", {"provider": "codex"}))[-1]
        session_id = created["result"]["session"]["session_id"]

        # Subscribe both observers to the session so they receive live session events
        await _request(
            obs_new_r, obs_new_w, "sub-new", "session_history_and_subscribe", {"session_id": session_id}
        )
        await _request(
            obs_old_r, obs_old_w, "sub-old", "session_history_and_subscribe", {"session_id": session_id}
        )

        # Read shows active_revision on both controller and observer
        read_v1 = (await _request(ctrl_r, ctrl_w, "r1", "home_instruction_read", {}))[-1]["result"]
        assert read_v1 == {
            "revision": _sha(v1),
            "document": v1,
            "redacted": False,
            "active_revision": _sha(v1),
        }

        # A skill added while the session runs is applied by the home refresh and reported
        skill = home / "skills" / "fresh.md"
        skill.parent.mkdir(parents=True, exist_ok=True)
        skill.write_text("---\nname: fresh\ndescription: fresh skill\n---\nbody\n", encoding="utf-8")

        # Write v2 and refresh
        await _request(
            ctrl_r,
            ctrl_w,
            "w2",
            "home_instruction_write",
            {"revision": _sha(v1), "mutation": {"document": v2}},
        )
        refreshed = (
            await _request(
                ctrl_r,
                ctrl_w,
                "ref2",
                "home_instruction_refresh",
                {"session_id": session_id},
            )
        )[-1]
        assert refreshed["result"] == {"active_revision": _sha(v2)}

        async def next_config_changed(reader, writer, probe_id: str) -> dict[str, Any]:
            await send(reader, writer, probe_id, "status", {})
            found = None
            while True:
                frame = await await_or_fail(_read(reader), what=f"read {probe_id}")
                if frame.get("params", {}).get("event") == "config_changed":
                    found = frame
                if frame.get("id") == probe_id:
                    assert found is not None, f"{probe_id} did not receive config_changed"
                    return found

        ctrl_event = await next_config_changed(ctrl_r, ctrl_w, "probe-ctrl")
        obs_new_event = await next_config_changed(obs_new_r, obs_new_w, "probe-obs-new")
        obs_old_event = await next_config_changed(obs_old_r, obs_old_w, "probe-obs-old")

        # Validate every wire frame against docs/serve-protocol.schema.json
        for frame in (ctrl_event, obs_new_event, obs_old_event):
            validate_frame(frame)

        # Negotiated clients receive bounded changes.home_instruction
        expected_data = {
            "changes": {
                "skills": {
                    "added_count": 1, "added": ["fresh"],
                    "removed_count": 0, "removed": [],
                    "updated_count": 0, "updated": [],
                },
                "agents": {
                    "added_count": 0, "added": [],
                    "removed_count": 0, "removed": [],
                    "updated_count": 0, "updated": [],
                },
                "home_instruction": {"active_revision": _sha(v2)},
            },
            "diagnostics": [],
            "message": "home instructions refreshed · skills changed: added fresh",
        }
        assert ctrl_event["params"]["data"] == expected_data
        assert obs_new_event["params"]["data"] == expected_data

        # Non-negotiated client (live_config_changed only) has home_instruction stripped
        assert "home_instruction" not in obs_old_event["params"]["data"]["changes"]
        assert set(obs_old_event["params"]["data"]["changes"].keys()) == {"skills", "agents"}
        assert obs_old_event["params"]["data"]["message"] == expected_data["message"]

        # FrameCodec round-trip produces valid bounded notification frame
        encoded = FrameCodec().notification(
            EventDescriptor.CONFIG_CHANGED, session_id, data=ctrl_event["params"]["data"]
        )
        assert encoded is not None
        validate_frame(json.loads(encoded))

        # Real TUI render path renders the exact event payload
        rendered = render_event(
            StreamEvent(StreamEventType.CONFIG_CHANGED, data=ctrl_event["params"]["data"])
        )
        assert isinstance(rendered, Text)
        assert rendered.plain == "home instructions refreshed · skills changed: added fresh"

        # Secret-bearing AGENTS.md: refresh succeeds with active_revision while read stays redacted and event leaks nothing
        secret_token = "sk_refresh_secret_value_54321"
        secret_doc = f"# Secret Home\nToken: {secret_token}\n"
        wrote_secret = (
            await _request(
                ctrl_r,
                ctrl_w,
                "w-sec",
                "home_instruction_write",
                {"revision": _sha(v2), "mutation": {"document": secret_doc}},
            )
        )[-1]
        assert wrote_secret["result"] == {"revision": _sha(secret_doc), "redacted": True}
        assert secret_token not in json.dumps(wrote_secret)

        ref_secret = (
            await _request(
                ctrl_r,
                ctrl_w,
                "ref-sec",
                "home_instruction_refresh",
                {"session_id": session_id},
            )
        )[-1]
        assert ref_secret["result"] == {"active_revision": _sha(secret_doc)}
        assert secret_token not in json.dumps(ref_secret)
        sec_event = await next_config_changed(ctrl_r, ctrl_w, "probe-sec")
        assert secret_token not in json.dumps(sec_event)
        assert sec_event["params"]["data"]["changes"]["home_instruction"] == {
            "active_revision": _sha(secret_doc)
        }
        sec_read = (
            await _request(ctrl_r, ctrl_w, "r-sec", "home_instruction_read", {})
        )[-1]["result"]
        assert sec_read == {
            "revision": _sha(secret_doc),
            "redacted": True,
            "active_revision": _sha(secret_doc),
        }
        assert "document" not in sec_read
        assert secret_token not in json.dumps(sec_read)
        state = server.controllers.attached().runtime.state
        assert state is not None
        assert secret_token in _prompt_text(state.loop.context_assembler.system_prompt)
    finally:
        writers = [w for w in (ctrl_w, obs_new_w, obs_old_w) if w is not None]
        await close_serve(server, *writers)


@pytest.mark.asyncio
async def test_scheduled_wake_waits_for_in_progress_refresh_and_chained_turn_handoff_is_busy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = _make_home(tmp_path)
    v1 = "wake-v1\n"
    v2 = "wake-v2\n"
    (home / "AGENTS.md").write_text(v1, encoding="utf-8")

    server = _server(home)
    reader, writer = await _connect(server)
    try:
        await _hello(reader, writer)
        created = (await _request(reader, writer, "new", "new_session", {"provider": "codex"}))[-1]
        session_id = created["result"]["session"]["session_id"]
        record = server.controllers.attached()
        control = record.control
        runtime = record.runtime

        # 1. Active turn handoff task (chained steer decision in progress) -> busy
        handoff_gate = asyncio.Event()

        async def pending_handoff():
            await await_or_fail(handoff_gate.wait(), what="handoff gate release")

        handoff_task = asyncio.create_task(pending_handoff())
        control._turn_handoff_task = handoff_task
        control._turn_end_published = True
        try:
            busy_handoff = (
                await _request(
                    reader,
                    writer,
                    "ref-handoff",
                    "home_instruction_refresh",
                    {"session_id": session_id},
                )
            )[-1]
            assert busy_handoff["error"]["code"] == -32004
            assert busy_handoff["error"]["data"] == _BUSY
        finally:
            handoff_gate.set()
            await await_or_fail(handoff_task, what="handoff task cleanup")
            control._turn_handoff_task = None

        # 2. Scheduled wake waiting on _no_state_change cannot cross an in-progress refresh
        (home / "AGENTS.md").write_text(v2, encoding="utf-8")
        entered = threading.Event()
        release = threading.Event()
        real_replace_prompt = runtime.manager.replace_prompt_composition

        def slow_replace(metadata, store, compose):
            entered.set()
            assert release.wait(hang_guard()), "wake-ordering replace hook timed out"
            return real_replace_prompt(metadata, store, compose)

        monkeypatch.setattr(runtime.manager, "replace_prompt_composition", slow_replace)
        refresh_task = asyncio.create_task(runtime.refresh_home_instruction(control))
        assert await await_or_fail(
            asyncio.to_thread(entered.wait, hang_guard()),
            what="refresh entered replace_prompt_composition",
        )

        wake_observed_prompt: list[str] = []
        wake_waiting = asyncio.Event()

        async def waiting_wake() -> None:
            while control._state_changes:
                wake_waiting.set()
                await await_or_fail(
                    control._no_state_change.wait(), what="state change cleared"
                )
            assert runtime.state is not None
            wake_observed_prompt.append(_prompt_text(runtime.state.loop.context_assembler.system_prompt))

        wake_task = asyncio.create_task(waiting_wake())
        await await_or_fail(wake_waiting.wait(), what="wake waiting for refresh")
        await asyncio.sleep(0)
        assert not wake_task.done(), "wake must wait until refresh finishes installing"

        release.set()
        outcome = await await_or_fail(refresh_task, what="refresh completed")
        assert outcome.status == "committed" and outcome.active_revision == _sha(v2)
        await await_or_fail(wake_task, what="wake resumed after refresh")
        assert wake_observed_prompt and v2.strip() in wake_observed_prompt[0]
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_multi_controller_cannot_refresh_another_controllers_resident_session(
    tmp_path: Path,
) -> None:
    home = _make_home(tmp_path)
    (home / "AGENTS.md").write_text("multi-v1\n", encoding="utf-8")
    multi_features = ["multi_controller", "live_config_changed", "home_instruction_v1"]

    server = _server(home)
    c1_r, c1_w = await _connect(server)
    c2_w = None
    try:
        c2_r, c2_w = await await_or_fail(
            asyncio.open_unix_connection(str(server.socket_path)), what="connect controller 2"
        )
        await _hello(c1_r, c1_w, features=multi_features)
        await _hello(c2_r, c2_w, features=multi_features)
        s1 = (await _request(c1_r, c1_w, "new-1", "new_session", {"provider": "codex"}))[-1][
            "result"
        ]["session"]["session_id"]

        # Sessionless controller 2 cannot refresh controller 1's session
        no_sess = (
            await _request(c2_r, c2_w, "ref-c2-empty", "home_instruction_refresh", {"session_id": s1})
        )[-1]
        assert no_sess["error"]["code"] == -32003
        assert no_sess["error"]["data"]["code"] == "no_active_session"

        # Controller 2 with its own session still cannot refresh controller 1's session
        await _request(c2_r, c2_w, "new-2", "new_session", {"provider": "codex"})
        mismatch = (
            await _request(c2_r, c2_w, "ref-c2-other", "home_instruction_refresh", {"session_id": s1})
        )[-1]
        assert mismatch["error"]["code"] == -32003
        assert mismatch["error"]["data"]["code"] == "session_mismatch"
    finally:
        writers = [w for w in (c1_w, c2_w) if w is not None]
        await close_serve(server, *writers)


_SECRET_DETECTED_ERROR = {
    "code": -32602,
    "message": "document looks like it contains a secret",
    "data": {"code": "secret_detected"},
}
_INVALID_PARAMS_ERROR = {
    "code": -32602,
    "message": "invalid params",
    "data": {"code": "invalid_params"},
}


@pytest.mark.platform
@pytest.mark.asyncio
async def test_home_instruction_write_refuse_secrets_blocks_without_owner_entry_or_mutation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    home = _make_home(tmp_path)
    server = _server(home)
    reader, writer = await _connect(server)
    try:
        hello = await _hello(reader, writer, features=[*_FEATURES, "refuse_secrets_v1"])
        assert "refuse_secrets_v1" in hello["result"]["capabilities"]["features"]

        token = "sk_home_refuse_secret_98765"
        marker = "never-echo-home-instruction"
        secret_doc = f"# Instructions\n{marker} {token}\n"

        def fail_owner(*args, **kwargs):
            raise AssertionError("home_instruction.write must not be entered on secret refusal")

        monkeypatch.setattr(home_instruction, "write", fail_owner)

        # Absent target: no AGENTS.md, lock, or temp file created
        before_absent = sorted(path.name for path in home.iterdir())
        assert not (home / "AGENTS.md").exists()
        assert not (home / ".home-instruction.lock").exists()
        reply = (await _request(reader, writer, "absent-refuse", "home_instruction_write", {
            "refuse_secrets": True,
            "mutation": {"document": secret_doc},
        }))[-1]
        validate_frame(reply)
        assert reply["error"] == _SECRET_DETECTED_ERROR
        serialized = json.dumps(reply)
        assert token not in serialized
        assert marker not in serialized
        assert secret_doc not in serialized
        assert not (home / "AGENTS.md").exists()
        assert not (home / ".home-instruction.lock").exists()
        assert sorted(path.name for path in home.iterdir()) == before_absent

        # Existing target CAS update (both matching and stale revision): bytes/revision/mode unchanged, no lock/temp
        agents_path = home / "AGENTS.md"
        existing = "existing home instructions\n"
        agents_path.write_text(existing, encoding="utf-8")
        os.chmod(agents_path, 0o644)
        expected_mode = stat.S_IMODE(agents_path.stat().st_mode)
        before_existing = sorted(path.name for path in home.iterdir())

        for label, revision in (("match", _sha(existing)), ("stale", "0" * 64)):
            reply = (await _request(reader, writer, f"cas-{label}", "home_instruction_write", {
                "revision": revision,
                "refuse_secrets": True,
                "mutation": {"document": secret_doc},
            }))[-1]
            validate_frame(reply)
            assert reply["error"] == _SECRET_DETECTED_ERROR
            serialized = json.dumps(reply)
            assert token not in serialized
            assert marker not in serialized
            assert secret_doc not in serialized
            assert agents_path.read_text(encoding="utf-8") == existing
            assert _sha(agents_path.read_text(encoding="utf-8")) == _sha(existing)
            assert stat.S_IMODE(agents_path.stat().st_mode) == expected_mode
            assert sorted(path.name for path in home.iterdir()) == before_existing
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("negotiated", "value"),
    [
        (True, False),
        (True, 1),
        (True, "true"),
        (True, None),
        (False, True),
    ],
)
async def test_home_instruction_write_refuse_secrets_malformed_and_unnegotiated(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    negotiated: bool,
    value: object,
) -> None:
    def fail_detector(_text: str) -> bool:
        raise AssertionError("contains_secret must not run for malformed or unnegotiated refuse_secrets")

    def fail_owner(*args, **kwargs):
        raise AssertionError("home_instruction.write must not run for malformed or unnegotiated refuse_secrets")

    monkeypatch.setattr(memory_safety, "contains_secret", fail_detector)
    monkeypatch.setattr(home_instruction, "write", fail_owner)

    home = _make_home(tmp_path)
    features = [*_FEATURES, "refuse_secrets_v1"] if negotiated else list(_FEATURES)
    server = _server(home)
    reader, writer = await _connect(server)
    try:
        await _hello(reader, writer, features=features)
        before = sorted(path.name for path in home.iterdir())
        reply = (await _request(reader, writer, "bad-refuse", "home_instruction_write", {
            "refuse_secrets": value,
            "mutation": {"document": "API key: sk_home_malformed_secret_98765\n"},
        }))[-1]
        validate_frame(reply)
        assert reply["error"] == _INVALID_PARAMS_ERROR
        assert not (home / "AGENTS.md").exists()
        assert not (home / ".home-instruction.lock").exists()
        assert sorted(path.name for path in home.iterdir()) == before
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_home_instruction_write_refuse_secrets_omission_safe_enabled_and_validation_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    home = _make_home(tmp_path)
    server = _server(home)
    reader, writer = await _connect(server)
    try:
        await _hello(reader, writer, features=[*_FEATURES, "refuse_secrets_v1"])
        token = "sk_home_legacy_secret_98765"
        secret_doc = f"# Instructions\nAPI key: {token}\n"

        def fail_detector(_text: str) -> bool:
            raise AssertionError("contains_secret must not run when refuse_secrets is omitted or request is invalid")

        # 1. Omitted field retains exact legacy path (stores secret fixture, returns redacted: True, no refusal detector)
        with monkeypatch.context() as mp:
            mp.setattr(memory_safety, "contains_secret", fail_detector)
            omitted_params = {"mutation": {"document": secret_doc}}
            omitted_reply = (await _request(
                reader, writer, "omit-secret", "home_instruction_write", omitted_params,
            ))[-1]
            validate_reply("home_instruction_write", omitted_params, omitted_reply)
            assert omitted_reply["result"] == {"revision": _sha(secret_doc), "redacted": True}
            assert token not in json.dumps(omitted_reply)
            assert (home / "AGENTS.md").read_text(encoding="utf-8") == secret_doc

        # 2. Safe enabled write produces identical success bytes as omission
        safe_doc = "# Instructions\nBe concise and helpful.\n"
        omit_safe_params = {
            "revision": _sha(secret_doc),
            "mutation": {"document": safe_doc},
        }
        omit_safe_reply = (await _request(
            reader, writer, "safe-omit", "home_instruction_write", omit_safe_params,
        ))[-1]
        validate_reply("home_instruction_write", omit_safe_params, omit_safe_reply)

        enabled_safe_params = {
            "revision": omit_safe_reply["result"]["revision"],
            "refuse_secrets": True,
            "mutation": {"document": safe_doc},
        }
        enabled_safe_reply = (await _request(
            reader, writer, "safe-enabled", "home_instruction_write", enabled_safe_params,
        ))[-1]
        validate_reply("home_instruction_write", enabled_safe_params, enabled_safe_reply)
        assert json.dumps(enabled_safe_reply["result"], sort_keys=True) == json.dumps(
            omit_safe_reply["result"], sort_keys=True,
        )
        assert (home / "AGENTS.md").read_text(encoding="utf-8") == safe_doc

        # 3. Structurally invalid enabled requests fail existing pure validation before detection or owner entry
        def fail_owner(*args, **kwargs):
            raise AssertionError("home_instruction.write must not run on invalid params")

        with monkeypatch.context() as mp:
            mp.setattr(memory_safety, "contains_secret", fail_detector)
            mp.setattr(home_instruction, "write", fail_owner)

            masked = (await _request(reader, writer, "bad-mask", "home_instruction_write", {
                "refuse_secrets": True,
                "mutation": {"document": f"{secret_doc}\n{REDACTED_SECRET}\n"},
            }))[-1]
            assert _reason(masked) == "contains_redaction_marker"

            too_big = (await _request(reader, writer, "bad-size", "home_instruction_write", {
                "refuse_secrets": True,
                "mutation": {"document": f"{secret_doc}" + ("x" * (MAX_MEMORY_FILE_SIZE + 1))},
            }))[-1]
            assert _reason(too_big) == "document_too_large"

            bad_rev = (await _request(reader, writer, "bad-rev", "home_instruction_write", {
                "revision": "not-a-sha",
                "refuse_secrets": True,
                "mutation": {"document": secret_doc},
            }))[-1]
            assert bad_rev["error"] == _INVALID_PARAMS_ERROR

            bad_mut = (await _request(reader, writer, "bad-mut", "home_instruction_write", {
                "refuse_secrets": True,
                "mutation": {"document": 123},
            }))[-1]
            assert bad_mut["error"] == _INVALID_PARAMS_ERROR
    finally:
        await close_serve(server, writer)
