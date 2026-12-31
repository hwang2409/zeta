"""`/brief` through the real TUI and serve slash paths: snapshots only, no provider call."""

from __future__ import annotations

import asyncio
import json
import subprocess
from contextlib import ExitStack, aclosing, asynccontextmanager
from dataclasses import replace
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

import pytest
from rich.console import Console

from tests.support.completion import completion_control
from tests.support.fake_backend import FakeBackend
from tests.support.owned import await_or_fail, owned_app
from tests.support.serve_close import close_serve
from tests.support.server_backend import ServerFakeBackend
from tests.test_agent_status_handle_path import _completion
from tests.test_commands import _drain_submission_consumer
from tests.test_server import TIMEOUT, _ready_extensions, _request
from zeta.agent.conversation_channel import child_note_prefix
from zeta.attention_records import AttentionStore
from zeta.core.agent_progress import remove_live_agent_lifecycle
from zeta.core.session import SessionManager
from zeta.core.store import ConversationStore
from zeta.protocol.types import (
    Message,
    MessageRole,
    StreamEventType,
    ToolCall,
    ToolUseContent,
)
from zeta.providers.completion import owned_completion
from zeta.runtime.loop import AgentLoop
from zeta.server import ZetaServer
from zeta.skills import SkillCatalog
from zeta.storage_format import WRITER_EPOCH
from zeta.tui.app import TUIApp


def _child_store(
    parent_dir: Path, handle: str, index: int, finished: bool,
    *, result: str = "done\nsecond result line", keep: bool = False, state: str = "completed",
) -> ConversationStore | None:
    child = ConversationStore(parent_dir / "agents", session_id=handle.rsplit(":", 1)[1])
    try:
        child.mark_agent_parent(f"call-{handle}")
        child.start_agent_lifecycle(
            model="offline", handle=handle, started_at=f"2026-11-08T00:00:{index:02d}+00:00",
            depth=handle.count(":"), agent_type="general", description=handle,
        )
        if finished:
            child.finish_agent_lifecycle(
                state, final_result=result, turns_used=1,
                finished_at="2026-11-08T00:01:00+00:00",
            )
        else:
            child.agent_lifecycle_path.write_text(json.dumps(child.agent_lifecycle()), encoding="utf-8")
        remove_live_agent_lifecycle(child.agent_lifecycle_path)
    except BaseException:
        child.close()
        raise
    if keep:
        return child
    child.close()
    return None


def _register(store: ConversationStore, handle: str, index: int, **marker: object) -> None:
    """Write the parent's agent marker on the store's owner thread."""
    call = ToolCall(f"call-{handle}", "agent", {"prompt": handle})
    store.append_message(Message(MessageRole.ASSISTANT, [ToolUseContent(call)]))
    store.register_agent_child(
        call, child_session_path=str(store.session_dir / "agents" / handle.rsplit(":", 1)[1]),
        description=handle, background=True, child_instance_id=handle, **marker,
    )
    parent = handle.rpartition(":")[0]
    store.append_child_run_started(
        handle, parent if ":" in parent else None, "general", handle, f"2026-11-08T00:00:{index:02d}+00:00"
    )


def _idle(store: ConversationStore, handle: str, index: int, text: str) -> None:
    with store._append_lock():
        store._append_row_unlocked("notification", {
            "origin": "notification", "kind": "child_idle", "child_instance_id": handle,
            "child_session_path": str(store.session_dir / "agents" / str(index)),
            "description": handle, "status": "child_idle", "text": text,
        })


async def _seed_children(store: ConversationStore) -> tuple[str, str]:
    """One live child with a blocker note and one finished child with a report.

    Parent rows go through the store's owner thread; child stores open off the loop.
    """
    root = store.session_id
    live, done = f"{root}:1", f"{root}:2"
    for index, (handle, finished) in enumerate(((live, False), (done, True)), start=1):
        _register(store, handle, index)
        await asyncio.to_thread(_child_store, store.session_dir, handle, index, finished)
    _idle(store, live, 1, child_note_prefix(live, "blocker") + "needs a \x1b[2Jcredential\nsecond line")
    _completion(store, done, {"status": "done", "summary": "merged"})
    return live, done


def _seed_attention(store: ConversationStore, project_id: str | None) -> None:
    attention = AttentionStore(store.session_dir, writer_epoch=WRITER_EPOCH)
    for title, kind in (("pick one", "decision"), ("fyi a", "answer"), ("fyi b", "decided")):
        record = attention.request(
            session_id=store.session_id, project_id=project_id, entry_id=None,
            entry_seq=None, title=title, why=title, kind=kind,
        )
        if not record.requires_action:
            # Keep the FYIs open (historical records): new FYIs are auto-acknowledged.
            attention.replace(replace(record, status="open", resolved_at=None))


@pytest.mark.asyncio
async def test_tui_brief_shows_children_and_attention_without_a_provider_call(tmp_path: Path) -> None:
    home = tmp_path / "home"

    def seeded():
        opened = SessionManager(home).create(
            provider="codex", model="fake", cwd=tmp_path, project_id=None, auto_project=False,
        )
        _seed_attention(opened.store, None)
        return opened.store

    store = await asyncio.to_thread(seeded)
    live, done = await _seed_children(store)
    backend = FakeBackend([])
    output = StringIO()
    app = TUIApp(
        AgentLoop(backend, store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="fake",
        zeta_home=home,
        console=Console(file=output, force_terminal=False, width=400),
    )
    owner = app.loop._background_owner
    # test-contract: seam placeholder task models a live child watcher
    watcher = asyncio.create_task(asyncio.Event().wait())
    owner.register(live, watcher.cancel, watcher, parent_store=store)
    branch_before = store.active_branch_length()
    try:
        async with owned_app(app):
            app._input_loop_active = True
            await app._handle_prompt_value("/brief")
            await _drain_submission_consumer(app)
    finally:
        watcher.cancel()
        await await_or_fail(asyncio.gather(watcher, return_exceptions=True), what="placeholder watcher")
    text = output.getvalue()
    assert f"brief · session {store.session_id[:8]} · 2 children: 1 completed, 1 running" in text
    assert "attention · project queue: 1 need action · 2 FYI" in text
    live_row = next(line for line in text.splitlines() if line.strip().startswith(live))
    assert "running  progress" in live_row and "[general]" in live_row
    assert "update: reports a blocker (it keeps working): needs a  [2Jcredential" in text
    assert "second line" not in text and "\x1b" not in text
    assert f"{done}  completed/done  finished" in text
    assert "result: done" in text
    assert backend.calls == []
    assert store.active_branch_length() == branch_before


def _resume(cwd: Path, handle: str) -> dict[str, object]:
    from zeta.agent.presets import GENERAL_PRESET
    from zeta.agent.resume_descriptor import preset_snapshot

    return {
        "preset": preset_snapshot(GENERAL_PRESET), "requested_model": "offline", "model": "offline",
        "provider": "codex", "requested_max_turns": 4, "effective_max_turns": 4, "depth": 1,
        "cwd": str(cwd), "description": handle, "background": True, "follow_up": True,
        "explicit_finish": False, "account_pins": "selected", "selected_accounts": {},
    }


@pytest.mark.asyncio
async def test_tui_brief_in_a_nested_child_view_reads_that_child_not_a_same_numbered_one(
    tmp_path: Path,
) -> None:
    """root:1 and root:2:1 both have store id "1"; viewing root:2:1 must brief root:2:1."""
    home = tmp_path / "home"
    root = await asyncio.to_thread(
        lambda: SessionManager(home).create(
            provider="codex", model="fake", cwd=tmp_path, project_id=None, auto_project=False,
        ).store
    )
    await asyncio.to_thread(_seed_attention, root, None)
    rid = root.session_id
    stores: list[ConversationStore] = []
    try:
        _register(root, f"{rid}:1", 1)
        _register(root, f"{rid}:2", 2)
        first = await asyncio.to_thread(_child_store, root.session_dir, f"{rid}:1", 1, False, keep=True)
        second = await asyncio.to_thread(_child_store, root.session_dir, f"{rid}:2", 2, False, keep=True)
        stores += [first, second]
        _register(second, f"{rid}:2:1", 3)
        nested = await asyncio.to_thread(_child_store, second.session_dir, f"{rid}:2:1", 3, False, keep=True)
        stores.append(nested)
        _register(first, f"{rid}:1:1", 4)
        await asyncio.to_thread(_child_store, first.session_dir, f"{rid}:1:1", 4, True, result="wrong subtree")
        _register(nested, f"{rid}:2:1:1", 5)
        await asyncio.to_thread(_child_store, nested.session_dir, f"{rid}:2:1:1", 5, True, result="nested grandchild")
        backend = FakeBackend([])
        output = StringIO()
        app = TUIApp(
            AgentLoop(backend, root, skill_catalog=SkillCatalog.empty()),
            provider="codex", model="fake", zeta_home=home,
            console=Console(file=output, force_terminal=False, width=400),
        )
        owner = app.loop._background_owner
        # Later attach wins a store-id keyed slot: attach the nested child first.
        loops = [SimpleNamespace(store=nested, agent_instance_id=f"{rid}:2:1"),
                 SimpleNamespace(store=first, agent_instance_id=f"{rid}:1")]
        for loop in loops:
            owner.attach_loop(loop)
        try:
            async with owned_app(app):
                app._input_loop_active = True
                app._agent_navigation.current_path = nested.session_dir
                await app._handle_prompt_value("/brief")
                await _drain_submission_consumer(app)
                app._agent_navigation.current_path = root.session_dir / "agents" / "9"
                await app._handle_prompt_value("/brief")
                await _drain_submission_consumer(app)
        finally:
            for loop in loops:
                owner._loops_by_run.pop(loop.agent_instance_id, None)
                owner.project_context_loops.pop(loop.store.session_id, None)
    finally:
        for store in stores:
            await asyncio.to_thread(store.close)
    text = output.getvalue()
    assert f"brief · child {rid}:2:1 · 1 children: 1 completed" in text, text
    assert f"attention · project queue of root session {rid[:8]}: 1 need action · 2 FYI" in text
    assert f"{rid}:2:1:1  completed" in text and "result: nested grandchild" in text
    assert "wrong subtree" not in text
    assert f"brief · child {rid}:9: not live in this process" in text
    assert backend.calls == []


@pytest.mark.asyncio
async def test_serve_brief_runs_while_busy_without_a_provider_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    await asyncio.to_thread(
        subprocess.run, ["git", "init", "--quiet", str(tmp_path)], check=True, capture_output=True,
    )
    started = asyncio.Event()
    release = asyncio.Event()
    calls: list[int] = []

    class PausedBackend(ServerFakeBackend):
        @owned_completion
        async def complete(self, messages, tool_schemas):
            calls.append(1)
            inner = super().complete(messages, tool_schemas, control=completion_control())
            async with aclosing(inner):
                async for event in inner:
                    yield event
                    if event.type == StreamEventType.MESSAGE_UPDATE:
                        started.set()
                        # test-contract: seam the whole serve journey owns the hang guard
                        await release.wait()

    server = ZetaServer(
        home=tmp_path, cwd=tmp_path, port=0, provider="codex",
        backend_factory=lambda *_args: (PausedBackend(delay=0), "offline"),
    )

    async def journey() -> None:
        reader, writer, sid = await _ready_extensions(server)
        try:
            runtime = server.controllers.attached().runtime
            store = runtime.loop.store
            _live, done = await _seed_children(store)
            # A recoverable orphan with a large transcript: its recovery check would load it.
            orphan = f"{store.session_id}:3"
            _register(store, orphan, 3, resume=_resume(tmp_path, orphan), accepts_follow_ups=True)
            await asyncio.to_thread(_child_store, store.session_dir, orphan, 3, False)
            _idle(store, orphan, 3, "stale blocker from before the crash")
            await asyncio.to_thread(_seed_attention, store, runtime.opened.metadata.project_id)
            opened_stores: list[Path] = []
            real_init = ConversationStore.__init__

            def tracked_init(self, *args, **kwargs):
                opened_stores.append(Path(args[0]) if args else Path())
                real_init(self, *args, **kwargs)

            # test-contract: seam count store opens (each loads a transcript) during the brief
            monkeypatch.setattr(ConversationStore, "__init__", tracked_init)
            await _request(reader, writer, 3, "send", {"text": "slow"})
            await asyncio.wait_for(started.wait(), TIMEOUT)
            reply = (await _request(reader, writer, "brief", "slash_run", {"session_id": sid, "text": "/brief"}))[-1]
            assert reply["result"]["kind"] == "output", reply
            text = reply["result"]["text"]
            assert text.startswith(f"brief · session {sid[:8]} · 3 children"), text
            assert "attention · project queue: 1 need action · 2 FYI" in text
            assert f"{done}  completed/done" in text and "result: done" in text
            # Nothing tracks the live child in this serve, so it shows as lost, not running.
            assert "reason: lost: owner process exited" in text
            orphan_row = text.split(orphan, 1)[1].splitlines()
            assert orphan_row[0].startswith("  running"), text
            assert orphan_row[1] == "    owner: none; recovery state unknown (last written state shown)", text
            assert orphan_row[2] == "    update: stale blocker from before the crash", text
            again = (await _request(reader, writer, "brief-2", "slash_run", {"session_id": sid, "text": "/brief"}))[-1]
            assert again["result"]["text"].splitlines()[:2] == text.splitlines()[:2]
            assert opened_stores == []
            refused = (await _request(reader, writer, "args", "slash_run", {"session_id": sid, "text": "/brief x"}))[-1]
            assert refused["result"]["text"] == "usage: /brief"
            assert calls == [1]
        finally:
            release.set()
            await close_serve(server, writer)

    await await_or_fail(journey(), timeout=120, what="/brief serve journey")


def test_brief_lists_live_children_first_and_bounds_finished_ones() -> None:
    from zeta.fleet_board import BoardStatus
    from zeta.fleet_brief import (
        FINISHED_SHOWN,
        LINE_MAX,
        _child_brief,
        project_fleet_brief,
        render_brief,
    )

    def child(index: int, state: str) -> dict[str, object]:
        return {
            "handle": f"root:{index}", "state": state, "agent_type": "worker",
            "description": "d" * 400, "last_progress_at": None,
            "finished_at": f"2026-11-08T00:{index:02d}:00+00:00" if state == "completed" else None,
            "final_result": "r" * 400,
        }

    children = [child(index, "completed") for index in range(1, FINISHED_SHOWN + 3)]
    children.append(child(99, "idle"))
    brief = project_fleet_brief((_child_brief(row, None, 1) for row in children), None, board=BoardStatus.CURRENT)
    assert (brief.total, brief.finished_omitted, brief.live_omitted) == (FINISHED_SHOWN + 3, 2, 0)
    assert dict(brief.state_counts) == {"completed": FINISHED_SHOWN + 2, "idle": 1}
    assert all(len(child.description) <= LINE_MAX for child in brief.children)
    assert all(child.detail is None or len(child.detail) <= LINE_MAX for child in brief.children)
    text = render_brief("session root", brief)
    rows = [line for line in text.splitlines() if line.startswith("  root:")]
    assert rows[0].startswith("  root:99  idle  progress at unknown time")
    assert [row.split()[0] for row in rows[1:]] == [f"root:{index}" for index in range(FINISHED_SHOWN + 2, 2, -1)]
    assert text.splitlines()[-1] == "  +2 older finished children not shown"
    assert "attention · project queue: unavailable" in text


def test_attention_counts_match_the_decisions_list(tmp_path: Path) -> None:
    home = tmp_path / "home"
    manager = SessionManager(home)
    sessions = {
        name: manager.create(provider="codex", model="fake", cwd=tmp_path, project_id=project, auto_project=False)
        for name, project in (("own", "p1"), ("peer", "p1"), ("other", "p2"), ("loose", None))
    }
    try:
        _check_counts(home, sessions)
    finally:
        for opened in sessions.values():
            opened.store.close()


def _check_counts(home: Path, sessions: dict) -> None:
    from zeta.attention_decisions import open_attention_counts, open_decisions
    from zeta.attention_records import Broken

    for opened in sessions.values():
        _seed_attention(opened.store, opened.metadata.project_id)
    (sessions["peer"].store.session_dir / "attention" / "junk.json").write_bytes(b"{")
    for name in ("own", "loose"):
        sid = sessions[name].metadata.session_id
        items = open_decisions(home, sid)
        own = [item for item in items if not item.other_project]
        broken = sum(isinstance(item.record, Broken) for item in own)
        fyi = sum(item.is_fyi and item.record.status == "open" for item in own)
        expected = (len(own) - broken - fyi, fyi, broken, len(items) - len(own))
        assert open_attention_counts(home, sid) == expected, name
    assert open_attention_counts(home, sessions["own"].metadata.session_id) == (2, 4, 1, 1)
    assert open_attention_counts(home, sessions["loose"].metadata.session_id) == (1, 2, 0, 3)


def test_overlapping_owner_probes_do_not_impersonate_an_owner(tmp_path: Path) -> None:
    """Another observer's probe lock is not an owner; only an owner's exclusive lock is."""
    import fcntl
    import os

    from zeta.core.session_execution import OwnerHint, SessionExecutionLease
    from zeta.core.session_files import child_directory
    from zeta.fleet_brief import read_fleet_brief

    store = SessionManager(tmp_path / "home").create(
        provider="codex", model="fake", cwd=tmp_path, project_id=None, auto_project=False,
    ).store
    try:
        orphan = f"{store.session_id}:1"
        _register(store, orphan, 1, resume=_resume(tmp_path, orphan), accepts_follow_ups=True)
        _child_store(store.session_dir, orphan, 1, False)
        with child_directory(store.directory_fd, "agents") as agents_fd, child_directory(agents_fd, "1") as fd:
            # The child ran once: its lease file stays after release.
            SessionExecutionLease.acquire(fd, session_id="1", owner=OwnerHint("headless")).close()
        lease = os.open(store.session_dir / "agents" / "1" / "runtime.lease", os.O_RDWR)

        def child() -> object:
            [row] = read_fleet_brief(
                store, running_handles=frozenset(), home=None, root_session_id=store.session_id,
            ).children
            return row

        try:
            assert child().recovery_unknown
            fcntl.flock(lease, fcntl.LOCK_SH | fcntl.LOCK_NB)  # an overlapping observer's probe
            assert child().recovery_unknown
            fcntl.flock(lease, fcntl.LOCK_UN)
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)  # a runtime in another process
            row = child()
            assert (row.state, row.recovery_unknown) == ("running", False)
        finally:
            os.close(lease)
    finally:
        store.close()


def test_attention_counts_reuse_unchanged_queues_with_closed_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    from zeta import attention_records
    from zeta.attention_decisions import open_attention_counts
    from zeta.attention_records import AttentionStore as Store
    home = tmp_path / "home"
    opened = SessionManager(home).create(
        provider="codex", model="fake", cwd=tmp_path, project_id="p1", auto_project=False,
    )
    try:
        sid = opened.store.session_id
        store = Store(opened.store.session_dir, writer_epoch=WRITER_EPOCH)

        def request(title: str):
            return store.request(
                session_id=sid, project_id="p1", entry_id=None, entry_seq=None, title=title, why=title,
            )

        for index in range(60):
            record = request(f"closed {index}")
            store.replace(replace(record, status="resolved", resolved_at=record.created_at))
        _seed_attention(opened.store, "p1")
        parsed: list[str] = []
        failing: set[str] = set()
        real = Store.record_state

        def counted(self, attention_id):
            parsed.append(attention_id)
            if attention_id in failing:
                failing.discard(attention_id)
                return self._broken(self.directory / f"{attention_id}.json", "unreadable")
            return real(self, attention_id)

        def no_sorted_reader(_session_dir):
            raise AssertionError("a count must not list the queue through the sorted reader")

        # test-contract: seam count record parses and inject one transient read failure
        monkeypatch.setattr(Store, "record_state", counted)
        # test-contract: seam the count path must not build the sorted file list
        monkeypatch.setattr(attention_records, "_state_attention_files", no_sorted_reader)

        def counts() -> tuple[int, int, int, int]:
            parsed.clear()
            return open_attention_counts(home, sid)

        assert counts() == (1, 2, 0, 0) and len(parsed) == 63
        assert counts() == (1, 2, 0, 0) and parsed == []

        # A transient read failure answers once as broken, is not kept, and recovers with no file change.
        decision = request("transient")
        path = store.directory / f"{decision.id}.json"
        open_bytes = path.read_bytes()
        failing.add(decision.id)
        assert counts() == (1, 2, 1, 0)
        assert counts() == (2, 2, 0, 0) and len(parsed) == 64
        assert counts() == (2, 2, 0, 0) and parsed == []

        # Every mutation invalidates: replace, remove, corrupt in place, repair in place.
        store.replace(replace(decision, status="resolved", resolved_at=decision.created_at))
        assert counts() == (1, 2, 0, 0)
        resolved_bytes = path.read_bytes()
        path.unlink()
        assert counts() == (1, 2, 0, 0) and len(parsed) == 63
        path.write_bytes(resolved_bytes)
        assert counts() == (1, 2, 0, 0)
        for content in (b"{", open_bytes):  # corrupt, then repair, in place
            fd = os.open(path, os.O_WRONLY | os.O_TRUNC)
            try:
                os.write(fd, content)
            finally:
                os.close(fd)
            assert counts() == ((1, 2, 1, 0) if content == b"{" else (2, 2, 0, 0))
    finally:
        opened.store.close()


def test_attention_count_uses_stamped_inventory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zeta import attention_decisions

    home = tmp_path / "home"
    opened = SessionManager(home).create(
        provider="codex", model="fake", cwd=tmp_path, project_id="p1", auto_project=False,
    )
    try:
        _seed_attention(opened.store, "p1")
        session_dir = opened.store.session_dir
        real_stamps = attention_decisions._queue_stamps
        real_iterdir = Path.iterdir
        deny_listing = False
        observations = []

        def observe_stamps(directory):
            nonlocal deny_listing
            stamps = real_stamps(directory)
            if directory == session_dir:
                deny_listing = not observations
                observations.append(stamps)
            return stamps

        def iterdir(path):
            if deny_listing and path == session_dir / "attention":
                raise PermissionError(path)
            return real_iterdir(path)

        # test-contract: seam deny a separate listing after the first successful stamp scan
        monkeypatch.setattr(attention_decisions, "_queue_stamps", observe_stamps)
        monkeypatch.setattr(Path, "iterdir", iterdir)
        first = attention_decisions.open_attention_counts(home, opened.store.session_id)
        recovered = attention_decisions.open_attention_counts(home, opened.store.session_id)
        assert len(observations) == 2 and len(observations[0]) == 3
        assert observations[0] == observations[1]
        assert (first, recovered) == ((1, 2, 0, 0), (1, 2, 0, 0))
    finally:
        opened.store.close()


def test_attention_count_does_not_cache_disappeared_stamped_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zeta.attention_decisions import open_attention_counts
    from zeta.attention_records import Missing

    home = tmp_path / "home"
    opened = SessionManager(home).create(
        provider="codex", model="fake", cwd=tmp_path, project_id="p1", auto_project=False,
    )
    try:
        sid = opened.store.session_id
        _seed_attention(opened.store, "p1")
        store = AttentionStore(opened.store.session_dir, writer_epoch=WRITER_EPOCH)
        action = next(item for item in store.list() if getattr(item, "requires_action", False))
        real_state = AttentionStore.record_state
        fail_once = True

        def record_state(self, attention_id):
            nonlocal fail_once
            if fail_once and self.directory == store.directory and attention_id == action.id:
                fail_once = False
                return Missing()
            return real_state(self, attention_id)

        # test-contract: seam one stamped record vanishes at read time without changing its real stamp
        monkeypatch.setattr(AttentionStore, "record_state", record_state)
        assert open_attention_counts(home, sid) == (0, 2, 0, 0)
        assert open_attention_counts(home, sid) == (1, 2, 0, 0)
    finally:
        opened.store.close()


_HEAD = "a" * 40
_UNTIL = "2026-12-30T13:00:00+00:00"


def _patch_lifecycle(session_dir: Path, **fields: object) -> None:
    path = session_dir / "agent_lifecycle.json"
    path.write_text(json.dumps({**json.loads(path.read_text(encoding="utf-8")), **fields}), encoding="utf-8")


def _notify(store: ConversationStore, data: dict[str, object]) -> None:
    with store._append_lock():
        store._append_row_unlocked("notification", {"origin": "notification", **data})


async def _seed_board(store: ConversationStore, home: Path) -> tuple[ConversationStore, str, str, str]:
    """A live lead with a held grandchild that asks a question, and a failed child with a red PR.

    The caller closes the returned lead store.
    """
    from zeta.fleet_board import CiCheck, CiCheckState, CiScope, publish_ci, reserve_ci

    rid = store.session_id
    lead, grandchild, failed = f"{rid}:1", f"{rid}:1:1", f"{rid}:2"
    _register(store, lead, 1)
    lead_store = await asyncio.to_thread(_child_store, store.session_dir, lead, 1, False, keep=True)
    try:
        _register(lead_store, grandchild, 2)
        await asyncio.to_thread(_child_store, lead_store.session_dir, grandchild, 2, False)
        await asyncio.to_thread(_patch_lifecycle, lead_store.session_dir / "agents" / "1", account_status={"held": True})
        path = str(lead_store.session_dir / "agents" / "1")
        _notify(lead_store, {
            "kind": "child_hold", "status": "held", "child_instance_id": grandchild, "child_session_path": path,
            "description": grandchild, "until": _UNTIL, "provider": "test", "reason": "rate_limit",
            "child_category": "recovering_hold", "retry_after": 120, "text": "held",
        })
        _notify(lead_store, {
            "kind": "child_question", "status": "pending", "child_instance_id": grandchild, "question_id": "q1",
            "question": "which base?", "description": grandchild, "text": "which base?",
        })
        _register(store, failed, 3)
        await asyncio.to_thread(_child_store, store.session_dir, failed, 3, True, state="failed", result="tests failed")
        scope = CiScope(rid, failed, "owner/repo", 7, _HEAD)
        await asyncio.to_thread(lambda: publish_ci(home, reserve_ci(home, scope), observed_head=_HEAD, checks=(
            CiCheck("check:build", 11, CiCheckState.FAILED), CiCheck("check:lint", 12, CiCheckState.PASSED),
        )))
    except BaseException:
        await asyncio.to_thread(lead_store.close)
        raise
    return lead_store, lead, grandchild, failed


def _assert_board_brief(text: str, rid: str, lead: str, grandchild: str, failed: str) -> None:
    assert f"brief · session {rid[:8]} · 3 children (1 nested):" in text, text
    assert "board ·" not in text, "a current board shows no incomplete marker"
    rows = [row.strip() for row in text.splitlines()]
    nested = rows.index(next(row for row in rows if row.startswith(f"{grandchild}  running")))
    assert rows.index(next(row for row in rows if row.startswith(f"{lead}  "))) < nested, "a run follows its lead"
    assert rows[nested + 1] == "owner: none; recovery state unknown (last written state shown)"
    assert rows[nested + 3:nested + 5] == [
        "question: 1 pending", f"hold: rate_limit until {_UNTIL}; recovers automatically",
    ], text
    failed_row = rows.index(next(row for row in rows if row.startswith(f"{failed}  failed")))
    assert rows[failed_row + 1:failed_row + 3] == [
        "result: tests failed", f"ci: owner/repo#7 {_HEAD[:12]} failed (1 failed, 1 passed)",
    ], text


@pytest.mark.asyncio
async def test_tui_brief_shows_nested_runs_board_facts_and_a_partial_board(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from zeta.fleet_board import _projection

    home = tmp_path / "home"
    store = await asyncio.to_thread(
        lambda: SessionManager(home).create(
            provider="codex", model="fake", cwd=tmp_path, project_id=None, auto_project=False,
        ).store
    )
    lead_store, lead, grandchild, failed = await _seed_board(store, home)
    backend = FakeBackend([])
    output = StringIO()
    app = TUIApp(
        AgentLoop(backend, store, skill_catalog=SkillCatalog.empty()),
        provider="codex", model="fake", zeta_home=home,
        console=Console(file=output, force_terminal=False, width=400),
    )
    # test-contract: seam placeholder task models the lead's live watcher
    watcher = asyncio.create_task(asyncio.Event().wait())
    app.loop._background_owner.register(lead, watcher.cancel, watcher, parent_store=store)
    try:
        async with owned_app(app):
            app._input_loop_active = True
            await app._handle_prompt_value("/brief")
            await _drain_submission_consumer(app)
            current = output.getvalue()
            # The board lags a new commit and this read may not advance it.
            # test-contract: seam observe a commit the board has not reached yet
            monkeypatch.setattr(_projection, "ADVANCE_PASSES", 0)
            store.append_child_run_started(f"{store.session_id}:3", None, "general", "late", "2026-11-08T00:00:09+00:00")
            output.truncate(0)
            output.seek(0)
            await app._handle_prompt_value("/brief")
            await _drain_submission_consumer(app)
            partial = output.getvalue()
    finally:
        watcher.cancel()
        await await_or_fail(asyncio.gather(watcher, return_exceptions=True), what="placeholder watcher")
        await asyncio.to_thread(lead_store.close)
    _assert_board_brief(current, store.session_id, lead, grandchild, failed)
    assert "board · partial (incomplete): questions, holds, issues, CI and nested runs may be missing" in partial
    assert f"  {lead}  running" in partial and grandchild not in partial, "a partial board never looks complete"
    assert backend.calls == []


@pytest.mark.asyncio
async def test_serve_brief_shows_nested_runs_and_board_facts(tmp_path: Path) -> None:
    await asyncio.to_thread(
        subprocess.run, ["git", "init", "--quiet", str(tmp_path)], check=True, capture_output=True,
    )
    backends: list[FakeBackend] = []

    def factory(*_args):
        backends.append(FakeBackend([]))
        return backends[-1], "offline"

    server = ZetaServer(home=tmp_path, cwd=tmp_path, port=0, provider="codex", backend_factory=factory)

    async def journey() -> None:
        reader, writer, sid = await _ready_extensions(server)
        lead_store = None
        try:
            store = server.controllers.attached().runtime.loop.store
            lead_store, lead, grandchild, failed = await _seed_board(store, tmp_path)
            reply = (await _request(reader, writer, "brief", "slash_run", {"session_id": sid, "text": "/brief"}))[-1]
            text = reply["result"]["text"]
            _assert_board_brief(text, sid, lead, grandchild, failed)
            assert backends and all(backend.calls == [] for backend in backends)
        finally:
            if lead_store is not None:
                await asyncio.to_thread(lead_store.close)
            await close_serve(server, writer)

    await await_or_fail(journey(), timeout=120, what="/brief board serve journey")


_PARTICIPANT = ["multi_controller", "session_replay_seq", "shared_session_interaction", "fleet_read_v1"]


@pytest.mark.asyncio
async def test_fleet_brief_over_the_socket_pages_board_data_without_a_model_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.support.serve_contract import ServeClient
    from tests.test_server_session_read import Harness, out_of_scope

    requests: list[int] = []
    real_complete = FakeBackend.complete

    def recorded(self, *args, **kwargs):
        requests.append(1)
        return real_complete(self, *args, **kwargs)

    # test-contract: seam count every provider request serve makes during the reads
    monkeypatch.setattr(FakeBackend, "complete", recorded)
    harness = await asyncio.to_thread(Harness, tmp_path, launch_project=True)
    home = harness.server.home
    sid = await asyncio.to_thread(harness.session, harness.project)
    other = await asyncio.to_thread(harness.session, harness.other_project)
    lead_store = None

    async def client(features: list[str], **hello: object) -> ServeClient:
        reader, writer = await asyncio.open_unix_connection(str(harness.server.socket_path), limit=2 * 1024 * 1024)
        harness.writers.append(writer)
        connection = ServeClient(reader, writer)
        reply = await connection.request("hello", "hello", {"protocol_version": "1.2", "features": features, **hello})
        assert "fleet.brief" in reply["result"]["capabilities"]["requests"], reply
        return connection

    try:
        await harness.server.controllers.attached().runtime.resume_session(sid)
        await harness.server.start()
        store = harness.server.controllers.attached().runtime.loop.store
        lead_store, lead, grandchild, failed = await _seed_board(store, home)
        fleet = await client(["fleet_read_v1"], role="fleet_controller")
        listed = (await fleet.request("list", "fleet.list", {}))["result"]
        address = next(item["address"] for item in listed["items"] if item["session_id"] == sid)

        pages, cursor = [], None
        for number in range(4):
            reply = await fleet.request(f"page-{number}", "fleet.brief", {"root": address, "limit": 1, "cursor": cursor})
            pages.append(reply["result"])
            cursor = reply["result"]["next_cursor"]
            if cursor is None:
                break
        assert [page["board_status"] for page in pages] == ["current"] * 3 and cursor is None
        assert not any(page["incomplete"] for page in pages)
        assert pages[0]["root"] == address and pages[0]["machine_id"] == address["machine_id"]
        runs = {child["child_instance_id"]: child for page in pages for child in page["children"]}
        assert list(runs) == [lead, grandchild, failed]
        assert [runs[run]["depth"] for run in runs] == [1, 2, 1]
        nested = runs[grandchild]
        assert nested["questions"] == [{"question_id": "q1", "pending": True}]
        assert nested["hold"] == {"kind": "rate_limit", "active": True, "until": _UNTIL, "automatic_recovery": True}
        assert nested["recovery_unknown"] is True
        assert runs[failed]["state"] == "failed" and runs[failed]["ci"] == {
            "repository": "owner/repo", "pr_number": 7, "expected_head": _HEAD, "observed_head": _HEAD,
            "state": "failed", "checks": {"failed": 1, "passed": 1},
        }

        # A cursor names one board snapshot: after a new commit it reads as partial, never stale data.
        first = (await fleet.request("again", "fleet.brief", {"root": address, "limit": 1}))["result"]
        store.append_child_run_started(f"{sid}:9", None, "general", "late", "2026-11-08T00:00:09+00:00")
        moved = (await fleet.request("moved", "fleet.brief", {"root": address, "cursor": first["next_cursor"]}))["result"]
        assert (moved["board_status"], moved["incomplete"], moved["children"]) == ("partial", True, [])

        foreign = await fleet.request("foreign", "fleet.brief", {"root": {**address, "machine_id": "f" * 32}})
        assert foreign["error"]["code"] == -32602 and foreign["error"]["data"]["code"] == "fleet_remote_root"
        other_root = {**address, "session_id": other}
        assert "result" in await fleet.request("home-wide", "fleet.brief", {"root": other_root})

        observer = await client(["serve_observers", "fleet_read_v1"], role="observer")
        seen = (await observer.request("obs", "fleet.brief", {"root": address}))["result"]
        assert [child["child_instance_id"] for child in seen["children"]] == [lead, grandchild, failed, f"{sid}:9"]
        assert (await observer.request("obs-out", "fleet.brief", {"root": other_root}))["error"] == out_of_scope(
            other, harness.project,
        )
        owner = await client(_PARTICIPANT)
        shared = (await owner.request("new", "new_session", {}))["result"]["session"]["session_id"]
        participant = await client(_PARTICIPANT)
        joined = await participant.request("join", "session_interaction_join", {"session_id": shared})
        assert joined["result"]["interaction"]["role"] == "participant", joined
        assert (await participant.request("p-out", "fleet.brief", {"root": other_root}))["error"] == out_of_scope(
            other, harness.project,
        )
        assert requests == []
    finally:
        if lead_store is not None:
            await asyncio.to_thread(lead_store.close)
        await close_serve(harness.server, *harness.writers)


def test_brief_board_reads_share_one_deadline_and_read_partial_when_it_runs_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from zeta import fleet_brief
    from zeta.fleet_board import BoardPage, BoardStatus

    now = [100.0]
    budgets: list[dict[str, float]] = []

    def contended_read(root_path: Path, *, cursor=None, limit=32, **budget: float) -> BoardPage:
        budgets.append(budget)
        now[0] += 1.25  # one contended read: a lock wait and an advance step
        return BoardPage(root_path.name, BoardStatus.PARTIAL, None, None)

    # test-contract: seam an injected clock that each contended board read advances.
    monkeypatch.setattr(fleet_brief, "monotonic", lambda: now[0], raising=False)
    # test-contract: seam every board read is contended and reads partial.
    monkeypatch.setattr(fleet_brief, "read_board", contended_read)
    status, entries, truncated = fleet_brief._board_entries(tmp_path / "root", "root")
    assert (status, entries, truncated) == (BoardStatus.PARTIAL, [], False)
    assert len(budgets) == 3, f"{len(budgets)} board reads; the 3 s brief budget allows 3 reads of 1.25 s"
    assert budgets[-1] == {"lock_wait": 0.5, "advance_seconds": 0.5}, "the last read gets only the budget left"


@asynccontextmanager
async def _fleet_socket(tmp_path: Path):
    """A serve with one live root, one stopped root, and a sessionless fleet_controller connection."""
    from tests.support.serve_contract import ServeClient
    from tests.test_server_session_read import Harness

    harness = await asyncio.to_thread(Harness, tmp_path, launch_project=True)
    try:
        sid = await asyncio.to_thread(harness.session, harness.project)
        other = await asyncio.to_thread(harness.session, harness.other_project)
        await harness.server.controllers.attached().runtime.resume_session(sid)
        await harness.server.start()
        reader, writer = await asyncio.open_unix_connection(str(harness.server.socket_path), limit=2 * 1024 * 1024)
        harness.writers.append(writer)
        fleet = ServeClient(reader, writer)
        hello = {"protocol_version": "1.2", "features": ["fleet_read_v1"], "role": "fleet_controller"}
        assert "result" in await fleet.request("hello", "hello", hello)
        listed = (await fleet.request("list", "fleet.list", {}))["result"]
        address = next(item["address"] for item in listed["items"] if item["session_id"] == sid)
        yield SimpleNamespace(harness=harness, fleet=fleet, address=address, other=other)
    finally:
        await close_serve(harness.server, *harness.writers)


@pytest.mark.asyncio
async def test_fleet_brief_reads_partial_at_once_when_another_reader_holds_the_board(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from zeta.fleet_board import _projection, _read

    real_lock = _projection.board_lock
    waits: list[float] = []

    def recorded_lock(root_path: Path, *, create: bool = True, wait: float = _projection.LOCK_SECONDS):
        waits.append(wait)
        return real_lock(root_path, create=create, wait=wait)

    # test-contract: seam record how long the serve read waits for the board lock.
    monkeypatch.setattr(_read, "board_lock", recorded_lock)
    async with _fleet_socket(tmp_path) as serve:
        root = serve.harness.server.home / "sessions" / serve.address["session_id"]
        with ExitStack() as other_reader:
            assert await asyncio.to_thread(other_reader.enter_context, real_lock(root))
            try:
                page = (await serve.fleet.request("held", "fleet.brief", {"root": serve.address}))["result"]
            finally:
                await asyncio.to_thread(other_reader.close)
        assert (page["board_status"], page["incomplete"], page["children"]) == ("partial", True, [])
        assert waits and max(waits) <= 0.2, f"fleet.brief held a shared read worker waiting {waits} s for the board"


@pytest.mark.asyncio
async def test_fleet_brief_reports_the_live_activation_and_a_stale_address(tmp_path: Path) -> None:
    async with _fleet_socket(tmp_path) as serve:
        address, fleet = serve.address, serve.fleet
        live = (await fleet.request("live", "fleet.brief", {"root": address}))["result"]
        assert (live.get("current_address"), live.get("stale_address")) == (address, False)
        for name, field in (("activation", "activation_id"), ("epoch", "execution_epoch")):
            old = {**address, field: "0" * 32}
            page = (await fleet.request(name, "fleet.brief", {"root": old}))["result"]
            assert page["root"] == old, "root echoes the requested address"
            assert (page.get("current_address"), page.get("stale_address")) == (address, True), field
        stopped = {**address, "session_id": serve.other}
        page = (await fleet.request("stopped", "fleet.brief", {"root": stopped}))["result"]
        assert (page.get("current_address"), page.get("stale_address")) == (None, True), "a stopped root is stale"
