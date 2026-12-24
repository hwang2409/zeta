"""The parent's child markers in memory match session_state.json after every store path.

One table, through store methods and ``_commit_storage_command``: success, cancel at each
await, failure at each publish step, restart, duplicate input, and replays of the three
lost-update routes (#1664 install, a same-field drop at install, in-memory turns lost at the
next spawn).
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from pathlib import Path

import pytest

from tests.support.owned import await_or_fail
from tests.test_session_state_marker_writes import _resume
from zeta.core.checkpoints import ConversationIntegrityError
from zeta.core.checkpoints.mutation import ConversationGenerationConflict
from zeta.core.store import ConversationStore, _session_state
from zeta.core.store._async_writes import (
    _ChildTurnsCommand,
    _FinishAgentChildCommand,
    _RegisterAgentChildCommand,
    _SelectChildAccountsCommand,
)
from zeta.protocol.types import Message, MessageRole, TextContent, ToolCall


def _command(index: int, **kwargs: object) -> _RegisterAgentChildCommand:
    return _RegisterAgentChildCommand(
        tool_call=ToolCall(f"call-{index}", "agent", {"prompt": f"task {index}"}),
        child_session_path=f"agents/{index}",
        description=f"child {index}",
        agent_type=None,
        background=True,
        child_instance_id=f"run-{index}",
        accepts_follow_ups=False,
        explicit_finish=False,
        turns_used=0,
        **kwargs,
    )


async def _commit(store: ConversationStore, command: object) -> None:
    await asyncio.wait_for(store._commit_storage_command(command), 10)


def _register(store: ConversationStore, index: int, **kwargs: object) -> None:
    store.register_agent_child(
        ToolCall(f"call-{index}", "agent", {"prompt": f"task {index}"}),
        child_session_path=f"agents/{index}",
        description=f"child {index}",
        background=True,
        child_instance_id=f"run-{index}",
        **kwargs,
    )


def _stored(store: ConversationStore) -> dict[str, dict[str, object]]:
    state = json.loads((store.session_dir / "session_state.json").read_text())
    return state.get("agent_children", {})


def _assert_memory_matches_file(store: ConversationStore) -> None:
    memory, stored = store.agent_children(), _stored(store)
    assert sorted(memory) == sorted(stored), (memory, stored)
    for key, marker in memory.items():
        assert {**marker, "turns_used": 0} == {**stored[key], "turns_used": 0}, key
        assert marker["turns_used"] >= stored[key]["turns_used"], key


def _turns(store: ConversationStore) -> dict[str, int]:
    return {key: marker["turns_used"] for key, marker in store.agent_children().items()}


class _Boom(RuntimeError):
    pass


def _fail_publish_json(monkeypatch: pytest.MonkeyPatch, store: ConversationStore) -> None:
    def fail(*args: object, **kwargs: object) -> None:
        raise _Boom("publish_json")

    monkeypatch.setattr(type(store._storage_lease), "publish_json", fail)


def _fail_write(monkeypatch: pytest.MonkeyPatch, store: ConversationStore) -> None:
    def fail(*args: object, **kwargs: object) -> None:
        raise _Boom("write_session_file")

    monkeypatch.setattr(_session_state, "write_session_file", fail)


def _fail_output_parse(monkeypatch: pytest.MonkeyPatch, store: ConversationStore) -> None:
    real_write = _session_state.write_session_file
    real_parse = ConversationStore._parse_session_state
    written = [False]

    def write(*args: object, **kwargs: object) -> None:
        real_write(*args, **kwargs)
        written[0] = True

    def parse(self: ConversationStore, value: object) -> object:
        if written[0]:
            written[0] = False
            raise ConversationIntegrityError("output parse")
        return real_parse(self, value)

    monkeypatch.setattr(_session_state, "write_session_file", write)
    # test-contract: seam fail the parse of the published output after the bytes are written.
    monkeypatch.setattr(ConversationStore, "_parse_session_state", parse)


Row = Callable[[ConversationStore, pytest.MonkeyPatch], Awaitable[None]]
ROWS: dict[str, Row] = {}


def row(name: str) -> Callable[[Row], Row]:
    def add(function: Row) -> Row:
        ROWS[name] = function
        return function

    return add


# Success.


@row("register finish turns select through commands")
async def _success_commands(store: ConversationStore, monkeypatch: pytest.MonkeyPatch) -> None:
    await _commit(store, _command(1, resume=_resume(store.cwd)))
    await _commit(store, _command(2))
    await _commit(store, _SelectChildAccountsCommand(run_id="run-1", pins={"codex": "codex:me"}))
    await _commit(store, _ChildTurnsCommand(run_id="run-1", turns=3))
    await _commit(store, _FinishAgentChildCommand(marker_key="run-2"))
    assert _turns(store) == {"run-1": 3}
    assert store.agent_children()["run-1"]["resume"]["account_pins"] == "selected"


@row("register finish turns select on the loop")
async def _success_sync(store: ConversationStore, monkeypatch: pytest.MonkeyPatch) -> None:
    _register(store, 1, resume=_resume(store.cwd))
    _register(store, 2)
    store.select_child_accounts("run-1", {"codex": "codex:me"})
    store.persist_agent_child_turns("run-1", 2)
    store.update_agent_child_turns("run-2", 4)
    store.finish_agent_child("run-1")
    assert _turns(store) == {"run-2": 4}


@row("transfer markers to a parent")
async def _transfer(store: ConversationStore, monkeypatch: pytest.MonkeyPatch) -> None:
    child = ConversationStore(store.root_dir, cwd=store.cwd)
    try:
        await _commit(child, _command(1))
        for key, marker in child.agent_children().items():
            await _commit(store, _command(1))
            await _commit(child, _FinishAgentChildCommand(marker_key=key))
            assert store.agent_children()["run-1"] == marker
        assert child.agent_children() == {} == _stored(child)
    finally:
        child.close()


# Cancel at each await of _commit_storage_command.


@row("cancel while waiting for the write lock")
async def _cancel_lock_wait(store: ConversationStore, monkeypatch: pytest.MonkeyPatch) -> None:
    async with store._async_write_lock:
        task = asyncio.create_task(store._commit_storage_command(_command(1)))
        for _ in range(3):
            await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 10)
    assert store.agent_children() == {}


@row("cancel before submit")
async def _cancel_before_submit(store: ConversationStore, monkeypatch: pytest.MonkeyPatch) -> None:
    task = asyncio.create_task(store._commit_storage_command(_command(1)))
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 10)
    assert store.agent_children() == {}


async def _cancel_after_durable(store: ConversationStore, command: object) -> None:
    task: asyncio.Task[object] | None = None

    async def cancel_caller() -> None:
        assert task is not None
        task.cancel()
        await asyncio.sleep(0)

    # test-contract: seam cancel the caller after the durable write and before the install.
    store._before_committed_install = cancel_caller
    try:
        task = asyncio.create_task(store._commit_storage_command(command))
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 10)
    finally:
        del store._before_committed_install


@row("cancel after the durable write, before install")
async def _cancel_before_install(store: ConversationStore, monkeypatch: pytest.MonkeyPatch) -> None:
    await _cancel_after_durable(store, _command(1))
    assert list(store.agent_children()) == ["run-1"]


@row("cancel during the conflict retry")
async def _cancel_retry(store: ConversationStore, monkeypatch: pytest.MonkeyPatch) -> None:
    real = store._commit_async_unlocked
    calls = [0]

    async def conflict_once(command: object, expected: int, *args: object) -> object:
        calls[0] += 1
        if calls[0] == 1:
            raise ConversationGenerationConflict(expected, expected + 1)
        return await real(command, expected, *args)

    # test-contract: seam force one generation conflict so the command takes its retry path.
    monkeypatch.setattr(store, "_commit_async_unlocked", conflict_once)
    await _cancel_after_durable(store, _command(1))
    assert calls[0] == 2
    assert list(store.agent_children()) == ["run-1"]


# Failure at each publish step.

FAILURES = {
    "publish_json": _fail_publish_json,
    "write_session_file": _fail_write,
}


def _publish_failure_rows() -> None:
    for step, fail in FAILURES.items():

        async def register_fails(store: ConversationStore, monkeypatch: pytest.MonkeyPatch, fail=fail) -> None:
            _register(store, 1)
            store.update_agent_child_turns("run-1", 2)
            fail(monkeypatch, store)
            with pytest.raises(_Boom):
                _register(store, 2)
            with pytest.raises(_Boom):
                store.finish_agent_child("run-1")
            monkeypatch.undo()
            assert _turns(store) == {"run-1": 2}

        async def command_fails(store: ConversationStore, monkeypatch: pytest.MonkeyPatch, fail=fail) -> None:
            await _commit(store, _command(1))
            fail(monkeypatch, store)
            with pytest.raises(_Boom):
                await _commit(store, _command(2))
            monkeypatch.undo()
            assert list(store.agent_children()) == ["run-1"]

        ROWS[f"{step} fails on the loop"] = register_fails
        ROWS[f"{step} fails in a command"] = command_fails


_publish_failure_rows()


@row("output parse fails after the write")
async def _output_parse_fails(store: ConversationStore, monkeypatch: pytest.MonkeyPatch) -> None:
    _register(store, 1)
    _fail_output_parse(monkeypatch, store)
    _register(store, 2)
    store.finish_agent_child("run-1")
    monkeypatch.undo()
    assert list(store.agent_children()) == ["run-2"]


# Restart and duplicate input.


@row("restart reads the file")
async def _restart(store: ConversationStore, monkeypatch: pytest.MonkeyPatch) -> None:
    await _commit(store, _command(1))
    await _commit(store, _command(2))
    await _commit(store, _FinishAgentChildCommand(marker_key="run-1"))
    reopened = ConversationStore(store.root_dir, session_id=store.session_id)
    try:
        assert reopened.agent_children() == store.agent_children() == _stored(store)
    finally:
        reopened.close()


@row("duplicate register and finish")
async def _duplicate(store: ConversationStore, monkeypatch: pytest.MonkeyPatch) -> None:
    await _commit(store, _command(1))
    first = store.agent_children()
    await _commit(store, _command(1))
    _register(store, 1)
    assert store.agent_children() == first
    await _commit(store, _FinishAgentChildCommand(marker_key="run-9"))
    store.finish_agent_child("run-9")
    assert store.agent_children() == first


# Replays of the lost-update routes and other interleavings.


@row("route 3: in-memory turns survive a later spawn")
async def _route_3(store: ConversationStore, monkeypatch: pytest.MonkeyPatch) -> None:
    await _commit(store, _command(1))
    store.update_agent_child_turns("run-1", 5)
    await _commit(store, _command(2))
    assert _turns(store) == {"run-1": 5, "run-2": 0}


@row("minor 2: an owner change during a spawn keeps the new marker")
async def _minor_2(store: ConversationStore, monkeypatch: pytest.MonkeyPatch) -> None:
    await _commit(store, _command(1))

    async def owner_changes() -> None:
        store.update_agent_child_turns("run-1", 3)

    # test-contract: seam change an owner marker between the durable write and its install.
    store._before_committed_install = owner_changes
    try:
        await _commit(store, _command(2))
    finally:
        del store._before_committed_install
    assert _turns(store) == {"run-1": 3, "run-2": 0}


@row("#1664: an owner append before install keeps the new marker")
async def _bug_1664(store: ConversationStore, monkeypatch: pytest.MonkeyPatch) -> None:
    async def owner_appends() -> None:
        store.append_message(Message(MessageRole.ASSISTANT, [TextContent("owner row")]))

    # test-contract: seam append on the owner between the durable write and its install.
    store._before_committed_install = owner_appends
    try:
        await _commit(store, _command(1))
    finally:
        del store._before_committed_install
    assert list(store.agent_children()) == ["run-1"]


@row("a finish on the loop during a spawn stays final")
async def _finish_in_flight(store: ConversationStore, monkeypatch: pytest.MonkeyPatch) -> None:
    await _commit(store, _command(1))

    async def owner_finishes() -> None:
        store.finish_agent_child("run-1")

    # test-contract: seam finish on the owner between the durable write and its install.
    store._before_committed_install = owner_finishes
    try:
        await _commit(store, _command(2))
    finally:
        del store._before_committed_install
    assert list(store.agent_children()) == ["run-2"]


@row("M1: an owner register and finish during a spawn stays finished")
async def _register_finish_in_flight(store: ConversationStore, monkeypatch: pytest.MonkeyPatch) -> None:
    await _commit(store, _command(1))

    def owner_registers() -> None:
        _register(store, 5)

    async def owner_finishes() -> None:
        store.finish_agent_child("run-5")

    # test-contract: seam register on the owner after its baseline and before the writer reloads.
    store._before_committed_mutation = owner_registers
    # test-contract: seam finish that marker on the owner between the durable write and its install.
    store._before_committed_install = owner_finishes
    try:
        await _commit(store, _command(2))
    finally:
        del store._before_committed_mutation, store._before_committed_install
    assert sorted(store.agent_children()) == sorted(_stored(store)) == ["run-1", "run-2"]


@row("m1: a finish of the spawned child before install stays final")
async def _finish_own_spawn_in_flight(store: ConversationStore, monkeypatch: pytest.MonkeyPatch) -> None:
    await _commit(store, _command(1))

    async def owner_finishes() -> None:
        store.finish_agent_child("run-2")

    # test-contract: seam finish the spawned marker on the owner between the durable write and its install.
    store._before_committed_install = owner_finishes
    try:
        await _commit(store, _command(2))
    finally:
        del store._before_committed_install
    assert sorted(store.agent_children()) == sorted(_stored(store)) == ["run-1"]


@row("m2: an owner account select during a spawn stays selected")
async def _select_in_flight(store: ConversationStore, monkeypatch: pytest.MonkeyPatch) -> None:
    await _commit(store, _command(1, resume=_resume(store.cwd)))

    async def owner_selects() -> None:
        store.select_child_accounts("run-1", {"codex": "codex:me"})

    # test-contract: seam select on the owner between the durable write and its install.
    store._before_committed_install = owner_selects
    try:
        await _commit(store, _command(2))
    finally:
        del store._before_committed_install
    assert store.agent_children()["run-1"]["resume"]["account_pins"] == "selected"
    assert _stored(store)["run-1"]["resume"]["account_pins"] == "selected"


@row("a writer turn count below memory keeps the memory count")
async def _lower_writer_turns(store: ConversationStore, monkeypatch: pytest.MonkeyPatch) -> None:
    await _commit(store, _command(1, resume=_resume(store.cwd)))
    store.update_agent_child_turns("run-1", 5)
    await _commit(store, _ChildTurnsCommand(run_id="run-1", turns=3))
    assert _turns(store) == {"run-1": 5}


@row("another store's finish reaches the owner at its next command")
async def _external_finish(store: ConversationStore, monkeypatch: pytest.MonkeyPatch) -> None:
    await _commit(store, _command(1))
    other = ConversationStore(store.root_dir, session_id=store.session_id)
    try:
        other.finish_agent_child("run-1")
    finally:
        other.close()
    await _commit(store, _command(2))
    assert list(store.agent_children()) == ["run-2"]


@row("m-c: a key this store finished in an earlier command can come back from another store")
async def _external_register_after_finish(store: ConversationStore, monkeypatch: pytest.MonkeyPatch) -> None:
    await _commit(store, _command(1))
    await _commit(store, _FinishAgentChildCommand(marker_key="run-1"))
    other = ConversationStore(store.root_dir, session_id=store.session_id)
    try:
        _register(other, 1)
    finally:
        other.close()
    await _commit(store, _command(2))
    assert sorted(store.agent_children()) == sorted(_stored(store)) == ["run-1", "run-2"]


@pytest.mark.asyncio
@pytest.mark.parametrize("name", list(ROWS))
async def test_child_markers_in_memory_match_the_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    project = tmp_path / "project"
    project.mkdir()
    store = ConversationStore(tmp_path / "sessions", cwd=project)
    try:
        await ROWS[name](store, monkeypatch)
        monkeypatch.undo()
        _assert_memory_matches_file(store)
    finally:
        store.close()


@pytest.mark.platform
@pytest.mark.asyncio
async def test_mesh_child_capacity_survives_new_turns(tmp_path):
    from zeta.authority.wire import AuthorityRefusal
    from zeta.mesh_status.occurrence import TurnBinding

    parent_dir = tmp_path / "sessions" / "parent"
    store = await asyncio.to_thread(ConversationStore, parent_dir.parent, session_id="parent")
    first, latest = "a" * 32, "b" * 32

    async def register(index, origin):
        await _commit(store, _RegisterAgentChildCommand(
            tool_call=ToolCall(f"call-{index}", "agent", {}),
            child_session_path=str(parent_dir / "agents" / str(index)),
            child_instance_id=f"parent:{index}", description="child", background=True,
            agent_type=None, accepts_follow_ups=False, explicit_finish=False, turns_used=0,
            wake_origin={"origin_turn_id": origin, "transfer": None},
        ))

    try:
        await store.begin_wake_occurrence(TurnBinding(first, "local"))
        for index in range(1, 33):
            await register(index, first)
        await store.append_turn_end_async(first, "error", mesh=True)
        await store.begin_wake_occurrence(TurnBinding(latest, "local"))
        with pytest.raises(AuthorityRefusal, match="occurrence_capacity"):
            await register(33, latest)
        assert {marker["wake_origin"]["origin_turn_id"] for marker in store.agent_children().values()} == {first}
        assert len(store.agent_children()) == 32
    finally:
        await asyncio.to_thread(store.close)


@pytest.mark.platform
@pytest.mark.asyncio
@pytest.mark.parametrize("cut", ["target-terminal", "root-settlement", "source-cleanup", "finished", "missing-target"])
async def test_mesh_child_transfer_repairs_copy_before_receipt(tmp_path, monkeypatch, cut):
    from contextlib import contextmanager

    from zeta.agent.background_lifecycle import recover_agent_children
    from zeta.agent.recovery_lease import (
        _DetachedRecoveryLoop,
        open_child_store,
        repair_child_transfer_prefixes,
    )
    from zeta.authority.wire import AuthorityRefusal
    from zeta.mesh_status.occurrence import TurnBinding, settlement

    root = await asyncio.to_thread(ConversationStore, tmp_path / "sessions", session_id="root")
    origin = "a" * 32
    source_path = root.session_dir / "agents" / "1"
    run_path = source_path / "agents" / "2"

    def command(path, identity):
        return _RegisterAgentChildCommand(
            tool_call=ToolCall(identity, "agent", {}), child_session_path=str(path),
            child_instance_id=identity, description="child", background=True,
            agent_type=None, accepts_follow_ups=False, explicit_finish=False, turns_used=0,
            wake_origin={"origin_turn_id": origin, "transfer": None},
        )

    try:
        await root.begin_wake_occurrence(TurnBinding(origin, "local"))
        await _commit(root, command(source_path, "root:1"))
        source = await asyncio.to_thread(open_child_store, root, source_path)
        assert source is not None
        try:
            with source.orphan_recovery_lease() as leased:
                assert leased
                await _commit(source, command(run_path, "root:1:2"))
        finally:
            await asyncio.to_thread(source.close)
        # The target copy is durable but the source receipt has not been written.
        await _commit(root, command(run_path, "root:1:2"))
        await await_or_fail(asyncio.to_thread(repair_child_transfer_prefixes, root), what="repair split child transfer")
        await await_or_fail(asyncio.to_thread(repair_child_transfer_prefixes, root), what="repair split child transfer")
        source = await asyncio.to_thread(open_child_store, root, source_path)
        assert source is not None
        try:
            assert source.agent_children()["root:1:2"]["wake_origin"] == {
                "origin_turn_id": origin, "transfer": {"state": "transferred", "to_session_id": "root"},
            }
            assert root.agent_children()["root:1:2"]["wake_origin"]["transfer"] is None
        finally:
            await asyncio.to_thread(source.close)
        if cut == "missing-target":
            def lose_target():
                # test-contract: seam imitate an impossible receipt with its exact copy missing.
                with root._append_lock():
                    root._remove_agent_child_unlocked("root:1:2", {"origin_turn_id": origin, "transfer": None})

            await asyncio.to_thread(lose_target)
            await asyncio.to_thread(root.close)
            root = await asyncio.to_thread(ConversationStore, tmp_path / "sessions", session_id="root")
            with pytest.raises(AuthorityRefusal, match="^wake_source_unavailable$"):
                await asyncio.to_thread(recover_agent_children, _DetachedRecoveryLoop(root, root), 26)
            source = await asyncio.to_thread(open_child_store, root, source_path)
            assert source is not None
            try:
                assert source.agent_children()["root:1:2"]["wake_origin"]["transfer"] == {
                    "state": "transferred", "to_session_id": "root",
                }
            finally:
                await asyncio.to_thread(source.close)
            return
        # Let the adopted run finish under an origin older than three newer turns.
        await root.append_turn_end_async(origin, "error", mesh=True)
        for new in ("b" * 32, "c" * 32, "d" * 32):
            await root.begin_wake_occurrence(TurnBinding(new, "local"))
            await root.append_turn_end_async(new, "completed", mesh=True)

        def terminalize():
            with ConversationStore(run_path.parent, session_id=run_path.name) as run:
                run.start_agent_lifecycle(model="offline", handle="root:1:2", depth=2,
                                          description="child", agent_type="general",
                                          started_at="2026-01-01T00:00:00+00:00")
                run.finish_agent_lifecycle("completed", final_result="done")

        await asyncio.to_thread(terminalize)
        lock = ConversationStore._append_lock
        held = False

        @contextmanager
        def one_writer(store, *args, **kwargs):
            nonlocal held
            assert not held, "session append locks overlapped or re-entered"
            with lock(store, *args, **kwargs) as acquired:
                held = True
                try:
                    yield acquired
                finally:
                    held = False

        # test-contract: seam instrument the actual writer to detect overlapping locks.
        monkeypatch.setattr(ConversationStore, "_append_lock", one_writer)
        remove = ConversationStore._remove_agent_child_unlocked

        def cut_cleanup(store, key, expected=None):
            if (cut == "root-settlement" and store.session_dir == source_path
                    or cut == "source-cleanup" and store.session_dir == root.session_dir):
                raise OSError("cut before cleanup")
            return remove(store, key, expected)

        if cut == "finished":
            await asyncio.to_thread(root.finish_agent_child, "root:1:2")
        elif cut != "target-terminal":
            with monkeypatch.context() as crash:
                # test-contract: seam fail just before the selected durable cleanup write.
                crash.setattr(ConversationStore, "_remove_agent_child_unlocked", cut_cleanup)
                with pytest.raises(OSError, match="cut before cleanup"):
                    await asyncio.to_thread(root.finish_agent_child, "root:1:2")
        await asyncio.to_thread(root.close)
        root = await asyncio.to_thread(ConversationStore, tmp_path / "sessions", session_id="root")
        await asyncio.to_thread(recover_agent_children, _DetachedRecoveryLoop(root, root), 26)
        await asyncio.to_thread(recover_agent_children, _DetachedRecoveryLoop(root, root), 26)
        assert "root:1:2" not in root.agent_children()
        if cut != "finished":
            assert root.agent_completion_notifications_by_child()["root:1:2"].data["status"] == "completed"
        source = await asyncio.to_thread(open_child_store, root, source_path)
        assert source is not None
        try:
            assert "root:1:2" not in source.agent_children()
        finally:
            await asyncio.to_thread(source.close)
        rows = [root.entry(ref).data for ref in root.resident_refs() if ref.type == "wake_occurrence"]
        assert [row for row in rows if row["op"] == "settle" and row["id"] == "root:1:2"] == [
            settlement(origin, "child", "root:1:2", "completed"),
        ]
    finally:
        await asyncio.to_thread(root.close)
