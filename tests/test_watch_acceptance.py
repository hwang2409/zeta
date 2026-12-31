"""A watch result is one committed input, not one per hint or owner activation."""

import asyncio
import multiprocessing
from contextlib import nullcontext
from pathlib import Path

import pytest

from tests.support.owned import await_or_fail, hang_guard
from zeta.agent.pending_delivery import NotificationInput, StepDeliveryFlow
from zeta.core.session import SessionManager
from zeta.core.store import ConversationStore
from zeta.session_incarnation import current_owner
from zeta.storage_format import open_writer
from zeta.watch.dispatch import WatchDispatch
from zeta.watch.ledger import new_operation_id
from zeta.watch.references import WatchOwner
from zeta.watch.service import WatchAccess, WatchService


@pytest.mark.asyncio
async def test_watch_result_is_fenced_and_deduped_after_delivery_and_reopen(tmp_path: Path):
    home = tmp_path / "home"
    manager = SessionManager(home)
    opened = await asyncio.to_thread(manager.create, provider="codex", model="offline", cwd=tmp_path)
    sid = opened.metadata.session_id
    owner = current_owner(home, sid)
    assert owner is not None
    wakes = []
    result_id = "a" * 32
    data = {
        "result_id": result_id,
        "owner": {"session_id": sid, "incarnation_id": owner.source_incarnation_id, "run_id": None},
        "scope": {"principal": "owner"},
        "result": {"selector": "child", "handle": f"{sid}:1", "state": "completed"},
    }
    item = NotificationInput("watch_result", data, dedupe_key=result_id)
    try:
        flow = StepDeliveryFlow(opened.store, wake_sink=wakes.append)
        bad = {**data, "owner": {**data["owner"], "incarnation_id": "f" * 32}}
        with pytest.raises(ValueError, match="owner generation changed"):
            await flow.produce(NotificationInput("watch_result", bad, dedupe_key=result_id))
        assert wakes == []
        committed = await flow.produce(item)
        assert committed.changed and wakes == ["notification"]
        row = committed.entries[0]
        duplicate = await flow.produce(item)
        assert not duplicate.changed and duplicate.entries[0].id == row.id
        assert wakes == ["notification"]
        prepared = await flow.prepare_request("idle_start", [])
        assert prepared.notification_ids == (row.id,)
        await flow.acknowledge_active()
    finally:
        opened.store.close()
    reopened = await asyncio.to_thread(manager.open, sid)
    try:
        flow = StepDeliveryFlow(reopened.store, wake_sink=wakes.append)
        duplicate = await flow.produce(item)
        assert not duplicate.changed and duplicate.entries[0].id == row.id
        assert not flow.has_pending_edge and wakes == ["notification"]
        assert len(reopened.store.agent_notifications(pending_only=False)) == 1
    finally:
        reopened.store.close()


def _settle_without_hint(home, owner, record, synced, park):
    with open_writer(home) as lease, owner.open(lease) as ledger:
        assert ledger.settle(record, {"selector": "child", "handle": record.spec["handle"], "state": "completed"})
        synced.set()
        park.wait(hang_guard())


@pytest.mark.platform
@pytest.mark.asyncio
async def test_hintless_cross_process_result_reconciles_on_existing_owner_and_restart(tmp_path: Path):
    home = tmp_path / "home"
    manager = SessionManager(home)
    opened = await asyncio.to_thread(manager.create, provider="codex", model="offline", cwd=tmp_path)
    sid = opened.metadata.session_id
    lease = await asyncio.to_thread(open_writer, home)
    wakes = []
    try:
        root = current_owner(home, sid)
        assert root is not None
        owner = WatchOwner(root)
        handle = f"{sid}:1"

        def register():
            with ConversationStore(opened.store.session_dir / "agents", session_id="1") as child:
                child.start_agent_lifecycle(model="offline", handle=handle, started_at="2026-01-01T00:00:00+00:00",
                                            depth=1, agent_type="worker", description="work")
            service = WatchService(lease, owner, WatchAccess("local", lambda source: source == handle))
            result, = service.register(new_operation_id(), {"selector": "child", "handles": [handle]})
            return result, service

        record, service = await asyncio.to_thread(register)
        flow = StepDeliveryFlow(opened.store, wake_sink=wakes.append)
        dispatch = WatchDispatch(owner, lease, flow, service.prepare)
        assert await dispatch.reconcile()
        assert flow.store.agent_notifications(pending_only=False) == []
        ctx = multiprocessing.get_context("spawn")
        synced, park = ctx.Event(), ctx.Event()
        proc = ctx.Process(target=_settle_without_hint, args=(home, owner, record, synced, park))
        proc.start()
        try:
            assert await asyncio.to_thread(synced.wait, hang_guard())
            proc.kill()
            await asyncio.to_thread(proc.join, hang_guard())
            assert proc.exitcode is not None and proc.exitcode < 0
        finally:
            if proc.is_alive():
                proc.kill()
            await asyncio.to_thread(proc.join, hang_guard())
            proc.close()
        assert wakes == []
        assert not await dispatch.reconcile()
        [accepted] = flow.store.agent_notifications(pending_only=False)
        assert accepted.data["result_id"] == record.watch_id
        assert wakes == ["notification"]
        await dispatch.reconcile()
        assert wakes == ["notification"]
    finally:
        opened.store.close()
        lease.close()
    reopened = await asyncio.to_thread(manager.open, sid)
    try:
        flow = StepDeliveryFlow(reopened.store, wake_sink=wakes.append)
        lease = await asyncio.to_thread(open_writer, home)
        try:
            assert not await WatchDispatch(owner, lease, flow, service.prepare).reconcile()
        finally:
            lease.close()
        assert [row.id for row in reopened.store.agent_notifications(pending_only=False)] == [accepted.id]
    finally:
        reopened.store.close()


def _unfenced_fixture_projection(service, render):
    # These admission/size tests seed synthetic rows, not provider grants.
    with service.owner.open(service.lease) as ledger:
        return tuple(render(row, None) for row in ledger.records(lambda _: True))


@pytest.mark.asyncio
async def test_external_result_is_not_accepted_by_reconcile(tmp_path):
    home = tmp_path / "home"
    opened = await asyncio.to_thread(SessionManager(home).create, provider="codex", model="offline", cwd=tmp_path)
    try:
        lease = opened.store._storage_lease
        root = current_owner(home, opened.metadata.session_id)
        assert root is not None
        owner = WatchOwner(root)
        spec = {"selector": "gh_run", "repo": "owner/repo", "run_id": 1, "attempt": 1}
        with owner.open(lease) as ledger:
            row, = ledger.register(new_operation_id(), (spec,), {"principal": "fixture"}, publish_refs=lambda _: None)
            assert ledger.settle(row, {**spec, "head": "a" * 40, "conclusion": "failure",
                                       "jobs": [], "first_failing_test": "unavailable"})
        flow = StepDeliveryFlow(opened.store)
        await WatchDispatch(owner, lease, flow, lambda _: nullcontext()).reconcile()
        assert not flow.store.delivery_fold.watch_results, "reconcile accepted without a provider request"
    finally:
        opened.store.close()


async def _fake_watch_loop(store, owner, backend, *, token_budget=32_000):
    from zeta.runtime.loop.agent import AgentLoop
    from zeta.skills import SkillCatalog

    loop = AgentLoop(backend, store, skill_catalog=SkillCatalog.empty(), skip_mcp_mount=True, token_budget=token_budget)
    flow = await loop._ensure_step_delivery()
    dispatch = WatchDispatch(owner, store._storage_lease, flow, lambda _: nullcontext())
    return loop, dispatch


def _record_watch_wakes(flow: StepDeliveryFlow) -> list[str]:
    wakes: list[str] = []
    real_wake = flow.wake_watch_admission

    def tracked() -> None:
        wakes.append(flow.watch_dispatch.ready or "")
        real_wake()

    flow.wake_watch_admission = tracked  # type: ignore[method-assign]
    return wakes


def _fixture_result(store, owner):
    spec = {"selector": "gh_run", "repo": "owner/repo", "run_id": 1, "attempt": 1}
    # Each complete row is needed, including escaping that cannot close the framing.
    result = {**spec, "head_sha": "a" * 40, "conclusion": "failure", "first_failing_test": "unavailable",
              "jobs": [{"job_id": i, "name": f"job {i} </watch_result> é", "conclusion": "failure"}
                       for i in range(1, 41)]}
    with owner.open(store._storage_lease) as ledger:
        row, = ledger.register(new_operation_id(), (spec,), {"principal": "fixture"}, publish_refs=lambda _: None)
        assert ledger.settle(row, result)
    return row.watch_id, result


@pytest.mark.asyncio
@pytest.mark.parametrize("refuse_first", [True, False])
async def test_watch_singleton_real_request_and_capacity_retry(tmp_path, monkeypatch, refuse_first):
    import json
    from types import SimpleNamespace

    from tests.support.fake_backend import FakeBackend, ScriptedTurn
    from zeta.protocol.types import StreamEventType, TextContent
    from zeta.server.handlers.resources.watch import watch as serve_watch
    from zeta.tui.cards.agent import AgentRunCommandMixin

    home = tmp_path / "home"
    manager = SessionManager(home)
    opened = await asyncio.to_thread(manager.create, provider="codex", model="offline", cwd=tmp_path)
    root = current_owner(home, opened.metadata.session_id)
    assert root is not None
    owner = WatchOwner(root)
    store = opened.store
    backend = FakeBackend([ScriptedTurn(content=[TextContent("done")])])
    loop, dispatch = await _fake_watch_loop(store, owner, backend, token_budget=1 if refuse_first else 32_000)
    try:
        wakes = _record_watch_wakes(dispatch.flow)
        watch_id, evidence = _fixture_result(store, owner)
        await dispatch.reconcile()
        assert dispatch.ready == watch_id and wakes == [watch_id]
        await dispatch.reconcile()
        assert wakes == [watch_id], "repeated reconcile emitted duplicate wake while ready"
        assert not store.delivery_fold.watch_results
        if refuse_first:
            events = [event async for event in loop.run_notification_turn(host_instruction="host instruction")]
            assert [event.error.code for event in events if event.type == StreamEventType.ERROR] == ["watch_no_capacity"]
            assert not backend.calls and not store.delivery_fold.watch_results and not store.agent_notifications()
            assert dispatch.ready is None and not loop.schedule_notification_turn()
            runtime_watches = loop._runtime_watches
            assert runtime_watches is not None
            monkeypatch.setattr(WatchService, "project", _unfenced_fixture_projection)
            projection = await serve_watch(None, None, {"action": "list"},
                                           SimpleNamespace(runtime=SimpleNamespace(loop=loop)))
            assert projection == {"watches": [{"watch_id": watch_id, "state": "watch_no_capacity",
                                                "spec": {k: evidence[k] for k in ("selector", "repo", "run_id", "attempt")}}]}
            tui = SimpleNamespace(loop=loop, _agent_navigation=SimpleNamespace(child_view_active=False, child_instance_id=lambda: None))
            assert "watch_no_capacity" in await AgentRunCommandMixin.slash_watch(tui, "list")
            await dispatch.reconcile()
            assert dispatch.ready is None and wakes == [watch_id]
            assert not loop.schedule_notification_turn()
            loop.set_token_budget(32_000)
            assert "awaiting_admission" in await AgentRunCommandMixin.slash_watch(tui, f"retry {watch_id}")
            assert dispatch.ready == watch_id and wakes == [watch_id, watch_id]
        events = [event async for event in loop.run_notification_turn(host_instruction="host instruction")]
        assert not [event.error for event in events if event.type == StreamEventType.ERROR]
        [(messages, _schemas)] = backend.calls
        [singleton] = [message for message in messages if message.metadata.get("zeta.step_delivery")]
        start, body, end = singleton.content[0].text.splitlines()
        assert (start, end) == ("[zeta] watch result: <watch_result>", "</watch_result>")
        assert json.loads(body) == {"result_id": watch_id, "result": evidence}
        assert any("host instruction" in block.text for message in messages for block in message.content
                   if isinstance(block, TextContent))
        assert list(store.delivery_fold.watch_results) == [watch_id]
        [committed] = [store.entry(ref) for ref in store.branch_refs() if ref.id == watch_id]
        assert committed.data["message"] == singleton.to_dict()
        assert not store.agent_notifications()
        assert dispatch.ready is None
        wakes_after = len(wakes)
        await dispatch.reconcile()
        assert dispatch.ready is None and len(wakes) == wakes_after
        assert not loop.schedule_notification_turn()
    finally:
        await loop.close()
        store.close()


@pytest.mark.asyncio
async def test_watch_late_schema_growth_refuses_before_commit(tmp_path):
    from tests.support.fake_backend import FakeBackend
    from zeta.protocol.types import StreamEventType

    home = tmp_path / "home"
    opened = await asyncio.to_thread(SessionManager(home).create, provider="codex", model="offline", cwd=tmp_path)
    root = current_owner(home, opened.metadata.session_id)
    assert root is not None
    owner = WatchOwner(root)
    store = opened.store
    backend = FakeBackend([])
    loop, dispatch = await _fake_watch_loop(store, owner, backend)
    try:
        _fixture_result(store, owner)
        await dispatch.reconcile()

        async def late_schema(_prepared, _flow):
            loop.tool_registry.register_session_tool(
                "new_schema", lambda *_: {}, binding="loop", requires_approval=False,
                description="extra tokens " * 40_000, parameters={"type": "object"},
            )
            return True

        events = [event async for event in loop.run_notification_turn(before_dispatch=late_schema)]
        assert [event.error.code for event in events if event.type == StreamEventType.ERROR] == ["watch_no_capacity"]
        assert not store.delivery_fold.watch_results and not backend.calls
    finally:
        await loop.close()
        store.close()


def _crash_after_watch_commit(home, sid, owner):
    import os

    from tests.support.fake_backend import FakeBackend

    class CrashBeforeProvider(FakeBackend):
        def complete(self, messages, tool_schemas, *, control):
            # test-contract: the backend boundary is after the real fenced fsync.
            os._exit(73)

    async def run():
        opened = await asyncio.to_thread(lambda: SessionManager(home).open(sid))
        loop, dispatch = await _fake_watch_loop(opened.store, owner, CrashBeforeProvider([]))
        try:
            await dispatch.reconcile()
            async for _ in loop.run_notification_turn():
                pass
        finally:
            await loop.close()
            opened.store.close()

    asyncio.run(run())


@pytest.mark.platform
@pytest.mark.asyncio
async def test_watch_restarts_after_fsync_before_provider(tmp_path, monkeypatch):
    from tests.support.fake_backend import FakeBackend, ScriptedTurn
    from zeta.protocol.types import TextContent

    home = tmp_path / "home"
    manager = SessionManager(home)
    opened = await asyncio.to_thread(manager.create, provider="codex", model="offline", cwd=tmp_path)
    sid = opened.metadata.session_id
    try:
        root = current_owner(home, sid)
        assert root is not None
        owner = WatchOwner(root)
        watch_id, _ = _fixture_result(opened.store, owner)
    finally:
        opened.store.close()
    ctx = multiprocessing.get_context("spawn")
    proc = ctx.Process(target=_crash_after_watch_commit, args=(home, sid, owner))
    proc.start()
    try:
        await asyncio.to_thread(proc.join, hang_guard())
        assert proc.exitcode == 73
    finally:
        if proc.is_alive():
            proc.kill()
            await asyncio.to_thread(proc.join, hang_guard())
        proc.close()
    reopened = await asyncio.to_thread(manager.open, sid)
    store = reopened.store
    backend = FakeBackend([ScriptedTurn(content=[TextContent("recovered")])])
    loop, dispatch = await _fake_watch_loop(store, owner, backend)
    try:
        real_claim = WatchDispatch.claim

        async def cold_claim(*args):
            def no_history_scan(*_):
                raise AssertionError("watch reclaim scanned the transcript")

            with monkeypatch.context() as patch:
                patch.setattr(ConversationStore, "branch_refs", no_history_scan)
                patch.setattr(ConversationStore, "entry", no_history_scan)
                return await real_claim(*args)

        monkeypatch.setattr(WatchDispatch, "claim", cold_claim)
        assert [notice.id for notice in store.agent_notifications()] == [watch_id]
        await dispatch.reconcile()
        [event async for event in loop.run_notification_turn()]
        [committed] = [store.entry(ref) for ref in store.branch_refs() if ref.id == watch_id]
        [(messages, _)] = backend.calls
        assert [m.to_dict() for m in messages if m.metadata.get("zeta.step_delivery")] == [committed.data["message"]]
        assert not store.agent_notifications()
        assert [ref.id for ref in store.branch_refs() if ref.id == watch_id] == [watch_id]
        wakes = _record_watch_wakes(dispatch.flow)
        await dispatch.reconcile()
        assert dispatch.ready is None and wakes == [] and not loop.schedule_notification_turn()
    finally:
        await loop.close()
        store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("interruption", ["cancel", "lost_receipt", "uncertain_fsync"])
async def test_abandoned_watch_reconciles_on_same_owner(tmp_path, monkeypatch, interruption):
    from tests.support.fake_backend import FakeBackend, ScriptedTurn
    from zeta.protocol.types import TextContent

    home = tmp_path / "home"
    opened = await asyncio.to_thread(SessionManager(home).create, provider="codex", model="offline", cwd=tmp_path)
    store = opened.store
    root = current_owner(home, opened.metadata.session_id)
    assert root is not None
    owner = WatchOwner(root)
    backend = FakeBackend([ScriptedTurn(content=[TextContent("recovered")])])
    loop, dispatch = await _fake_watch_loop(store, owner, backend)
    try:
        wakes = _record_watch_wakes(dispatch.flow)
        watch_id, _ = _fixture_result(store, owner)
        await dispatch.reconcile()
        assert wakes == [watch_id]

        async def interrupt(*_):
            raise asyncio.CancelledError

        with monkeypatch.context() as patch:
            if interruption == "lost_receipt":
                real_commit = WatchDispatch.commit

                async def lose_ack(*args):
                    await real_commit(*args)
                    raise OSError("lost watch commit receipt")

                patch.setattr(WatchDispatch, "commit", lose_ack)
                [event async for event in loop.run_notification_turn()]
            elif interruption == "uncertain_fsync":
                from zeta.core.store import _log

                real_fsync = _log.os.fsync
                failed = False

                def fail_watch_append(fd):
                    nonlocal failed
                    # The buffered append is visible, but fsync has not run yet.
                    if not failed and store.path.is_file() and _log.os.path.samestat(
                        _log.os.fstat(fd), store.path.stat()
                    ) and b'"watch_input"' in store.path.read_bytes():
                        failed = True
                        raise OSError("uncertain watch input fsync")
                    return real_fsync(fd)

                patch.setattr(_log.os, "fsync", fail_watch_append)
                [event async for event in loop.run_notification_turn()]
                assert failed
            else:
                with pytest.raises(asyncio.CancelledError):
                    [event async for event in loop.run_notification_turn(before_dispatch=interrupt)]
        assert not backend.calls
        assert dispatch.ready is None and not loop.schedule_notification_turn(), "abandoned watch triggered a busy turn"
        assert (watch_id in store.delivery_fold.watch_results) == (interruption == "lost_receipt")
        await dispatch.reconcile()
        assert dispatch.ready == watch_id and wakes == [watch_id, watch_id], "abandoned watch was hidden on its original owner"
        [event async for event in loop.run_notification_turn()]
        assert len(backend.calls) == 1
        assert [ref.id for ref in store.branch_refs() if ref.id == watch_id] == [watch_id]
        assert not store.agent_notifications()
        assert dispatch.ready is None
        await dispatch.reconcile()
        assert dispatch.ready is None and wakes == [watch_id, watch_id] and not loop.schedule_notification_turn()
    finally:
        await loop.close()
        store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("oversized", [False, True])
async def test_collector_settles_terminal_unicode_evidence_once(tmp_path, monkeypatch, oversized):
    import json
    from types import SimpleNamespace

    from tests.support.fake_backend import FakeBackend, ScriptedTurn
    from tests.test_watch_authority import ATTEMPT, RUN_GRANT, Provider
    from zeta.core.store._validation import validate_watch_result_data
    from zeta.protocol.types import StreamEventType, TextContent
    from zeta.server.handlers.resources.watch import watch as serve_watch
    from zeta.watch import collector as collector_module
    from zeta.watch.collector import WatchCollector
    from zeta.watch.effects import WatchEffects
    from zeta.watch.input import WatchInputTooLarge, result_message
    from zeta.watch.ledger import (
        MAX_RESULT_BYTES,
        WatchResultTooLarge,
        encode_watch_result,
    )

    home = tmp_path / "home"
    manager = SessionManager(home)
    opened = await asyncio.to_thread(manager.create, provider="codex", model="offline", cwd=tmp_path)
    sid = opened.metadata.session_id
    store = opened.store
    try:
        root = current_owner(home, sid)
        assert root is not None
        owner = WatchOwner(root)
        spec = {"selector": "gh_run", "repo": ATTEMPT.repo, "run_id": ATTEMPT.run_id, "attempt": ATTEMPT.attempt}
        evidence = {**spec, "head_sha": "a" * 40, "conclusion": "failure", "first_failing_test": "unavailable",
                    "jobs": [{"job_id": i, "name": "\\" * 256 if oversized else "é" * 128, "conclusion": "failure"}
                             for i in range(1, 41)]}
        if not oversized:
            assert len(json.dumps(evidence, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()) > MAX_RESULT_BYTES
            assert len(encode_watch_result(evidence)) <= MAX_RESULT_BYTES
        visits = []

        def collect(*_):
            visits.append(1)
            return evidence

        provider = Provider(RUN_GRANT)
        effects = WatchEffects(lambda target, selector: provider.issuer if (target, selector) == (owner, ATTEMPT) else None)
        monkeypatch.setattr(collector_module, "collect_run_attempt", collect)
        lease = store._storage_lease
        watch_service = WatchService(lease, owner, WatchAccess.for_owner(sid, None), effects)
        row, = await asyncio.to_thread(watch_service.register, new_operation_id(), spec)
        collector = WatchCollector(lease, effects=effects)
        try:
            await asyncio.to_thread(collector.step, clock=lambda: 100.0)
            with owner.open(lease) as ledger:
                [terminal] = ledger.records(lambda item: item.watch_id == row.watch_id)
            assert terminal.state == "settled", "terminal evidence remained pending"
            assert terminal.result == (None if oversized else evidence)
            assert terminal.admission == ("watch_evidence_too_large" if oversized else None)
            await asyncio.to_thread(collector.step, clock=lambda: 200.0)
            assert visits == [1], "collector repolled settled terminal evidence"
        finally:
            collector.close()

        notice_base = {
            "kind": "watch_result", "origin": "notification", "result_id": row.watch_id,
            "owner": {"session_id": sid, "incarnation_id": root.source_incarnation_id, "run_id": None},
            "scope": {"principal": "fixture"}, "result": evidence,
        }
        if oversized:
            with pytest.raises(WatchInputTooLarge):
                result_message(row.watch_id, evidence)
            with pytest.raises(WatchResultTooLarge):
                validate_watch_result_data(notice_base)
            # Framing-expansion oversize (<= 16 KiB raw UTF-8, > 20 KiB message) also settles typed oversize.
            framing_spec = {"selector": "gh_run", "repo": "owner/repo", "run_id": 2, "attempt": 1}
            framing_evidence = {**framing_spec, "head_sha": "b" * 40, "conclusion": "failure",
                                "first_failing_test": "unavailable",
                                "jobs": [{"job_id": i, "name": "<" * 100, "conclusion": "failure"} for i in range(1, 41)]}
            assert len(encode_watch_result(framing_evidence)) <= MAX_RESULT_BYTES
            with owner.open(lease) as ledger:
                framing_row, = ledger.register(new_operation_id(), (framing_spec,), {"principal": "fixture"},
                                               publish_refs=lambda _: None)
                assert ledger.settle(framing_row, framing_evidence)
                [framing_settled] = ledger.records(lambda item: item.watch_id == framing_row.watch_id)
            assert framing_settled.result is None and framing_settled.admission == "watch_evidence_too_large"

            backend = FakeBackend([])
            loop, dispatch = await _fake_watch_loop(store, owner, backend)
            try:
                assert loop._runtime_watches is not None
                monkeypatch.setattr(WatchService, "project", _unfenced_fixture_projection)
                projection = await serve_watch(None, None, {"action": "list"},
                                               SimpleNamespace(runtime=SimpleNamespace(loop=loop)))
                by_id = {item["watch_id"]: item for item in projection["watches"]}
                assert by_id[row.watch_id] == {"watch_id": row.watch_id, "state": "watch_evidence_too_large", "spec": spec}
                assert by_id[framing_row.watch_id]["state"] == "watch_evidence_too_large"
                await dispatch.reconcile()
                assert dispatch.ready is None and not loop.schedule_notification_turn()
                with pytest.raises(ValueError, match="watch is not awaiting recovery"):
                    await dispatch.retry(row.watch_id)
                assert not backend.calls
            finally:
                await loop.close()
        else:
            # Keep the separate 2 KiB scope bound enforced.
            with pytest.raises(ValueError, match="scope"):
                validate_watch_result_data({**notice_base, "scope": {"pad": "x" * 2049}})

            # First turn commits fitting non-ASCII watch_input then cancels before provider ack so cold replay is tested.
            class CancelAtProvider(FakeBackend):
                def complete(self, messages, tool_schemas, *, control):
                    raise asyncio.CancelledError

            loop, dispatch = await _fake_watch_loop(store, owner, CancelAtProvider([]))
            try:
                await dispatch.reconcile()
                assert dispatch.ready == row.watch_id
                with pytest.raises(asyncio.CancelledError):
                    [event async for event in loop.run_notification_turn()]
                assert row.watch_id in store.delivery_fold.watch_results
                assert [n.id for n in store.agent_notifications()] == [row.watch_id]
                [committed_before] = [store.entry(ref) for ref in store.branch_refs() if ref.id == row.watch_id]
            finally:
                await loop.close()
                store.close()

            reopened = await asyncio.to_thread(manager.open, sid)
            store = reopened.store
            backend = FakeBackend([ScriptedTurn(content=[TextContent("unicode delivered")])])
            loop, dispatch = await _fake_watch_loop(store, owner, backend)
            try:
                assert [n.id for n in store.agent_notifications()] == [row.watch_id]
                await dispatch.reconcile()
                events = [event async for event in loop.run_notification_turn()]
                assert not [event.error for event in events if event.type == StreamEventType.ERROR]
                [(messages, _)] = backend.calls
                [singleton] = [message for message in messages if message.metadata.get("zeta.step_delivery")]
                assert singleton.to_dict() == committed_before.data["message"]
                start, body, end = singleton.content[0].text.splitlines()
                assert (start, end) == ("[zeta] watch result: <watch_result>", "</watch_result>")
                assert json.loads(body) == {"result_id": row.watch_id, "result": evidence}
                assert not store.agent_notifications()
                assert [ref.id for ref in store.branch_refs() if ref.id == row.watch_id] == [row.watch_id]
            finally:
                await loop.close()
    finally:
        store.close()


@pytest.mark.asyncio
async def test_watch_dispatch_blocked_authorization_overlap_and_transitions(tmp_path):
    import threading
    from contextlib import ExitStack

    from tests.support.fake_backend import FakeBackend, ScriptedTurn
    from zeta.protocol.types import TextContent
    from zeta.providers.completion import owned_completion
    from zeta.watch.dispatch import WatchClaim
    from zeta.watch.input import result_message

    home = tmp_path / "home"
    opened = await asyncio.to_thread(SessionManager(home).create, provider="codex", model="offline", cwd=tmp_path)
    store = opened.store
    root = current_owner(home, opened.metadata.session_id)
    assert root is not None
    owner = WatchOwner(root)
    in_flight_checked = False

    class OverlapBackend(FakeBackend):
        @owned_completion
        async def complete(self, messages, tool_schemas):
            nonlocal in_flight_checked
            # While the committed watch is in-flight, overlapping reconcile emits no wake
            # and a duplicate commit for the same result_id is refused.
            await dispatch.reconcile()
            assert dispatch.ready is None and wakes == [watch_id, watch_id]
            with owner.open(store._storage_lease) as ledger:
                [row] = ledger.records(lambda item: item.watch_id == watch_id)
            with pytest.raises(ValueError, match="already committed"):
                await dispatch.commit(WatchClaim(row, result_message(watch_id, evidence)),
                                      ("codex", "offline"), store.conversation_generation)
            in_flight_checked = True
            async for event in FakeBackend.complete.__wrapped__(self, messages, tool_schemas):
                yield event

    backend = OverlapBackend([ScriptedTurn(content=[TextContent("delivered once")])])
    loop, dispatch = await _fake_watch_loop(store, owner, backend)
    try:
        wakes = _record_watch_wakes(dispatch.flow)
        watch_id, evidence = _fixture_result(store, owner)
        await dispatch.reconcile()
        assert dispatch.ready == watch_id and wakes == [watch_id]

        auth_entered = threading.Event()
        release_auth = threading.Event()
        block_auth = True

        def gated_authorize(_row):
            if block_auth:
                auth_entered.set()
                assert release_auth.wait(hang_guard()), "blocked authorization was not released"
            return nullcontext()

        dispatch.prepare = gated_authorize

        async def run_turn():
            return [event async for event in loop.run_notification_turn()]

        # Overlap reconcile while claim() is deterministically blocked in async authorization, then cancel.
        first_turn = asyncio.create_task(run_turn())
        assert await asyncio.to_thread(auth_entered.wait, hang_guard())
        assert dispatch.ready is None
        await dispatch.reconcile()
        await dispatch.reconcile()
        assert dispatch.ready is None and wakes == [watch_id], "blocked authorization exposed a duplicate wake"

        first_turn.cancel()
        release_auth.set()
        with pytest.raises(asyncio.CancelledError):
            await await_or_fail(first_turn, what="cancelled watch turn")
        assert not backend.calls
        assert dispatch.ready is None and not loop.schedule_notification_turn(), "cancelled claim triggered a busy turn"

        # Reconcile after cancellation re-signals once.
        block_auth = False
        await dispatch.reconcile()
        assert dispatch.ready == watch_id and wakes == [watch_id, watch_id]

        # Overlap reconcile again during a successful claim -> in-flight -> settled transition.
        auth_entered.clear()
        release_auth.clear()
        block_auth = True
        second_turn = asyncio.create_task(run_turn())
        assert await asyncio.to_thread(auth_entered.wait, hang_guard())
        assert dispatch.ready is None
        await dispatch.reconcile()
        assert dispatch.ready is None and wakes == [watch_id, watch_id], "overlapping reconcile woke during claim"

        block_auth = False
        release_auth.set()
        await await_or_fail(second_turn, what="released watch turn")
        assert in_flight_checked and len(backend.calls) == 1
        assert dispatch.ready is None and not loop.schedule_notification_turn()
        await dispatch.reconcile()
        with ExitStack() as scope:
            assert await dispatch.claim(scope) is None
        assert [ref.id for ref in store.branch_refs() if ref.id == watch_id] == [watch_id]
        assert dispatch.ready is None and wakes == [watch_id, watch_id] and not loop.schedule_notification_turn()
    finally:
        await loop.close()
        store.close()


@pytest.mark.asyncio
async def test_committed_watch_input_leaves_no_wake_after_its_turn(tmp_path, monkeypatch):
    from tests.support.fake_backend import FakeBackend, ScriptedTurn
    from zeta.core.store._step_delivery import AdmittedWatchInput
    from zeta.protocol.types import TextContent
    from zeta.runtime.loop.agent import AgentLoop
    from zeta.skills import SkillCatalog
    from zeta.watch.input import result_message

    home = tmp_path / "home"
    manager = SessionManager(home)
    opened = await asyncio.to_thread(manager.create, provider="codex", model="offline", cwd=tmp_path)
    sid = opened.metadata.session_id
    root = current_owner(home, sid)
    assert root is not None
    owner = WatchOwner(root)
    with opened.store as store:
        watch_id, evidence = _fixture_result(store, owner)
        data = {
            "kind": "watch_result", "origin": "notification", "result_id": watch_id,
            "owner": {"session_id": sid, "incarnation_id": root.source_incarnation_id, "run_id": None},
            "scope": {"principal": "fixture"}, "result": evidence,
        }
        await store.commit_delivery_input(AdmittedWatchInput(
            data, result_message(watch_id, evidence), ("codex", "offline"), store.conversation_generation, nullcontext,
        ))
    reopened = await asyncio.to_thread(manager.open, sid)
    store = reopened.store
    backend = FakeBackend([ScriptedTurn(content=[TextContent("delivered")])])
    backend.provider, backend.model = "codex", "offline"
    loop = AgentLoop(backend, store, skill_catalog=SkillCatalog.empty(), skip_mcp_mount=True)
    # test-contract: seam grant the owner its one fixture result, without GitHub I/O.
    monkeypatch.setattr(WatchService, "prepare", lambda service, row: nullcontext() if row.watch_id == watch_id else None)
    try:
        # Real activation seeds the wake and starts the runtime watch dispatch for the committed input.
        await await_or_fail(loop.activate(), what="activate the watch owner")
        flow = loop.step_delivery
        assert flow is not None and flow.watch_dispatch is not None
        await await_or_fail(flow.watch_dispatch.reconcile(), what="admit the committed watch input")
        # The idle-wake admission activation makes while the watch input is pending (a cold open races it).
        assert (await flow.admit_terminal("idle_wake")).pending
        assert flow.watch_dispatch.ready == watch_id and loop.schedule_notification_turn()
        [event async for event in loop.run_notification_turn()]
        assert len(backend.calls) == 1
        # A watch-only turn clears no edge, so a wake seeded from the watch input must not outlive it:
        # the next frontend wake check would start an empty provider turn.
        assert loop.notification_system_message() is None, "a delivered watch input left a stale wake"
        assert not loop.schedule_notification_turn()
    finally:
        await loop.close()
        store.close()
