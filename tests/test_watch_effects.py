"""Protected watch seam with fixture-only GitHub issuance and an isolated owner."""

import asyncio
from contextlib import ExitStack

import pytest

from tests.support.owned import hang_guard
from tests.test_watch_authority import ATTEMPT, PR, PR_GRANT, RUN_GRANT, Provider
from zeta.agent.pending_delivery import StepDeliveryFlow
from zeta.core.session import SessionManager
from zeta.core.store._history_index import HistoryIndex
from zeta.core.store._history_rebuild import join_history_index
from zeta.session_incarnation import current_owner
from zeta.watch.authority import WatchAccessRefused
from zeta.watch.collector import WatchCollector
from zeta.watch.dispatch import WatchDispatch
from zeta.watch.effects import WatchEffects
from zeta.watch.ledger import new_operation_id
from zeta.watch.reader import list_watches
from zeta.watch.references import WatchOwner
from zeta.watch.service import WatchAccess, WatchService

PR_SPEC = {"selector": "pr_checks", "repo": PR.repo, "pr": PR.pr, "head": PR.head}
RUN_SPEC = {"selector": "gh_run", "repo": ATTEMPT.repo, "run_id": ATTEMPT.run_id, "attempt": ATTEMPT.attempt}


@pytest.mark.asyncio
@pytest.mark.parametrize(("selector", "spec", "grant"), [(PR, PR_SPEC, PR_GRANT), (ATTEMPT, RUN_SPEC, RUN_GRANT)])
async def test_same_grant_renewal_and_replay(tmp_path, selector, spec, grant):
    home = tmp_path / "home"
    manager = SessionManager(home)
    provider = Provider(grant)
    opened = await asyncio.to_thread(manager.create, provider="codex", model="offline", cwd=tmp_path)
    with opened.store as store:
        sid = store.session_id
        owner = WatchOwner(await asyncio.to_thread(current_owner, home, sid))
        effects = WatchEffects(lambda target, exact: provider.issuer if (target, exact) == (owner, selector) else None)
        access = WatchAccess.for_owner(sid, None)
        offline = WatchService(store._storage_lease, owner, access)
        with pytest.raises(WatchAccessRefused):
            await asyncio.to_thread(offline.register, new_operation_id(), spec)
        service = WatchService(store._storage_lease, owner, access, effects)
        (row,) = await asyncio.to_thread(service.register, new_operation_id(), spec)
        assert row.binding["github"] == grant.binding()
        with pytest.raises(WatchAccessRefused):
            await asyncio.to_thread(service.register, new_operation_id(), RUN_SPEC if selector == PR else PR_SPEC)
        assert provider.issued == 1
        assert await list_watches(store, sid, None) == ()
        hints = []
        collector = WatchCollector(store._storage_lease, hints.append, effects)
        try:
            if selector == PR:
                await asyncio.to_thread(collector.step, clock=lambda: provider.now)
                assert not hints
                [pending] = await list_watches(store, sid, None, effects=effects)
                assert pending["state"] == "pending" and "result" not in pending
                provider.force_classic_404 = True
                [unknown] = await list_watches(store, sid, None, effects=effects)
                assert unknown["state"] == "required_contexts_unknown" and "result" not in unknown
                provider.force_classic_404 = False
            provider.now += 120
            provider.ready = True
            await asyncio.to_thread(collector.step, clock=lambda: provider.now)
            assert hints == [owner] and provider.issued == 2
        finally:
            await asyncio.to_thread(collector.close)

    # Reopen the same durable owner with a fresh issuer (no saved reader or mint).
    provider = Provider(grant)
    provider.ready = True
    wakes = []
    opened = await asyncio.to_thread(manager.open, sid)
    with opened.store as store:
        flow = StepDeliveryFlow(store, wake_sink=wakes.append)
        service = WatchService(store._storage_lease, owner, access, effects)
        dispatch = WatchDispatch(owner, store._storage_lease, flow, service.prepare)
        assert not await dispatch.reconcile()
        assert wakes == ["notification"]
        [projected] = await list_watches(store, sid, None, effects=effects)
        assert projected["watch_id"] == row.watch_id and projected["state"] == "awaiting_admission"
        assert projected["result"]["head_sha"] == PR.head

        removed = provider.permissions.pop("checks" if selector == PR else "actions")
        assert await list_watches(store, sid, None, effects=effects) == ()
        with ExitStack() as scope:
            assert await dispatch.claim(scope) is None
        await dispatch.reconcile()
        assert wakes == ["notification"] and not store.delivery_fold.watch_results

        provider.permissions["checks" if selector == PR else "actions"] = removed
        await dispatch.reconcile()
        assert wakes == ["notification", "notification"]
        with ExitStack() as scope:
            claim = await dispatch.claim(scope)
            assert claim is not None and claim.row.watch_id == row.watch_id
            await dispatch.commit(claim, ("codex", "offline"), store.conversation_generation)
        with ExitStack() as scope:
            replay = await dispatch.claim(scope)
            assert replay is not None and replay.row == claim.row and replay.route == ("codex", "offline")
            guard = await dispatch.authorize_claim(replay)
            provider.issuer.invalidate()
            with pytest.raises(WatchAccessRefused), guard:
                pytest.fail("an invalidated proof authorized replay")
        assert set(store.delivery_fold.watch_results) == {row.watch_id}
        [accepted] = await list_watches(store, sid, None, effects=effects)
        assert accepted["result_id"] == row.watch_id and accepted["result"] == projected["result"]


@pytest.mark.asyncio
@pytest.mark.parametrize(("selector", "spec", "grant"), [(PR, PR_SPEC, PR_GRANT), (ATTEMPT, RUN_SPEC, RUN_GRANT)])
async def test_invalidation_during_provider_read_drops_effects(tmp_path, selector, spec, grant):
    home = tmp_path / "home"
    provider = Provider(grant)
    provider.ready = True
    opened = await asyncio.to_thread(SessionManager(home).create, provider="codex", model="offline", cwd=tmp_path)
    with opened.store as store:
        sid = store.session_id
        owner = WatchOwner(await asyncio.to_thread(current_owner, home, sid))
        effects = WatchEffects(lambda target, exact: provider.issuer if (target, exact) == (owner, selector) else None)
        lease = store._storage_lease
        service = WatchService(lease, owner, WatchAccess.for_owner(sid, None), effects)
        (row,) = await asyncio.to_thread(service.register, new_operation_id(), spec)
        hints, wakes = [], []
        collector = WatchCollector(lease, hints.append, effects)
        flow = StepDeliveryFlow(store, wake_sink=wakes.append)
        dispatch = WatchDispatch(owner, lease, flow, service.prepare)

        def invalidate(_):
            provider.issuer.invalidate()
            provider.on_evidence = None

        try:
            provider.on_evidence = invalidate
            await asyncio.to_thread(collector.step, clock=lambda: provider.now)
            with owner.open(lease) as ledger:
                assert ledger.records(lambda _: True) == (row,)
            await dispatch.reconcile()
            assert hints == wakes == [] and not store.delivery_fold.watch_results

            provider.now += 120
            await asyncio.to_thread(collector.step, clock=lambda: provider.now)
            assert hints == [owner]
            provider.on_evidence = invalidate
            assert await list_watches(store, sid, None, effects=effects) == ()
            provider.on_evidence = invalidate
            await dispatch.reconcile()
            assert dispatch.ready is None and not wakes and not store.delivery_fold.watch_results
        finally:
            await asyncio.to_thread(collector.close)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["policy_hold", "grant_denied"])
async def test_denied_pending_watch_keeps_child_parked(tmp_path, failure):
    import json

    from tests.support.fake_backend import FakeBackend, ScriptedTurn
    from tests.support.owned import await_or_fail
    from zeta.agent import run_consumer
    from zeta.agent.child_run_owner import ChildRunTransitionOwner
    from zeta.agent.explicit_finish import owned_work_descriptions
    from zeta.core.store import ConversationStore
    from zeta.protocol.types import StreamEventType, TextContent
    from zeta.runtime.loop.agent import AgentLoop
    from zeta.skills import SkillCatalog
    from zeta.watch.runtime import RuntimeWatches

    home = tmp_path / "home"
    opened = await asyncio.to_thread(SessionManager(home).create, provider="codex", model="offline", cwd=tmp_path)
    sid = opened.metadata.session_id
    run_id = f"{sid}:1"
    grandchild_handle = f"{run_id}:1"
    child_store = await asyncio.to_thread(
        lambda: ConversationStore(opened.store.session_dir / "agents", session_id="1"),
    )
    grandchild_store = await asyncio.to_thread(
        lambda: ConversationStore(child_store.session_dir / "agents", session_id="1"),
    )
    await asyncio.to_thread(
        child_store.start_agent_lifecycle,
        handle=run_id, started_at="2026-01-01T00:00:00+00:00",
        depth=1, agent_type="worker", description="watch owner", model="offline",
    )
    await asyncio.to_thread(
        grandchild_store.start_agent_lifecycle,
        handle=grandchild_handle, started_at="2026-01-01T00:00:00+00:00",
        depth=2, agent_type="worker", description="grandchild", model="offline",
    )
    root = await asyncio.to_thread(current_owner, home, sid)
    assert root is not None
    owner = WatchOwner(root, run_id)
    provider = Provider(PR_GRANT)
    effects = WatchEffects(lambda target, exact: provider.issuer if (target, exact) == (owner, PR) else None)
    backend = FakeBackend([
        ScriptedTurn(content=[TextContent("waiting on pr checks")]),
        ScriptedTurn(content=[TextContent("resumed after terminal watch")]),
    ])
    child_loop = AgentLoop(
        backend, child_store, skill_catalog=SkillCatalog.empty(),
        skip_mcp_mount=True, agent_depth=1, agent_instance_id=run_id,
    )
    watches: RuntimeWatches | None = None
    hints: list[WatchOwner] = []
    collector = WatchCollector(child_store._storage_lease, hints.append, effects)
    consumer_task: asyncio.Task[dict[str, object]] | None = None
    try:
        child_loop.explicit_finish = True
        child_loop._child_run_owner = ChildRunTransitionOwner(
            child_store, "call-1", explicit_finish=True,
        )
        child_loop._child_run_owner.run_id = run_id
        child_loop._background_owner.conversation_channel.register_loop(run_id)
        flow = await child_loop._ensure_step_delivery()
        if child_loop._runtime_watches is not None:
            await child_loop._runtime_watches.close()
        wakes: list[str] = []
        real_wake_consumer = child_loop._wake_consumer

        def tracked_wake_consumer() -> None:
            wakes.append("consumer")
            real_wake_consumer()

        watches = RuntimeWatches(
            flow, sid, run_id, tracked_wake_consumer,
            on_change=child_loop._background_owner.watch_changed, effects=effects,
        )
        child_loop._runtime_watches = watches
        await watches.start()
        dispatch = flow.watch_dispatch
        assert dispatch is not None

        [registered] = await watches.action({"action": "register", "spec": PR_SPEC})
        watch_id = registered["watch_id"]
        assert registered["state"] == "pending" and watches.pending_count == 1

        parked = asyncio.Event()

        async def idle_wait(wait, timeout):
            parked.set()
            await wait()
            return True

        async def consume_child(loop, prompt, *, origin, notification_turn=False, harness_notice_message=None, **_kw):
            if notification_turn:
                events = loop.run_notification_turn()
            elif harness_notice_message is not None:
                events = loop.run_harness_notice_turn(harness_notice_message)
            else:
                events = loop.run_turn(prompt, origin=origin)
            text = ""
            async for event in events:
                if event.type is StreamEventType.TURN_END and event.message is not None:
                    text = "".join(b.text for b in event.message.content if isinstance(b, TextContent))
            if notification_turn:
                return {"content": [{"type": "text", "text": text}],
                        "explicitFinishReport": {"status": "completed", "summary": text}}
            return {"content": [{"type": "text", "text": text}], "structuredContent": {"status": "running"}}

        consumer_task = asyncio.create_task(run_consumer.consume_run(
            consume_child, child_loop, "watch pr checks",
            child_store=child_store, tool_call_id="call-1", idle_wait=idle_wait,
        ))
        await await_or_fail(parked.wait(), what="child parked on pending watch")
        assert child_store.agent_lifecycle()["state"] == "parked"
        assert child_store.agent_lifecycle()["parked_count"] == 1
        assert owned_work_descriptions(child_loop) == ("watch",)
        assert len(backend.calls) == 1

        # Hold policy or deny grant: presentation reflects denial, ownership stays parked.
        removed = None
        if failure == "policy_hold":
            provider.force_classic_404 = True
            [unknown] = await list_watches(child_store, sid, run_id, effects=effects)
            assert unknown["watch_id"] == watch_id and unknown["state"] == "required_contexts_unknown"
        else:
            removed = provider.permissions.pop("checks")
            assert await list_watches(child_store, sid, run_id, effects=effects) == ()

        requests_before = len(provider.requests)
        wakes.clear()
        await watches._reconcile(dispatch)
        assert watches.pending_count == 1
        assert len(provider.requests) == requests_before, "pending count fetched provider during reconcile"
        assert dispatch.ready is None and not wakes
        assert child_store.agent_lifecycle()["state"] == "parked"
        assert child_store.agent_lifecycle()["parked_count"] == 1
        assert len(backend.calls) == 1

        # Registering and canceling another watch must keep the denied pending watch counted without provider calls.
        parked.clear()
        [child_row] = await watches.action({"action": "register", "spec": {"selector": "child", "handle": grandchild_handle}})
        assert watches.pending_count == 2
        assert len(provider.requests) == requests_before, "register pending count fetched provider"
        await await_or_fail(parked.wait(), what="parked count updated after register")
        assert child_store.agent_lifecycle()["state"] == "parked"
        assert child_store.agent_lifecycle()["parked_count"] == 2
        parked.clear()
        await watches.action({"action": "cancel", "watch_id": child_row["watch_id"]})
        assert watches.pending_count == 1
        assert len(provider.requests) == requests_before, "cancel pending count fetched provider"
        await await_or_fail(parked.wait(), what="parked count updated after cancel")
        assert child_store.agent_lifecycle()["state"] == "parked"
        assert child_store.agent_lifecycle()["parked_count"] == 1
        assert len(backend.calls) == 1

        # Collector step during denial/policy hold must not settle, hint, or unpark.
        await asyncio.to_thread(collector.step, clock=lambda: provider.now)
        assert not hints and watches.pending_count == 1 and dispatch.ready is None
        assert child_store.agent_lifecycle()["state"] == "parked"
        assert len(backend.calls) == 1

        # Recover policy/grant and settle terminal result: same parked child wakes and consumes it.
        if failure == "policy_hold":
            provider.force_classic_404 = False
        else:
            assert removed is not None
            provider.permissions["checks"] = removed
        provider.now += 120
        provider.ready = True
        await asyncio.to_thread(collector.step, clock=lambda: provider.now)
        assert hints == [owner]
        await watches._reconcile(dispatch)
        assert watches.pending_count == 0 and dispatch.ready == watch_id

        result = await await_or_fail(consumer_task, what="parked child resumed on terminal watch")
        assert result["explicitFinishReport"]["status"] == "completed"
        assert len(backend.calls) == 2
        assert set(child_store.delivery_fold.watch_results) == {watch_id}
        second_messages, _ = backend.calls[1]
        [singleton] = [m for m in second_messages if m.metadata.get("zeta.step_delivery")]
        start, body, end = singleton.content[0].text.splitlines()
        assert (start, end) == ("[zeta] watch result: <watch_result>", "</watch_result>")
        assert json.loads(body)["result_id"] == watch_id
    finally:
        if consumer_task is not None and not consumer_task.done():
            consumer_task.cancel()
            await asyncio.wait_for(asyncio.gather(consumer_task, return_exceptions=True), hang_guard())
        await asyncio.to_thread(collector.close)
        if watches is not None:
            await watches.close()
        await child_loop.close()
        grandchild_store.close()
        child_store.close()
        opened.store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(("selector", "spec", "grant"), [(PR, PR_SPEC, PR_GRANT), (ATTEMPT, RUN_SPEC, RUN_GRANT)])
@pytest.mark.parametrize("surface", ["serve", "tui"])
async def test_revocation_before_deferred_watch_publication_emits_no_protected_facts(
    tmp_path, monkeypatch, selector, spec, grant, surface,
):
    import json
    from types import SimpleNamespace

    from tests.support.fake_backend import FakeBackend, ScriptedTurn
    from zeta.protocol.types import StreamEventType, TextContent
    from zeta.providers.completion import owned_completion
    from zeta.runtime.loop.agent import AgentLoop
    from zeta.server import event_contract
    from zeta.server.handlers import history, history_projection
    from zeta.skills import SkillCatalog
    from zeta.tui.checkpoints import HistoryEntryRenderer
    from zeta.tui.render import project_agent_notification, render_agent_notification
    from zeta.tui.transcript.root_history_source import RootTUIHistorySource

    home = tmp_path / "home"
    opened = await asyncio.to_thread(SessionManager(home).create, provider="codex", model="offline", cwd=tmp_path)
    sid = opened.metadata.session_id
    store = opened.store
    root = await asyncio.to_thread(current_owner, home, sid)
    assert root is not None
    owner = WatchOwner(root)
    provider = Provider(grant)
    provider.ready = True
    effects = WatchEffects(lambda target, exact: provider.issuer if (target, exact) == (owner, selector) else None)
    service = WatchService(store._storage_lease, owner, WatchAccess.for_owner(sid, None), effects)
    (row,) = await asyncio.to_thread(service.register, new_operation_id(), spec)
    collector = WatchCollector(store._storage_lease, effects=effects)
    try:
        await asyncio.to_thread(collector.step, clock=lambda: provider.now)
    finally:
        await asyncio.to_thread(collector.close)

    revoked_before_output = False

    class RevokeDuringProviderBackend(FakeBackend):
        @owned_completion
        async def complete(self, messages, tool_schemas):
            nonlocal revoked_before_output
            # Staged admission already committed and activated; revoke before provider output triggers publication.
            provider.current = False
            provider.issuer.invalidate()
            revoked_before_output = True
            async for event in FakeBackend.complete.__wrapped__(self, messages, tool_schemas):
                yield event

    backend = RevokeDuringProviderBackend([ScriptedTurn(content=[TextContent("handled")])])
    loop = AgentLoop(backend, store, skill_catalog=SkillCatalog.empty(), skip_mcp_mount=True)
    try:
        flow = await loop._ensure_step_delivery()
        dispatch = WatchDispatch(owner, store._storage_lease, flow, service.prepare)
        await dispatch.reconcile()
        assert dispatch.ready == row.watch_id

        events = [event async for event in loop.run_notification_turn()]
        assert revoked_before_output
        assert not [e.error for e in events if e.type is StreamEventType.ERROR]

        # Test the absence of protected fields before checking the new receipt shape.
        [live] = [e for e in events if e.type is StreamEventType.AGENT_NOTIFICATION]
        assert {"scope", "result"}.isdisjoint(live.data), "deferred live notice exposed protected watch facts"
        receipt = {"kind": "watch_result", "origin": "notification", "result_id": row.watch_id, "status": "accepted"}
        assert live.data == {**receipt, "notification_id": row.watch_id, "tui_presented": False}
        assert event_contract.notification_payload(live.data) == live.data
        rendered = render_agent_notification(live)
        assert rendered is not None and rendered.plain == f"watch {row.watch_id} · accepted"

        entry = store.entry(next(ref for ref in store.branch_refs() if ref.id == row.watch_id))
        raw = entry.data["watch_input"]
        assert entry.type == "message"
        assert event_contract.notification_payload(raw) == receipt

        # The model got the full admitted singleton once, and only current authorized reads recover evidence.
        [(messages, _)] = backend.calls
        [singleton] = [m for m in messages if m.metadata.get("zeta.step_delivery")]
        start, body, end = singleton.content[0].text.splitlines()
        assert (start, end) == ("[zeta] watch result: <watch_result>", "</watch_result>")
        assert raw["result"]["head_sha"] == PR.head
        assert json.loads(body) == {"result_id": row.watch_id, "result": raw["result"]}
        assert set(store.delivery_fold.watch_results) == {row.watch_id}
        assert await list_watches(store, sid, None, effects=effects) == ()
        provider.current = True
        [projected] = await list_watches(store, sid, None, effects=effects)
        assert projected["result_id"] == row.watch_id and projected["result"] == raw["result"]

        provider.current = False
        provider.issuer.invalidate()
        # Ack and TUI presentation can both refer to the committed input. Neither
        # may produce a second card, even when markers are on other pages.
        assert any(
            ref.type == "notification_ack" and store.entry(ref).data["notification_id"] == entry.id
            for ref in store.branch_refs()
        )
        assert len(await store.mark_agent_notifications_presented_to_tui_async([entry.id, entry.id])) == 1
        assert await store.mark_agent_notifications_presented_to_tui_async([entry.id]) == []

        # Reopen the persisted store and walk real cursor boundaries.
        assert await asyncio.to_thread(join_history_index, store)
        await loop.close()
        store.close()
        reopened = await asyncio.to_thread(SessionManager(home).open, sid)
        monkeypatch.setattr(HistoryIndex, "PAGE_LIMIT", 3)
        with reopened.store as persisted:
            assert await asyncio.to_thread(join_history_index, persisted)
            if surface == "serve":
                options = {"include_delivery_id": False, "fidelity": True, "content_read": True}
                replayed = []
                offset = 0
                while offset is not None:
                    page = history._forward_history_request(
                        SimpleNamespace(opened=reopened), {"offset": offset},
                        served_turn_end=False, **options,
                    )
                    replayed.extend(page["messages"])
                    next_offset = page["next_offset"]
                    assert next_offset is None or next_offset > offset
                    offset = next_offset
                assert [r["notification"] for r in replayed if r.get("notification")] == [receipt], (
                    "persisted serve history must contain exactly one accepted watch receipt"
                )
                assert "handled" in json.dumps(replayed)
                assert [r["id"] for r in replayed if r.get("id") == entry.id] == [entry.id]
                projection = history_projection.history_projection(persisted)
                fallback, _ = history.page_history(projection, 0, **options)
                assert [r["notification"] for r in fallback["messages"] if r.get("notification")] == [receipt]

                before, validator = None, history._MISSING_VALIDATOR
                backward_rows = []
                while True:
                    page, *_ = history._indexed_backward_history(
                        persisted, before, validator, served_turn_end=False,
                        approval_origin=False, delivery_policy=False, window_budget=False,
                        notification_context=False, terminal_association=False, **options,
                    )
                    backward_rows[:0] = page["messages"]
                    next_before = page["next_before"]
                    if next_before is None:
                        break
                    assert before is None or next_before < before
                    before, validator = next_before, page["history_validator"]
                assert backward_rows == replayed
            else:
                source = RootTUIHistorySource(persisted)
                replayed = []
                cursor = None
                while True:
                    page = await source.page(cursor)
                    replayed[:0] = [unit.value for unit in page.units]
                    if page.older is None:
                        break
                    assert cursor is None or int(page.older.value) < int(cursor.value)
                    cursor = page.older
                assert cursor is not None
                assert [e.data for e in replayed if e.data.get("kind") == "watch_result"] == [receipt], (
                    "indexed TUI replay must contain exactly one accepted watch receipt"
                )
                [replay_entry] = [e for e in replayed if e.id == entry.id]
                assert replay_entry.message is None
                cards = []
                replay = HistoryEntryRenderer(
                    tuple(replayed), presenter=SimpleNamespace(project_agent_notification=project_agent_notification),
                    print_unit=lambda card, **_: cards.append(card), print_user=lambda _: None,
                    print_system=lambda _: None, provider=None, offer_retry=False,
                )
                for item in replayed:
                    replay.render(item)
                assert [card.plain for card in cards] == [rendered.plain, "handled"]
                assert not await source.search("<watch_result>")
            assert not any(fact in repr(replayed) for fact in (
                PR.head, grant.repository, grant.issuer, "<watch_result>", "watch_route",
            ))
    finally:
        await loop.close()
        store.close()
