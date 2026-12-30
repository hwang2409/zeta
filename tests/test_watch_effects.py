"""Protected watch seam with fixture-only GitHub issuance and an isolated owner."""

import asyncio
from contextlib import ExitStack

import pytest

from tests.test_watch_authority import ATTEMPT, PR, PR_GRANT, RUN_GRANT, Provider
from zeta.agent.pending_delivery import StepDeliveryFlow
from zeta.core.session import SessionManager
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
