"""Joined role input guard and exact watch handoff through both frontends."""

from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack, nullcontext
from dataclasses import replace
from types import SimpleNamespace

import httpx
import pytest

from tests.support.account_homes import build_account_home
from tests.support.fake_backend import FakeBackend, ScriptedTurn
from tests.support.owned import await_or_fail, owned_app
from tests.support.replay_transport import connect_replay, negotiate
from tests.support.role_host import bind_role
from tests.support.sockets import short_socket_path
from tests.support.storage_homes import initialize_storage_home
from tests.test_watch_authority import ATTEMPT, RUN_GRANT, Provider
from zeta import durable_roles
from zeta.accounts import AccountId
from zeta.agent.pending_delivery import DeliveryPublications, StepDeliveryFlow
from zeta.attention_records import AttentionStore
from zeta.cli.main import build_parser
from zeta.core.session import SessionManager
from zeta.core.session_files import SessionError
from zeta.core.store import ConversationStore
from zeta.core.store._step_delivery import AdmittedWatchInput
from zeta.durable_roles import RoleBusy, RoleError, RoleRef, canonical_refs, claim_role
from zeta.protocol.types import TextContent
from zeta.runtime.role_resume import RoleResume, RoleSwitch
from zeta.server.server import ZetaServer
from zeta.session_incarnation import current_owner
from zeta.tui.bootstrap import create_app
from zeta.tui.loop_errors import start_prompt_during_activation
from zeta.watch.effects import WatchEffects
from zeta.watch.input import result_message
from zeta.watch.ledger import Ledger, TransferDestination, new_operation_id
from zeta.watch.references import WatchOwner, pending_watches
from zeta.watch.service import WatchService

pytest_plugins = ("tests.support.socket_fixtures",)
pytestmark = [pytest.mark.platform, pytest.mark.asyncio]
MODEL = "gpt-5.6-sol"
ROLE = "a" * 32


@pytest.mark.parametrize("surface", ["tui", "serve"])
@pytest.mark.parametrize("scenario", [
    "joined-input", "malformed-tail", "authorized-handoff", "oversized-handoff",
    "pending-handoff", "unacknowledged-handoff",
])
async def test_role_switch_validates_joined_original(tmp_path, monkeypatch, surface, scenario):
    home = tmp_path / "isolated"
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(tmp_path)
    initialize_storage_home(home)
    account = AccountId("codex", "fixture")
    await asyncio.to_thread(build_account_home, home, [account], defaults=[account], available=[account])
    manager = await asyncio.to_thread(SessionManager, home)
    registry = manager.project_registry
    assert registry is not None
    project = (await asyncio.to_thread(registry.create_project, "role fixture", "runtime", tmp_path)).project_id

    async def create():
        opened = await asyncio.to_thread(manager.create, provider="codex", model=MODEL, cwd=tmp_path, project_id=project)
        with opened.store:
            return opened.metadata.session_id

    source, target, third = await create(), await create(), await create()
    grant_path = scenario.endswith("-handoff")
    oversized = scenario == "oversized-handoff"
    pending = scenario == "pending-handoff"
    unacknowledged = scenario == "unacknowledged-handoff"
    permit_item = True

    def permit(root, item):
        return root in (source, target, third) and (item is None or grant_path and permit_item)

    def adopt():
        with claim_role(registry, project, ROLE) as claim:
            claim.switch(expected=None, switch_id="b" * 32, new_root=source, refs=(), permit=permit)
            return claim.read()

    def pointer():
        with claim_role(registry, project, ROLE) as claim:
            return claim.read()

    old = await asyncio.to_thread(adopt)
    switch = RoleSwitch(old, "c" * 32, ())

    owner = current_owner(home, source)
    assert owner is not None
    target_owner = current_owner(home, target)
    assert target_owner is not None
    from_provider, to_provider = Provider(RUN_GRANT), Provider(RUN_GRANT)
    wrong_provider = Provider(replace(RUN_GRANT, issuer="other-managed-reader"))
    to_grant = to_provider
    third_owner = current_owner(home, third)
    assert third_owner is not None

    def evidence(request):
        path = request.url.path
        run = f"/actions/runs/{ATTEMPT.run_id}/attempts/{ATTEMPT.attempt}"
        if oversized and path.endswith(f"{run}/jobs"):
            [job] = to_provider.evidence(run + "/jobs")["jobs"]
            jobs = [dict(job, id=i + 1, name="\\" * 256) for i in range(40)]
            return httpx.Response(200, json={"total_count": len(jobs), "jobs": jobs})
        if pending and path.endswith(run):
            return httpx.Response(200, json=dict(to_provider.evidence(run), status="in_progress"))
        return None

    to_provider.on_evidence = evidence

    def resolve(candidate, selector):
        if candidate == WatchOwner(owner) and selector == ATTEMPT:
            return from_provider.issuer
        return None

    def resolve_reference(audience, selector):
        if (audience.project, audience.role, selector) != (project, ROLE, ATTEMPT):
            return None
        if (audience.generation, audience.owner) == (1, WatchOwner(owner)) and audience.action == "transfer":
            return from_provider.issuer
        if (audience.generation, audience.owner) == (2, WatchOwner(target_owner)):
            return to_grant.issuer
        if (audience.generation, audience.owner, audience.action) == (3, WatchOwner(third_owner), "receipt"):
            return to_provider.issuer
        return None

    effects = WatchEffects(resolve, resolve_reference) if grant_path else None
    origin = RoleResume(project, ROLE, source, permit, watch_effects=effects)
    successor = RoleResume(project, ROLE, target, permit, switch, watch_effects=effects)
    spec = {"selector": "gh_run", "repo": ATTEMPT.repo, "run_id": ATTEMPT.run_id, "attempt": ATTEMPT.attempt}
    result = {**spec, "head_sha": "a" * 40, "conclusion": "failure", "first_failing_test": "unavailable", "jobs": []}
    scope = {"principal": "host", "audience": "host_owner", "github": RUN_GRANT.binding()}

    def stage_ledger(store):
        with WatchOwner(owner, None).open(store._storage_lease) as ledger:
            ids = []
            for index in range(2):
                row, = ledger.register(new_operation_id(), (spec,), scope, publish_refs=lambda _: None)
                if index == 0 or not grant_path:
                    assert ledger.settle(row, result)
                ids.append(row.watch_id)
            return ids

    backends = []
    acknowledged = asyncio.Event()
    transferred_ack = asyncio.Event()
    target_ready = asyncio.Event()
    terminal = asyncio.Event()
    loop = asyncio.get_running_loop()
    real_settle = Ledger.settle

    def observe_settle(ledger, row, result, **kwargs):
        settled = real_settle(ledger, row, result, **kwargs)
        if settled and row.destination is not None:
            loop.call_soon_threadsafe(terminal.set)
        return settled
    real_ack = ConversationStore.acknowledge_staged_delivery

    def backend(*args, **kwargs):
        fake = FakeBackend([ScriptedTurn(content=[TextContent("original-owner-output" if not backends else "destination-output")])])
        fake.provider, fake.model = "codex", MODEL
        backends.append(fake)
        return fake, MODEL

    # test-contract: seam offline provider with real request assembly and dispatch.
    monkeypatch.setattr("zeta.tui.app.build_backend", backend)

    async def resume(stack, binding, *, refusal=None):
        if surface == "tui":
            args = build_parser().parse_args(["--resume", binding.root_id, "--provider", "codex"])
            if refusal is not None:
                with pytest.raises(SessionError, match=refusal):
                    app = await asyncio.to_thread(create_app, bind_role(monkeypatch, binding, args))
                    await stack.enter_async_context(owned_app(app))
                return None
            app = await asyncio.to_thread(create_app, bind_role(monkeypatch, binding, args))
            await stack.enter_async_context(owned_app(app))
            await await_or_fail(start_prompt_during_activation(app, SimpleNamespace(), None), what="activate TUI role")
            return app
        server = await asyncio.to_thread(
            ZetaServer, home=home, cwd=tmp_path, socket_path=short_socket_path(home),
            backend_factory=backend, **bind_role(monkeypatch, binding, {}),
        )
        stack.push_async_callback(server.close)
        await server.start()
        client = await connect_replay(server, "unix")
        stack.push_async_callback(client.close)
        hello = await negotiate(client, extra=("child_runs", "watch_v1"), protocol_version="1.2")
        if grant_path:
            assert "watch_v1" in hello["result"]["capabilities"]["features"], hello
        reply = await await_or_fail(client.request(2, "resume", {"session_id": binding.root_id}), what="Unix role resume")
        if refusal is not None:
            assert "error" in reply and refusal in str(reply["error"]), reply
        else:
            assert "error" not in reply, reply
        return client

    if scenario == "malformed-tail":
        path = home / "sessions" / source / "conversation.jsonl"
        original = path.read_bytes() + b'{"type":'
        path.write_bytes(original)
        async with AsyncExitStack() as stack:
            await resume(stack, successor, refusal="role_busy")
        assert await asyncio.to_thread(pointer) == old
        assert path.read_bytes() == original
        assert not backends

        # Same-root activation still uses the ordinary writable recovery path.
        async with AsyncExitStack() as stack:
            await resume(stack, origin)
        assert await asyncio.to_thread(pointer) == old
        assert path.read_bytes() != original
        assert all(not fake.calls for fake in backends)
        return

    writer = (await asyncio.to_thread(manager.open, source)).store
    with writer:
        accepted, unaccepted = await asyncio.to_thread(stage_ledger, writer)
        data = {
            "kind": "watch_result", "origin": "notification", "result_id": accepted,
            "owner": {"session_id": source, "incarnation_id": owner.source_incarnation_id, "run_id": None},
            "scope": scope, "result": result,
        }
        await writer.commit_delivery_input(AdmittedWatchInput(
            data, result_message(accepted, result), ("codex", MODEL), writer.conversation_generation, nullcontext,
        ))
        if grant_path:
            seq = writer.delivery_fold.watch_results[accepted].seq
            receipt = RoleRef("watch_receipt", source, accepted, owner.source_incarnation_id, seq)
            transfer = RoleRef("watch_transfer", source, unaccepted, owner.source_incarnation_id)
            attention = AttentionStore(home / "sessions" / source, writer_epoch=writer.observed_storage_epoch)
            item = await asyncio.to_thread(
                attention.request, session_id=source, project_id=project, entry_id=None, entry_seq=None,
                title="ordinary reference", why="retained across role switches",
            )
            ordinary = RoleRef("attention", source, item.id)
            switch = RoleSwitch(old, "c" * 32, (ordinary, receipt, transfer))
            successor = replace(successor, switch=switch)
        # An independent activation may not read the fold until the old writer joins.
        with pytest.raises(RoleBusy, match="role source or target is busy"):
            await asyncio.to_thread(successor.open, manager, None)
        assert await asyncio.to_thread(pointer) == old

    async with AsyncExitStack() as stack:
        await resume(stack, successor, refusal="role_busy")
    assert await asyncio.to_thread(pointer) == old
    denied = RoleResume(project, ROLE, target, lambda root, item: root == target and item is None, switch)
    async with AsyncExitStack() as stack:
        await resume(stack, denied, refusal="role reference unavailable")
    assert await asyncio.to_thread(pointer) == old
    assert not backends

    def fixture_grant(service, row):
        return nullcontext() if service.owner.root == owner and service.owner.run is None and row.watch_id == accepted else None

    async def observe_ack(store, prompt_id, notification_ids):
        if unacknowledged and store.session_id == target and unaccepted in notification_ids:
            transferred_ack.set()
            return DeliveryPublications()
        publications = await real_ack(store, prompt_id, notification_ids)
        if store.session_id == source and accepted in notification_ids:
            acknowledged.set()
        if store.session_id == target and unaccepted in notification_ids:
            transferred_ack.set()
        return publications

    # test-contract: seam grant the original principal exactly one fixture result, without GitHub I/O.
    if not grant_path:
        monkeypatch.setattr(WatchService, "prepare", fixture_grant)
    # test-contract: seam observe acknowledgment only after the real durable mutation.
    monkeypatch.setattr(ConversationStore, "acknowledge_staged_delivery", observe_ack)
    # test-contract: seam observe the collector's real ledger CAS, including no-result settlement.
    monkeypatch.setattr(Ledger, "settle", observe_settle)
    async with AsyncExitStack() as stack:
        peer = await resume(stack, origin)
        if surface == "tui":
            await await_or_fail(peer._consume_turn("", notification=True), what="TUI dispatches original committed row")
        else:
            await await_or_fail(peer.event("agent_end", {"session_id": source}), what="Unix watch turn joined")
        await await_or_fail(acknowledged.wait(), what="provider evidence acknowledges original input")
    assert [sum("<watch_result>" in str(message.content) for message in messages)
            for fake in backends for messages, _ in fake.calls] == [1]
    assert backends[0].request_bytes[0].count(b"<watch_result>") == 1

    async with AsyncExitStack() as stack:
        await resume(stack, origin)
    assert [len(fake.calls) for fake in backends] == [1, 0]
    if grant_path:
        to_grant = wrong_provider
        async with AsyncExitStack() as stack:
            await resume(stack, successor, refusal="role reference unavailable")
        assert await asyncio.to_thread(pointer) == old
        to_grant = to_provider

        publish = durable_roles.atomic_publish_file

        def interrupt_cas(fd, name, data, **kwargs):
            if name == "durable_roles.json":
                raise RoleError("role reference unavailable")
            publish(fd, name, data, **kwargs)

        # test-contract: seam stop the role CAS after the transfer ledger is durable.
        with monkeypatch.context() as interrupted:
            interrupted.setattr(durable_roles, "atomic_publish_file", interrupt_cas)
            async with AsyncExitStack() as stack:
                await resume(stack, successor, refusal="role reference unavailable")
        assert await asyncio.to_thread(pointer) == old
        async with AsyncExitStack() as stack:
            different = replace(successor, switch=RoleSwitch(old, "d" * 32, ()))
            await resume(stack, different, refusal="role reference unavailable")
        assert await asyncio.to_thread(pointer) == old
        assert [len(fake.calls) for fake in backends] == [1, 0]

        wake = StepDeliveryFlow.wake_watch_admission

        def observe_ready(flow):
            wake(flow)
            if flow.store.session_id == target:
                target_ready.set()

        # test-contract: seam observe the actual admission wake after collector commit.
        monkeypatch.setattr(StepDeliveryFlow, "wake_watch_admission", observe_ready)

        async def receipts(peer, request_id, root=target):
            if surface == "tui":
                return await await_or_fail(peer.slash_watch("list"), what="TUI receipt read")
            reply = await await_or_fail(peer.request(request_id, "watch", {"action": "list", "session_id": root}),
                                        what="Unix receipt read")
            return reply["result"]["watches"]

        visible = "watch dispatched by previous role owner" if surface == "tui" else [{"state": "dispatched"}]
        hidden = "no watches" if surface == "tui" else []

        async def consume_transfer(peer):
            await await_or_fail(target_ready.wait(), what="destination collected the transferred watch")
            if surface == "tui":
                await await_or_fail(peer._consume_turn("", notification=True), what="TUI dispatches transferred watch")
            else:
                await await_or_fail(peer.event("agent_end", {"session_id": target}), what="Unix transferred turn joined")
            await await_or_fail(transferred_ack.wait(), what="destination reached acknowledgment")

        async with AsyncExitStack() as stack:
            peer = await resume(stack, successor)
            if oversized:
                await await_or_fail(terminal.wait(), what="destination committed oversized terminal evidence")
            elif not pending:
                await consume_transfer(peer)
            if scenario == "authorized-handoff":
                assert await receipts(peer, 3) == visible
                to_provider.current = False
                assert await receipts(peer, 4) == hidden
                to_provider.current = True
                permit_item = False
                assert await receipts(peer, 5) == hidden
                permit_item = True
                assert await receipts(peer, 6) == visible

        def source_row():
            with WatchOwner(owner).open(manager._storage_lease) as ledger:
                row, = ledger.records(lambda item: item.watch_id == unaccepted)
                return row

        saved = await asyncio.to_thread(source_row)
        assert saved.destination == TransferDestination(project, ROLE, 1, switch.switch_id, target,
                                                        target_owner.source_incarnation_id)
        if oversized:
            assert saved.state == "settled" and saved.result is None and saved.admission == "watch_evidence_too_large"
        elif pending:
            assert saved.state == "pending" and saved.result is None
        else:
            assert saved.state == "settled" and saved.result is not None
        with (await asyncio.to_thread(manager.open, target)).store as store:
            assert set(store.delivery_fold.watch_results) == (set() if oversized or pending else {unaccepted})
            assert (unaccepted in store.delivery_fold.staged_watch_inputs) == unacknowledged

        current = await asyncio.to_thread(pointer)
        assert current is not None and current.current_root == target and current.generation == 2
        next_switch = RoleSwitch(current, "e" * 32, (ordinary, receipt))
        third_binding = replace(successor, root_id=third, switch=next_switch)
        if pending or unacknowledged:
            refusal = "role_busy" if unacknowledged else "role reference unavailable"
            for refs in (next_switch.refs, current.handoff.refs):
                async with AsyncExitStack() as stack:
                    await resume(stack, replace(third_binding, switch=replace(next_switch, refs=refs)), refusal=refusal)
                assert await asyncio.to_thread(pointer) == current
                assert await asyncio.to_thread(source_row) == saved
            return

        # The exact A→B CAS retry resumes B without dispatching again.
        async with AsyncExitStack() as stack:
            peer = await resume(stack, successor)
            assert await receipts(peer, 3) == visible
            if surface == "serve":
                history = await await_or_fail(peer.request(4, "session_history", {"session_id": target}),
                                              what="Unix successor history")
                assert "original-owner-output" not in str(history)
                assert accepted not in str(history) and "acme/widget" not in str(history)
        assert await asyncio.to_thread(pointer) == current
        assert [len(fake.calls) for fake in backends] == [1, 0, int(not oversized), 0]
        if not oversized:
            assert accepted.encode() not in backends[2].request_bytes[0]
            assert b"original-owner-output" not in backends[2].request_bytes[0]
            assert backends[2].request_bytes[0].count(b"<watch_result>") == 1

        async with AsyncExitStack() as stack:
            drops_ordinary = replace(third_binding, switch=replace(next_switch, refs=(receipt,)))
            await resume(stack, drops_ordinary, refusal="replacement would drop carried references")
        assert await asyncio.to_thread(pointer) == current
        for binding in (third_binding, third_binding, replace(third_binding, switch=None)):
            async with AsyncExitStack() as stack:
                peer = await resume(stack, binding)
                assert await receipts(peer, 3, root=third) == visible
            committed = await asyncio.to_thread(pointer)
            assert committed is not None and (committed.current_root, committed.generation) == (third, 3)
            assert committed.handoff.refs == canonical_refs((ordinary, receipt))
        async with AsyncExitStack() as stack:
            await resume(stack, successor, refusal="role CAS conflict")
        assert await asyncio.to_thread(pointer) == committed
        assert [len(fake.calls) for fake in backends] == [1, 0, int(not oversized), 0, 0, 0, 0]
        assert await asyncio.to_thread(source_row) == saved
        assert not await asyncio.to_thread(lambda: list(pending_watches(manager._storage_lease, source)))
        original, destination, last = ((home / "sessions" / root / "conversation.jsonl").read_bytes()
                                       for root in (source, target, third))
        assert original.count(b'"watch_input":') == 1
        assert destination.count(b'"watch_input":') == int(not oversized)
        assert accepted.encode() not in destination and unaccepted.encode() not in original
        assert all(secret not in last for secret in (
            accepted.encode(), unaccepted.encode(), b"original-owner-output", b"destination-output", b"acme/widget",
        ))
        return

    for _ in range(2):
        async with AsyncExitStack() as stack:
            await resume(stack, successor)
    current = await asyncio.to_thread(pointer)
    assert current is not None and current.current_root == target and current.generation == 2
    assert [len(fake.calls) for fake in backends] == [1, 0, 0, 0]

    for root, expected in [(source, {accepted}), (target, set())]:
        with (await asyncio.to_thread(manager.open, root)).store as store:
            assert set(store.delivery_fold.watch_results) == expected
            assert not store.delivery_fold.staged_watch_inputs
            assert not store.delivery_fold.active_notifications.keys() & {accepted, unaccepted}
    assert (home / "sessions" / source / "conversation.jsonl").read_bytes().count(b'"watch_input":') == 1
    assert unaccepted.encode() not in (home / "sessions" / target / "conversation.jsonl").read_bytes()

    def pending_result():
        with WatchOwner(owner, None).open(manager._storage_lease) as ledger:
            [row] = ledger.records(lambda item: item.watch_id == unaccepted)
            return row.result

    assert await asyncio.to_thread(pending_result) == result
