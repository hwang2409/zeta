"""Role ownership through real TUI resume and the Unix serve controller."""

from __future__ import annotations

import asyncio
import json
import threading
from contextlib import AsyncExitStack, ExitStack
from dataclasses import replace
from types import SimpleNamespace

import httpx
import pytest

import zeta.durable_roles as role_store
from tests.support.account_homes import build_account_home
from tests.support.fake_backend import FakeBackend
from tests.support.owned import await_or_fail, hang_guard, owned_app
from tests.support.replay_transport import connect_replay, negotiate
from tests.support.role_host import bind_role
from tests.support.sockets import short_socket_path
from tests.support.storage_homes import initialize_storage_home
from zeta.accounts import AccountId, AccountStore
from zeta.accounts.static import StaticCredentials
from zeta.agent import run_consumer, runner
from zeta.attention_replies import AttentionReplies
from zeta.cli.main import build_parser
from zeta.core.session import SessionManager
from zeta.core.session_execution import RUNTIME_LEASE_NAME, SessionOwnedError
from zeta.durable_roles import RoleBusy, RoleRef, claim_role
from zeta.memory.auto import AutoMemoryConfig
from zeta.memory.reconciliation_state import ReconciliationState
from zeta.project_inbox_sent import SentMessageTracker
from zeta.protocol.types import (
    Message,
    MessageOrigin,
    MessageRole,
    TextContent,
    with_message_origin,
)
from zeta.runtime.loop import AgentLoop
from zeta.runtime.role_resume import RoleResume, RoleSwitch
from zeta.server.server import ZetaServer
from zeta.skills import SkillCatalog
from zeta.storage_format import open_writer
from zeta.tui.bootstrap import build_backend as real_tui_build_backend
from zeta.tui.bootstrap import create_app
from zeta.tui.loop_errors import start_prompt_during_activation

pytest_plugins = ("tests.support.socket_fixtures",)
pytestmark = [pytest.mark.platform, pytest.mark.asyncio]
ROLE = "a" * 32
MODEL = "gpt-5.6-sol"


def backend(*args, **kwargs):
    fake = FakeBackend([])
    fake.model, fake.provider = MODEL, "codex"
    return fake, MODEL


@pytest.mark.parametrize(("surface", "outcome"), [
    ("tui", "resume"), ("serve", "resume"),
    ("tui", "failed-activation"), ("serve", "failed-activation"), ("tui", "cancelled-activation"),
])
async def test_frontend_role_claim(tmp_path, monkeypatch, surface, outcome):
    fail = outcome == "failed-activation"
    cancel = outcome == "cancelled-activation"
    home = tmp_path / "isolated"
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(tmp_path)
    initialize_storage_home(home)
    account = AccountId("codex", "fixture")
    await asyncio.to_thread(build_account_home, home, [account], defaults=[account], available=[account])
    manager = await asyncio.to_thread(SessionManager, home)
    registry = await asyncio.to_thread(lambda: manager.project_registry)
    project = (await asyncio.to_thread(registry.create_project, "role fixture", "runtime", tmp_path)).project_id
    seen = asyncio.Queue()
    release = asyncio.Event()
    joined = asyncio.Event()
    in_activation = asyncio.Event()
    settle = asyncio.Event()
    child_joining = asyncio.Event()

    pause_join = False

    async def consume(_consume, child, prompt, **kwargs):
        seen.put_nowait(child.agent_instance_id)
        try:
            await await_or_fail(release.wait(), what="child runs until closed")
        finally:
            if pause_join:
                child_joining.set()
                await await_or_fail(settle.wait(), what="allow child cancellation to settle")
            joined.set()

    # test-contract: seam no network provider; keep the real recovery and runtime lifecycle.
    monkeypatch.setattr(run_consumer, "consume_run", consume)
    monkeypatch.setattr("zeta.tui.app.build_backend", backend)
    monkeypatch.setattr("zeta.agent.resume_child.resolve_child_backend", lambda *a, **kw: (backend()[0], None))

    async def create():
        return await asyncio.to_thread(manager.create, provider="codex", model=MODEL, cwd=tmp_path, project_id=project)

    original = await create()
    source = original.metadata.session_id
    with original.store:
        parent = AgentLoop(backend()[0], original.store, skill_catalog=SkillCatalog.empty())
        try:
            run = await runner.spawn_child(parent, agent_type="general", task="original job", cwd=None)
            assert await await_or_fail(seen.get(), what="original child starts") == run
        finally:
            await parent.close()
    joined.clear()
    staged = await create()
    root = staged.metadata.session_id
    staged.store.close()
    ref = RoleRef("child", source, run)

    def permit(root_id, item):
        return root_id in {source, root} and (item is None or item == ref)

    def read():
        with claim_role(registry, project, ROLE) as claim:
            return claim.read()

    def adopt():
        with claim_role(registry, project, ROLE) as claim:
            claim.switch(expected=None, switch_id="b" * 32, new_root=source, refs=(ref,), permit=permit)
            return claim.read()

    old = await asyncio.to_thread(adopt)
    binding = RoleResume(project, ROLE, root, permit, RoleSwitch(old, "c" * 32, (ref,)))
    # A busy original must veto before CAS, even when its owner is in this process.
    busy = await asyncio.to_thread(manager.open, source)
    with busy.store, pytest.raises(RoleBusy):
        await asyncio.to_thread(binding.open, manager, None)
    assert await asyncio.to_thread(read) == old

    def epoch(session_id):
        lock = home / "sessions" / session_id / RUNTIME_LEASE_NAME
        return json.loads(lock.read_text())["execution_epoch"]

    commit_epochs = {}
    publish = role_store.atomic_publish_file

    def capture_commit(*args, **kwargs):
        for session_id in (source, root):
            commit_epochs[session_id] = epoch(session_id)
        assert all(commit_epochs.values())
        publish(*args, **kwargs)

    # test-contract: seam record the real execution incarnations at the CAS.
    monkeypatch.setattr(role_store, "atomic_publish_file", capture_commit)

    async def exclude():
        with pytest.raises(RoleBusy):
            await asyncio.to_thread(read)
        for session_id in (source, root):
            with ExitStack() as stores, pytest.raises(SessionOwnedError):
                stores.enter_context((await asyncio.to_thread(manager.open, session_id)).store)

    # Fail only after the original child has activated, with the role and both
    # roots still excluded. Failed startup must close that child before release.
    activate = AgentLoop._activate_project_inbox

    async def activate_inbox(loop):
        if loop.store.session_id == root:
            await exclude()
            assert await asyncio.to_thread(epoch, source) == commit_epochs[source]
            assert loop.store.execution_lease.epoch == commit_epochs[root]
            if fail or cancel:
                assert await await_or_fail(seen.get(), what="child starts before activation completes") == run
                in_activation.set()
                if cancel:
                    await await_or_fail(release.wait(), what="cancel activation before ingress")
                raise ValueError("fixture activation failure")
        await activate(loop)

    # test-contract: seam pause after original child activation but before root ingress.
    monkeypatch.setattr(AgentLoop, "_activate_project_inbox", activate_inbox)

    async def resume(frontend, config, *, fails=False, cancelled=False):
        if surface == "tui":
            args = build_parser().parse_args(["--resume", root, "--provider", "codex"])
            app = await asyncio.to_thread(create_app, bind_role(monkeypatch, config, args))
            await frontend.enter_async_context(owned_app(app))
            if cancelled:
                async with asyncio.TaskGroup() as group:
                    task = group.create_task(app.run())
                    await await_or_fail(in_activation.wait(), what="TUI activates original child")
                    task.cancel()
                assert task.cancelled()
            elif fails:
                with pytest.raises(ValueError, match="fixture activation failure"):
                    await await_or_fail(app.run(), what="TUI fails activation and closes")
            else:
                activation, _, _ = await start_prompt_during_activation(app, SimpleNamespace(), None)
                await await_or_fail(activation, what="TUI activation")
            return app
        server = await asyncio.to_thread(
            ZetaServer, home=home, cwd=tmp_path, socket_path=short_socket_path(home),
            backend_factory=backend, **bind_role(monkeypatch, config, {}),
        )
        frontend.push_async_callback(server.close)
        await server.start()
        client = await connect_replay(server, "unix")
        frontend.push_async_callback(client.close)
        await negotiate(client)
        result = await client.request(2, "resume", {"session_id": root})
        if fails:
            assert "error" in result, result
        else:
            assert "error" not in result, result
            joined_result = await client.request(3, "resume", {"session_id": root})
            assert "error" not in joined_result, joined_result
        return server

    try:
        async with AsyncExitStack() as frontend:
            owner = await resume(frontend, binding, fails=fail, cancelled=cancel)
            if not (fail or cancel):
                assert await await_or_fail(seen.get(), what="role child recovered") == run
                assert seen.empty()  # live resume does not boot a second scheduler
                await exclude()
                pause_join = True
                close = asyncio.create_task(owner.close())
                try:
                    await await_or_fail(child_joining.wait(), what="child cleanup still owns original source")
                    assert not close.done()
                    await exclude()
                finally:
                    settle.set()
                    await await_or_fail(close, what="frontend joins child before releasing claim")
            else:
                assert joined.is_set()
                assert (await asyncio.to_thread(read)).current_root == root
        assert joined.is_set()
        committed = await asyncio.to_thread(read)
        assert (committed.current_root, committed.generation, committed.handoff.refs) == (root, 2, (ref,))
        if fail or cancel:
            # test-contract: seam remove the activation fault for a real cold retry.
            monkeypatch.setattr(AgentLoop, "_activate_project_inbox", activate)
            async with AsyncExitStack() as frontend:
                await resume(frontend, replace(binding, switch=None))
                assert await await_or_fail(seen.get(), what="cold retry recovers original child") == run
            assert await asyncio.to_thread(read) == committed
    finally:
        release.set()


@pytest.mark.parametrize("surface", ["tui", "serve"])
@pytest.mark.parametrize("stage", ["attention-recovery", "inbox-scanner", "auto-memory"])
async def test_activation_offload_cancel_joins_before_claim_release(tmp_path, monkeypatch, surface, stage):
    home = tmp_path / "isolated"
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(tmp_path)
    initialize_storage_home(home)
    account = AccountId("codex", "fixture")
    await asyncio.to_thread(build_account_home, home, [account], defaults=[account], available=[account])
    manager = await asyncio.to_thread(SessionManager, home)
    registry = await asyncio.to_thread(lambda: manager.project_registry)
    project = (await asyncio.to_thread(registry.create_project, "role fixture", "runtime", tmp_path)).project_id
    # test-contract: seam no network provider; keep the real activation and claim lifecycle.
    monkeypatch.setattr("zeta.tui.app.build_backend", backend)

    opened = await asyncio.to_thread(
        manager.create, provider="codex", model=MODEL, cwd=tmp_path, project_id=project,
    )
    root = opened.metadata.session_id
    opened.store.close()
    if stage == "attention-recovery":
        (home / "sessions" / root / "attention").mkdir(mode=0o700)

    def permit(root_id, item):
        return root_id == root and item is None

    def read():
        with claim_role(registry, project, ROLE) as claim:
            return claim.read()

    def adopt():
        with claim_role(registry, project, ROLE) as claim:
            claim.switch(expected=None, switch_id="b" * 32, new_root=root, refs=(), permit=permit)
            return claim.read()

    committed = await asyncio.to_thread(adopt)
    binding = RoleResume(project, ROLE, root, permit)

    async def exclude():
        with pytest.raises(RoleBusy):
            await asyncio.to_thread(read)
        with ExitStack() as stores, pytest.raises(SessionOwnedError):
            stores.enter_context((await asyncio.to_thread(manager.open, root)).store)

    event_loop = asyncio.get_running_loop()
    entered = asyncio.Event()
    release_writer = threading.Event()
    writer_exited = threading.Event()
    writer_saw_busy = False
    armed = True

    if stage == "auto-memory":
        position = home / "sessions" / root / "memory-reconcile.json"
        with open_writer(home) as lease:
            state = ReconciliationState(
                position, project_id=project, session_id=root, storage_lease=lease,
                diagnostics_path=home / "logs" / "memory-reconciliation.jsonl",
            )
            state.record_scanner_failure(seq=1, cause="fixture scanner failure", occurred_at="2026-01-01T00:00:00Z")
        orig_publish = ReconciliationState._publish
        activation_parked = asyncio.Event()
        memory = None
        orig_inbox = AgentLoop._activate_project_inbox

        async def gated_inbox(loop):
            nonlocal memory
            if armed and loop.store.session_id == root:
                memory = loop.memory_reconciler
                assert memory is not None
                await asyncio.wait_for(activation_parked.wait(), timeout=hang_guard(20))
            await orig_inbox(loop)

        # test-contract: seam intercept only the actual startup scanner-state publication.
        def gated_publish(self, reason):
            nonlocal armed, writer_saw_busy
            if armed and self.path == position and reason == "transcript-scan-recovered":
                armed = False
                event_loop.call_soon_threadsafe(entered.set)
                try:
                    assert release_writer.wait(hang_guard(30)), "memory writer barrier timed out"
                    try:
                        read()
                    except RoleBusy:
                        writer_saw_busy = True
                    return orig_publish(self, reason)
                finally:
                    writer_exited.set()
            return orig_publish(self, reason)

        # test-contract: seam hold a real scanner-state publication; park activation before ingress.
        monkeypatch.setattr(ReconciliationState, "_publish", gated_publish)
        # test-contract: seam park the shared activation before ingress.
        monkeypatch.setattr(AgentLoop, "_activate_project_inbox", gated_inbox)
        monkeypatch.setattr(
            "zeta.runtime.composition.AutoMemoryConfig",
            lambda **kw: AutoMemoryConfig(**kw, shutdown_grace_seconds=0.05),
        )
    elif stage == "attention-recovery":
        orig_recover = AttentionReplies.recover

        def gated_recover(self):
            nonlocal armed, writer_saw_busy
            if armed and self.source_session_id == root:
                armed = False
                event_loop.call_soon_threadsafe(entered.set)
                try:
                    assert release_writer.wait(hang_guard(20)), "attention recovery barrier timed out"
                    try:
                        read()
                    except RoleBusy:
                        writer_saw_busy = True
                    return orig_recover(self)
                finally:
                    writer_exited.set()
            return orig_recover(self)

        # test-contract: seam pause the real attention recovery offload during activation.
        monkeypatch.setattr(AttentionReplies, "recover", gated_recover)
    else:
        orig_reconcile = SentMessageTracker.reconcile

        def gated_reconcile(self, receipts):
            nonlocal armed, writer_saw_busy
            if armed and self.session_id == root:
                armed = False
                event_loop.call_soon_threadsafe(entered.set)
                try:
                    assert release_writer.wait(hang_guard(20)), "inbox scanner reconcile barrier timed out"
                    try:
                        read()
                    except RoleBusy:
                        writer_saw_busy = True
                    return orig_reconcile(self, receipts)
                finally:
                    writer_exited.set()
            return orig_reconcile(self, receipts)

        # test-contract: seam pause the real inbox scanner bootstrap offload during activation.
        monkeypatch.setattr(SentMessageTracker, "reconcile", gated_reconcile)

    async def wait_cancelled(activation):
        async with asyncio.timeout(hang_guard(10)):
            while not (activation.cancelling() or activation.done()):
                await asyncio.sleep(0)
        for _ in range(5):
            await asyncio.sleep(0)

    async def assert_shutdown_excludes(activation, close_task):
        await await_or_fail(wait_cancelled(activation), what=f"cancel reaches {surface} activation")
        assert not writer_exited.is_set()
        if stage == "auto-memory":
            assert memory is not None
            worker = memory._worker_task
            assert worker is not None
            # Observe actual cancellation at the end of grace, not the start of close.
            await await_or_fail(wait_cancelled(worker), what="memory grace expires")
            # Give detached shutdown a bounded chance to finish while the writer stays held.
            await asyncio.wait({close_task}, timeout=hang_guard(10))
            try:
                await asyncio.to_thread(read)
            except RoleBusy:
                pass
            else:
                pytest.fail("competing role claim succeeded while the startup memory writer was held past grace")
        else:
            assert not activation.done()
        assert not close_task.done()
        await exclude()

    try:
        if surface == "tui":
            args = build_parser().parse_args(["--resume", root, "--provider", "codex"])
            app = await asyncio.to_thread(create_app, bind_role(monkeypatch, binding, args))
            async with owned_app(app) as owner:
                owner.release_with(release_writer.set)
                run_task = owner.task(asyncio.create_task(app.run()))
                await await_or_fail(entered.wait(), what=f"TUI enters {stage}")
                # test-contract: seam observe the role activation task receiving cancel.
                activation = app.loop._role_activation
                assert activation is not None
                run_task.cancel()
                close_task = owner.task(asyncio.create_task(app.close()))
                await assert_shutdown_excludes(activation, close_task)
                release_writer.set()
                await await_or_fail(asyncio.gather(run_task, return_exceptions=True), what="TUI run stops")
                await await_or_fail(close_task, what="TUI close finishes after writer exit")
                assert run_task.cancelled()
                assert writer_exited.is_set()
                assert writer_saw_busy
        else:
            server = await asyncio.to_thread(
                ZetaServer, home=home, cwd=tmp_path, socket_path=short_socket_path(home),
                backend_factory=backend, **bind_role(monkeypatch, binding, {}),
            )
            await server.start()
            client = await connect_replay(server, "unix")
            resume_task: asyncio.Task[object] | None = None
            close_task = None
            try:
                await negotiate(client)
                resume_task = asyncio.create_task(client.request(2, "resume", {"session_id": root}))
                await await_or_fail(entered.wait(), what=f"serve enters {stage}")
                # test-contract: seam observe the role activation task receiving cancel.
                activation = next(
                    rec.runtime.state.loop._role_activation
                    for rec in server.controllers.records()
                    if rec.runtime.state is not None
                )
                assert activation is not None
                close_task = asyncio.create_task(server.close())
                await assert_shutdown_excludes(activation, close_task)
                release_writer.set()
                await await_or_fail(close_task, what="serve close finishes after writer exit")
                await await_or_fail(asyncio.gather(resume_task, return_exceptions=True), what="serve resume settles")
                assert writer_exited.is_set()
                assert writer_saw_busy
            finally:
                release_writer.set()
                await client.close()
                await await_or_fail(server.close() if close_task is None else close_task, what="serve cleanup")
                if resume_task is not None:
                    if not resume_task.done():
                        resume_task.cancel()
                    await await_or_fail(asyncio.gather(resume_task, return_exceptions=True), what="drain resume task")

        assert await asyncio.to_thread(read) == committed
        if stage == "auto-memory":
            assert json.loads(position.read_text())["reason"] == "transcript-scan-recovered"
        # Cold retry on the same frontend must succeed cleanly after release.
        async with AsyncExitStack() as frontend:
            if surface == "tui":
                args = build_parser().parse_args(["--resume", root, "--provider", "codex"])
                app = await asyncio.to_thread(create_app, bind_role(monkeypatch, binding, args))
                await frontend.enter_async_context(owned_app(app))
                activation, _, _ = await start_prompt_during_activation(app, SimpleNamespace(), None)
                await await_or_fail(activation, what="TUI cold retry activation")
                await exclude()
            else:
                server = await asyncio.to_thread(
                    ZetaServer, home=home, cwd=tmp_path, socket_path=short_socket_path(home),
                    backend_factory=backend, **bind_role(monkeypatch, binding, {}),
                )
                frontend.push_async_callback(server.close)
                await server.start()
                client = await connect_replay(server, "unix")
                frontend.push_async_callback(client.close)
                await negotiate(client)
                result = await client.request(2, "resume", {"session_id": root})
                assert "error" not in result, result
                await exclude()
        assert await asyncio.to_thread(read) == committed
    finally:
        release_writer.set()
        if not armed:
            assert await asyncio.to_thread(writer_exited.wait, hang_guard(10)), "writer did not exit during cleanup"


@pytest.mark.parametrize("surface", ["tui", "serve"])
async def test_keyed_memory_provider_rejection_joins_before_claim_release(
    tmp_path, monkeypatch, surface,
):
    home = tmp_path / "isolated"
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.setenv("ZETA_ACCOUNT_HOME", str(home))
    monkeypatch.delenv("ZETA_TEST_SCRIPTED_PROVIDER", raising=False)
    monkeypatch.chdir(tmp_path)
    initialize_storage_home(home)
    mem_model = "openai:fixture/vendor/model"
    mem_account = AccountId("openai", "mem")
    (home / "settings.toml").write_text(
        f'[memory]\nmodel = "{mem_model}"\n\n'
        '[openai.endpoints.fixture]\n'
        'base_url = "https://fixture.invalid/v1"\n'
        'auth = "key"\n'
        'account = "mem"\n'
    )
    codex_account = AccountId("codex", "fixture")
    await asyncio.to_thread(
        build_account_home, home, [codex_account], defaults=[codex_account], available=[codex_account],
    )
    await asyncio.to_thread(
        StaticCredentials(AccountStore(home), mem_account).save, "fixture-memory-key",
    )
    manager = await asyncio.to_thread(SessionManager, home)
    registry = await asyncio.to_thread(lambda: manager.project_registry)
    project = (
        await asyncio.to_thread(
            registry.create_project, "role fixture", "runtime", tmp_path, memory_profile="zeta",
        )
    ).project_id

    real_client = httpx.AsyncClient

    def mock_http(request: httpx.Request) -> httpx.Response:
        if request.url.host == "fixture.invalid" and request.url.path == "/v1/chat/completions":
            return httpx.Response(401, json={"error": {"message": "unauthorized"}})
        return httpx.Response(404)

    # test-contract: seam keep real OpenAI-compat memory and codex backends over mock HTTP.
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kw: real_client(**{**kw, "transport": httpx.MockTransport(mock_http)}),
    )
    monkeypatch.setattr("zeta.tui.app.build_backend", real_tui_build_backend)
    monkeypatch.setattr(
        "zeta.runtime.composition.AutoMemoryConfig",
        lambda **kw: AutoMemoryConfig(**kw, shutdown_grace_seconds=0.05),
    )

    opened = await asyncio.to_thread(
        manager.create, provider="codex", model=MODEL, cwd=tmp_path, project_id=project,
    )
    root = opened.metadata.session_id
    with opened.store:
        await asyncio.to_thread(
            opened.store.append_message,
            with_message_origin(
                Message(MessageRole.USER, [TextContent("remember this role memory note")]),
                MessageOrigin.USER,
            ),
        )
        await asyncio.to_thread(
            opened.store.append_message,
            Message(MessageRole.ASSISTANT, [TextContent("noted for project memory")]),
        )

    def permit(root_id, item):
        return root_id == root and item is None

    def read():
        with claim_role(registry, project, ROLE) as claim:
            return claim.read()

    def adopt():
        with claim_role(registry, project, ROLE) as claim:
            claim.switch(expected=None, switch_id="b" * 32, new_root=root, refs=(), permit=permit)
            return claim.read()

    committed = await asyncio.to_thread(adopt)
    binding = RoleResume(project, ROLE, root, permit)

    async def exclude():
        with pytest.raises(RoleBusy):
            await asyncio.to_thread(read)
        with ExitStack() as stores, pytest.raises(SessionOwnedError):
            stores.enter_context((await asyncio.to_thread(manager.open, root)).store)

    event_loop = asyncio.get_running_loop()
    entered = asyncio.Event()
    release_writer = threading.Event()
    writer_exited = threading.Event()
    writer_saw_busy = False
    armed = True
    orig_reject = StaticCredentials.reject

    # test-contract: seam hold the real local rejection write on the keyed memory account.
    def gated_reject(self, key):
        nonlocal armed, writer_saw_busy
        if armed and self.account == mem_account:
            armed = False
            event_loop.call_soon_threadsafe(entered.set)
            try:
                assert release_writer.wait(hang_guard(30)), "provider rejection barrier timed out"
                try:
                    read()
                except RoleBusy:
                    writer_saw_busy = True
                return orig_reject(self, key)
            finally:
                writer_exited.set()
        return orig_reject(self, key)

    monkeypatch.setattr(StaticCredentials, "reject", gated_reject)

    async def wait_cancelled(task):
        async with asyncio.timeout(hang_guard(10)):
            while not (task.cancelling() or task.done()):
                await asyncio.sleep(0)
        for _ in range(5):
            await asyncio.sleep(0)

    async def assert_shutdown_excludes(memory, close_task):
        assert memory is not None
        worker = memory._worker_task
        assert worker is not None
        # Observe actual cancellation at the end of memory grace, not start of close.
        await await_or_fail(wait_cancelled(worker), what="memory grace expires")
        # test-contract: latency bounded negative window: close stays pending while the effect is held
        await asyncio.wait({close_task}, timeout=1.0)
        assert not writer_exited.is_set()
        try:
            await asyncio.to_thread(read)
        except RoleBusy:
            pass
        else:
            pytest.fail(
                "competing role claim succeeded while the keyed memory provider rejection was held past grace"
            )
        assert not close_task.done()
        await exclude()

    try:
        if surface == "tui":
            args = build_parser().parse_args(["--resume", root, "--provider", "codex"])
            app = await asyncio.to_thread(create_app, bind_role(monkeypatch, binding, args))
            async with owned_app(app) as owner:
                owner.release_with(release_writer.set)
                activation, _, _ = await start_prompt_during_activation(app, SimpleNamespace(), None)
                await await_or_fail(activation, what="TUI role activation")
                await await_or_fail(entered.wait(), what="TUI keyed memory enters 401 rejection")
                close_task = owner.task(asyncio.create_task(app.close()))
                await assert_shutdown_excludes(app.loop.memory_reconciler, close_task)
                release_writer.set()
                await await_or_fail(close_task, what="TUI close finishes after provider rejection")
                assert writer_exited.is_set()
                assert writer_saw_busy
        else:
            server = await asyncio.to_thread(
                ZetaServer,
                home=home,
                cwd=tmp_path,
                socket_path=short_socket_path(home),
                **bind_role(monkeypatch, binding, {}),
            )
            await server.start()
            client = await connect_replay(server, "unix")
            close_task = None
            try:
                await negotiate(client)
                result = await client.request(2, "resume", {"session_id": root})
                assert "error" not in result, result
                await await_or_fail(entered.wait(), what="serve keyed memory enters 401 rejection")
                memory = next(
                    rec.runtime.state.loop.memory_reconciler
                    for rec in server.controllers.records()
                    if rec.runtime.state is not None
                )
                close_task = asyncio.create_task(server.close())
                await assert_shutdown_excludes(memory, close_task)
                release_writer.set()
                await await_or_fail(close_task, what="serve close finishes after provider rejection")
                assert writer_exited.is_set()
                assert writer_saw_busy
            finally:
                release_writer.set()
                await client.close()
                await await_or_fail(
                    server.close() if close_task is None else close_task, what="serve cleanup",
                )

        assert await asyncio.to_thread(read) == committed
        assert await asyncio.wait_for(
            asyncio.to_thread(StaticCredentials(AccountStore(home), mem_account).read), hang_guard(),
        ) is None
        # Cold reopen on the same frontend must succeed cleanly after release.
        async with AsyncExitStack() as frontend:
            if surface == "tui":
                args = build_parser().parse_args(["--resume", root, "--provider", "codex"])
                app = await asyncio.to_thread(create_app, bind_role(monkeypatch, binding, args))
                await frontend.enter_async_context(owned_app(app))
                activation, _, _ = await start_prompt_during_activation(app, SimpleNamespace(), None)
                await await_or_fail(activation, what="TUI cold reopen activation")
                await exclude()
            else:
                server = await asyncio.to_thread(
                    ZetaServer,
                    home=home,
                    cwd=tmp_path,
                    socket_path=short_socket_path(home),
                    **bind_role(monkeypatch, binding, {}),
                )
                frontend.push_async_callback(server.close)
                await server.start()
                client = await connect_replay(server, "unix")
                frontend.push_async_callback(client.close)
                await negotiate(client)
                result = await client.request(2, "resume", {"session_id": root})
                assert "error" not in result, result
                await exclude()
        assert await asyncio.to_thread(read) == committed
    finally:
        release_writer.set()
        if not armed:
            assert await asyncio.to_thread(writer_exited.wait, hang_guard(10)), "writer did not exit during cleanup"


@pytest.mark.parametrize("surface", ["tui", "serve"])
async def test_cancelled_transport_diagnostic_write_joins_before_claim_release(
    tmp_path, monkeypatch, surface,
):
    import zeta.providers.stream_diagnostics as stream_diagnostics_module
    from tests.support.credentials import named_account_credentials
    from tests.test_accounts_exhaustion import _codex_token
    from zeta.oauth import OAuthTokens

    home = tmp_path / "isolated"
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.setenv("ZETA_ACCOUNT_HOME", str(home))
    monkeypatch.delenv("ZETA_TEST_SCRIPTED_PROVIDER", raising=False)
    monkeypatch.chdir(tmp_path)
    initialize_storage_home(home)
    codex_account = AccountId("codex", "fixture")
    await asyncio.to_thread(
        build_account_home, home, [codex_account], defaults=[codex_account], available=[codex_account],
    )
    await asyncio.to_thread(
        named_account_credentials(home, "codex", "fixture").save,
        OAuthTokens(_codex_token("fixture"), "refresh", 4_000_000_000),
    )
    manager = await asyncio.to_thread(SessionManager, home)
    registry = await asyncio.to_thread(lambda: manager.project_registry)
    project = (
        await asyncio.to_thread(
            registry.create_project, "role fixture", "runtime", tmp_path,
        )
    ).project_id

    stream_started = asyncio.Event()
    close_entered = asyncio.Event()
    real_client = httpx.AsyncClient
    client_closed = asyncio.Event()
    loop_reports = []
    event_loop = asyncio.get_running_loop()
    previous_handler = event_loop.get_exception_handler()

    class _CloseFailingClient(real_client):
        async def aclose(self):
            await super().aclose()
            if not client_closed.is_set():
                client_closed.set()
                raise RuntimeError("client-close-secret-canary")


    class _CancelledCloseStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            stream_started.set()
            await asyncio.wait_for(asyncio.Event().wait(), hang_guard(30))
            yield b""

        async def aclose(self) -> None:
            close_entered.set()
            try:
                await asyncio.wait_for(asyncio.Event().wait(), hang_guard(30))
            except asyncio.CancelledError:
                raise RuntimeError("transport-close-secret-canary") from None

    def mock_http(_request: httpx.Request) -> httpx.Response:
        if _request.url.path.endswith("/models"):
            return httpx.Response(404)  # the root's model listing refresher; only the turn's stream is held
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_CancelledCloseStream(),
        )

    # test-contract: seam keep real Codex backend and diagnostics path over mock HTTP.
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kw: _CloseFailingClient(**{**kw, "transport": httpx.MockTransport(mock_http)}),
    )
    monkeypatch.setattr("zeta.tui.app.build_backend", real_tui_build_backend)

    opened = await asyncio.to_thread(
        manager.create, provider="codex", model=MODEL, cwd=tmp_path, project_id=project,
    )
    root = opened.metadata.session_id
    opened.store.close()

    def permit(root_id, item):
        return root_id == root and item is None

    def read():
        with claim_role(registry, project, ROLE) as claim:
            return claim.read()

    def adopt():
        with claim_role(registry, project, ROLE) as claim:
            claim.switch(expected=None, switch_id="b" * 32, new_root=root, refs=(), permit=permit)
            return claim.read()

    committed = await asyncio.to_thread(adopt)
    binding = RoleResume(project, ROLE, root, permit)

    async def exclude():
        with pytest.raises(RoleBusy):
            await asyncio.to_thread(read)
        with ExitStack() as stores, pytest.raises(SessionOwnedError):
            stores.enter_context((await asyncio.to_thread(manager.open, root)).store)

    diagnostics_path = home / "logs" / "stream-diagnostics.jsonl"
    entered = asyncio.Event()
    release_writer = threading.Event()
    writer_exited = threading.Event()
    writer_saw_busy = False
    armed = True
    orig_write = stream_diagnostics_module.write_stream_diagnostic

    # test-contract: seam hold the real provider cleanup diagnostic write on the isolated log file.
    def gated_write(path, record, **kwargs):
        nonlocal armed, writer_saw_busy
        if armed and path == diagnostics_path and record.get("type") == "provider_cleanup_failed":
            armed = False
            event_loop.call_soon_threadsafe(entered.set)
            try:
                assert release_writer.wait(hang_guard(30)), "diagnostic writer barrier timed out"
                try:
                    read()
                except RoleBusy:
                    writer_saw_busy = True
                return orig_write(path, record, **kwargs)
            finally:
                writer_exited.set()
        return orig_write(path, record, **kwargs)

    monkeypatch.setattr(stream_diagnostics_module, "write_stream_diagnostic", gated_write)

    async def assert_shutdown_excludes(close_task):
        # test-contract: latency bounded negative window: close stays pending while the effect is held
        await asyncio.wait({close_task}, timeout=0.5)
        assert not writer_exited.is_set()
        try:
            await asyncio.to_thread(read)
        except RoleBusy:
            pass
        else:
            pytest.fail(
                "competing role claim succeeded while the provider cleanup diagnostic write was still held"
            )
        assert not close_task.done()
        await exclude()

    event_loop.set_exception_handler(lambda _loop, context: loop_reports.append(context))
    try:
        if surface == "tui":
            args = build_parser().parse_args(["--resume", root, "--provider", "codex"])
            app = await asyncio.to_thread(create_app, bind_role(monkeypatch, binding, args))
            async with owned_app(app) as owner:
                owner.release_with(release_writer.set)
                activation, _, _ = await start_prompt_during_activation(app, SimpleNamespace(), None)
                await await_or_fail(activation, what="TUI role activation")
                turn_task = owner.task(asyncio.create_task(app._consume_turn("check diagnostics")))
                await await_or_fail(stream_started.wait(), what="TUI enters codex stream")
                turn_task.cancel()
                await await_or_fail(close_entered.wait(), what="TUI enters stream close")
                turn_task.cancel()
                await await_or_fail(asyncio.gather(turn_task, return_exceptions=True), what="TUI turn cancels")
                await await_or_fail(entered.wait(), what="TUI cancelled transport enters diagnostic write")
                close_task = owner.task(asyncio.create_task(app.close()))
                await assert_shutdown_excludes(close_task)
                release_writer.set()
                await await_or_fail(close_task, what="TUI close finishes after diagnostic write")
                assert writer_exited.is_set()
                assert writer_saw_busy
        else:
            server = await asyncio.to_thread(
                ZetaServer,
                home=home,
                cwd=tmp_path,
                socket_path=short_socket_path(home),
                **bind_role(monkeypatch, binding, {}),
            )
            await server.start()
            client = await connect_replay(server, "unix")
            close_task = None
            send_task = None
            try:
                await negotiate(client)
                result = await client.request(2, "resume", {"session_id": root})
                assert "error" not in result, result
                send_task = asyncio.create_task(client.request(3, "send", {"text": "check diagnostics"}))
                await await_or_fail(stream_started.wait(), what="serve enters codex stream")
                abort_result = await client.request(4, "abort", {})
                assert "error" not in abort_result, abort_result
                await await_or_fail(close_entered.wait(), what="serve enters stream close")
                close_task = asyncio.create_task(server.close())
                await await_or_fail(entered.wait(), what="serve cancelled transport enters diagnostic write")
                await assert_shutdown_excludes(close_task)
                release_writer.set()
                await await_or_fail(close_task, what="serve close finishes after diagnostic write")
                await await_or_fail(asyncio.gather(send_task, return_exceptions=True), what="serve send settles")
                assert writer_exited.is_set()
                assert writer_saw_busy
            finally:
                release_writer.set()
                if send_task is not None and not send_task.done():
                    send_task.cancel()
                if send_task is not None:
                    await await_or_fail(asyncio.gather(send_task, return_exceptions=True), what="drain send task")
                await client.close()
                await await_or_fail(
                    server.close() if close_task is None else close_task, what="serve cleanup",
                )

        assert await asyncio.to_thread(read) == committed
        raw_diag = diagnostics_path.read_text(encoding="utf-8")
        assert client_closed.is_set()
        rows = [json.loads(line) for line in raw_diag.splitlines()]
        assert len(rows) == 1, "sealed lease must not persist a client-close diagnostic"
        assert rows[0]["type"] == "provider_cleanup_failed"
        assert len(loop_reports) == 1
        assert loop_reports[0]["exception_type"] == "builtins.RuntimeError"
        assert "client-close-secret-canary" not in repr(loop_reports)
        assert "transport-close-secret-canary" not in raw_diag
        # Cold reopen on the same frontend must succeed cleanly after release.
        async with AsyncExitStack() as frontend:
            if surface == "tui":
                args = build_parser().parse_args(["--resume", root, "--provider", "codex"])
                app = await asyncio.to_thread(create_app, bind_role(monkeypatch, binding, args))
                await frontend.enter_async_context(owned_app(app))
                activation, _, _ = await start_prompt_during_activation(app, SimpleNamespace(), None)
                await await_or_fail(activation, what="TUI cold reopen activation")
                await exclude()
            else:
                server = await asyncio.to_thread(
                    ZetaServer,
                    home=home,
                    cwd=tmp_path,
                    socket_path=short_socket_path(home),
                    **bind_role(monkeypatch, binding, {}),
                )
                frontend.push_async_callback(server.close)
                await server.start()
                client = await connect_replay(server, "unix")
                frontend.push_async_callback(client.close)
                await negotiate(client)
                result = await client.request(2, "resume", {"session_id": root})
                assert "error" not in result, result
                await exclude()
        assert await asyncio.to_thread(read) == committed
    finally:
        event_loop.set_exception_handler(previous_handler)
        release_writer.set()
        if not armed:
            assert await asyncio.to_thread(writer_exited.wait, hang_guard(10)), "writer did not exit during cleanup"
