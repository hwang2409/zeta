"""Role ownership through real TUI resume and the Unix serve controller."""

from __future__ import annotations

import asyncio
import json
from contextlib import AsyncExitStack, ExitStack
from dataclasses import replace
from types import SimpleNamespace

import pytest

import zeta.durable_roles as role_store
from tests.support.account_homes import build_account_home
from tests.support.fake_backend import FakeBackend
from tests.support.owned import await_or_fail, owned_app
from tests.support.replay_transport import connect_replay, negotiate
from tests.support.sockets import short_socket_path
from tests.support.storage_homes import initialize_storage_home
from zeta.accounts import AccountId
from zeta.agent import run_consumer, runner
from zeta.cli.main import build_parser
from zeta.core.session import SessionManager
from zeta.core.session_execution import RUNTIME_LEASE_NAME, SessionOwnedError
from zeta.durable_roles import RoleBusy, RoleRef, claim_role
from zeta.runtime.loop import AgentLoop
from zeta.runtime.role_resume import RoleResume, RoleSwitch
from zeta.server.server import ZetaServer
from zeta.skills import SkillCatalog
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
            return claim.switch(expected=None, switch_id="b" * 32, new_root=source, refs=(ref,), permit=permit)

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
            app = await asyncio.to_thread(create_app, args, role_resume=config)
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
            backend_factory=backend, role_resume=config,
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
