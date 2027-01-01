"""The lane supervisor keeps one lead per lane over the real role document and lane CAS.

The role root loop is a stand-in that records notices; the spawn is an
idempotent stand-in keyed by operation ID, as `IdempotentSpawnSession` is. The
role document, lane commands, CAS, digest refresh and worktree receipts are real.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
from contextlib import AsyncExitStack
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.support.account_homes import build_account_home
from tests.support.fake_backend import FakeBackend, ScriptedTurn
from tests.support.owned import await_or_fail, hang_guard, owned_app
from tests.support.storage_homes import initialize_storage_home
from zeta.accounts import AccountId
from zeta.agent import run_consumer
from zeta.agent.runner import spawn_child as real_spawn_child
from zeta.cli.main import build_parser
from zeta.core.child_spawn_operation import (
    ChildSpawnLockOrderError,
    ChildSpawnOperation,
    ChildSpawnOperationIdentity,
    ParentGeneration,
)
from zeta.core.session import SessionManager
from zeta.core.session_files import SessionError
from zeta.durable_roles import LaneConflict, RoleConflict, claim_role, host, read_roles
from zeta.durable_roles.lane_commands import (
    EditQueue,
    ReserveLead,
    RetryLead,
    SkipTicket,
)
from zeta.durable_roles.lane_control import (
    LaneCommandError,
    LeadSpawnUnsettled,
    commit_lane,
    run_lane_command,
)
from zeta.durable_roles.lane_supervisor import LaneSupervisor, lead_task
from zeta.durable_roles.recovery import RoleHost
from zeta.protocol.types import (
    StreamEvent,
    StreamEventType,
    ToolCall,
    ToolResult,
)
from zeta.tools.agent.approval import ChildApprovalPolicy
from zeta.tui.bootstrap import create_app
from zeta.tui.render import tool_summary
from zeta.worktrees import Repo
from zeta.worktrees import create as create_worktree

pytestmark = [pytest.mark.platform, pytest.mark.asyncio]
ROLE = "a" * 32
MODEL = "gpt-5.6-sol"


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(cwd), *args], check=True, capture_output=True)


def _worktree(tmp_path: Path, name: str) -> str:
    repo_root = tmp_path / "repo"
    if not repo_root.exists():
        repo_root.mkdir()
        _git(repo_root, "init", "-q", "-b", "main")
        _git(repo_root, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "base")
    receipt = create_worktree(Repo(repo_root), name, branch=f"lane/{name}", base="main", owner="lane test", owner_pid=1)
    return receipt["path"]


@pytest.fixture
async def lanes(tmp_path, monkeypatch):
    home = tmp_path / "home"
    initialize_storage_home(home)
    manager = await asyncio.to_thread(SessionManager, home)
    registry = await asyncio.to_thread(lambda: manager.project_registry)
    project = (await asyncio.to_thread(registry.create_project, "lanes", "lane fixture", tmp_path)).project_id
    opened = await asyncio.to_thread(manager.create, provider="codex", model=MODEL, cwd=tmp_path, project_id=project)
    opened.store.close()
    root = opened.metadata.session_id

    def adopt():
        with claim_role(registry, project, ROLE) as claim:
            claim.switch(expected=None, switch_id="b" * 32, new_root=root, refs=(), permit=host.host_permit)

    await asyncio.to_thread(adopt)
    spawned: dict[str, str] = {}
    gate = {"block": None, "own": False, "admitted": asyncio.Event()}

    async def spawn_child(loop, *, operation_id, **kwargs):
        # Same operation ID, same run: a replay re-binds the run it already started.
        if operation_id not in spawned:
            spawned[operation_id] = f"{loop.store.session_id}:{len(spawned) + 1}"
            spawn_child.requests.append(kwargs)
            gate["admitted"].set()
        if gate["block"] is not None:
            # The spawn owns its operation while it runs, as `IdempotentSpawnSession` does.
            reservation = SimpleNamespace(source_root=loop.store.session_id, operation_id=operation_id)
            owned = await asyncio.to_thread(_hold_spawn, env, reservation) if gate["own"] else None
            try:
                await await_or_fail(gate["block"].wait(), what="crash point")
            finally:
                if owned is not None:
                    await asyncio.to_thread(owned.close)
        return SimpleNamespace(run_id=spawned[operation_id])

    spawn_child.requests = []
    # test-contract: seam the child runtime; the lane CAS, document and digest are real.
    monkeypatch.setattr("zeta.agent.runner.spawn_child", spawn_child)
    worktree = await asyncio.to_thread(_worktree, tmp_path, "lead")
    env = SimpleNamespace(
        registry=registry, project=project, root=root, sessions=manager.sessions_dir, spawned=spawned, manager=manager,
        spawn=spawn_child, gate=gate, worktree=worktree, tmp_path=tmp_path,
    )
    return env


class _RootLoop:
    """The role root loop surface the supervisor reads: store, registry, policy and notices."""

    def __init__(self, env, role_host=None):
        self.project_registry = env.registry
        self.store = SimpleNamespace(
            session_id=env.root, session_dir=env.sessions / env.root,
            delivery_fold=SimpleNamespace(completions_by_child={}),
        )
        self._turn_active = False
        self._lane_notices = ()
        self._lane_supervisor = None
        self._child_recovery_sources = ()
        self.work_changed_sink = None
        self.role_host = role_host
        self.notices: list[str] = []
        self.admitted: list[dict] = []

    def child_model_policy(self):
        def admit(request):
            self.admitted.append(request)
            return SimpleNamespace(error="unknown preset" if request["preset"] == "missing" else None)

        return SimpleNamespace(admit=admit)

    async def _append_turn_message(self, message):
        self.notices.append(message.content[0].text)
        return SimpleNamespace(id=f"n{len(self.notices)}", seq=len(self.notices))

    def _publish_background_event(self, _event):
        pass

    def finish(self, run_id: str, status: str | None) -> None:
        self.store.delivery_fold.completions_by_child[run_id] = SimpleNamespace(
            data={} if status is None else {"report_status": status},
        )


async def _settle(supervisor: LaneSupervisor, what: str) -> None:
    supervisor.poke()
    await await_or_fail(supervisor.settled.wait(), what=what)


def _lane(env):
    [record] = read_roles(env.registry, env.project).values()
    [lane] = record.lanes
    return record, lane


def _create(env, tickets, **args):
    return run_lane_command(
        env.registry, env.sessions, env.project, action="create", role_id=ROLE,
        args={"name": "durable", "worktree": env.worktree, "tickets": list(tickets), **args},
    )


async def _supervise(stack, env, loop, *, interval=None):
    supervisor = LaneSupervisor(loop, env.project, ROLE)
    if interval is not None:
        supervisor.interval = interval
    loop._lane_supervisor = supervisor
    stack.push_async_callback(supervisor.close)
    supervisor.start()
    await await_or_fail(supervisor.settled.wait(), what="first rescan")
    return supervisor


async def test_lead_per_ticket_then_next_ticket_on_done(lanes):
    env = lanes
    row = await asyncio.to_thread(_create, env, ["ZETA-1", "ZETA-2"])
    assert row["status"] == "ready"
    loop = _RootLoop(env)
    async with AsyncExitStack() as stack:
        supervisor = await _supervise(stack, env, loop)
        _, lane = await asyncio.to_thread(_lane, env)
        first = lane.lead.run_id
        assert first == f"{env.root}:1" and lane.lead.reservation.ticket == "ZETA-1"
        request = env.spawn.requests[0]
        assert (request["agent_type"], request["cwd"]) == ("lead", env.worktree)
        assert request["task"] == lead_task(lane, lane.lead.reservation)
        loop.finish(first, "done")
        supervisor.delivery_edge()
        await await_or_fail(supervisor.settled.wait(), what="next ticket")
        _, lane = await asyncio.to_thread(_lane, env)
        assert lane.queue == ("ZETA-2",) and lane.lead.run_id == f"{env.root}:2"
        loop.finish(lane.lead.run_id, "done")
        await _settle(supervisor, "queue empty")
        _, lane = await asyncio.to_thread(_lane, env)
        assert lane.queue == () and lane.lead is None
    assert loop.notices == [
        f"[zeta] lane: lane durable: started lead {env.root}:1 for ZETA-1",
        "[zeta] lane: lane durable: ZETA-1 done; next ZETA-2",
        f"[zeta] lane: lane durable: started lead {env.root}:2 for ZETA-2",
        "[zeta] lane: lane durable: ZETA-2 done; queue empty",
    ]
    digest = env.registry.root.parent / "scratch" / "lanes" / "generated" / env.project
    assert any(digest.iterdir()), "the harness refreshed the lane digest"


async def test_restart_between_spawn_and_confirm_rebinds_the_same_lead(lanes):
    env = lanes
    await asyncio.to_thread(_create, env, ["ZETA-1"])
    env.gate["block"] = asyncio.Event()
    async with AsyncExitStack() as stack:
        crashed = LaneSupervisor(_RootLoop(env), env.project, ROLE)
        crashed.start()
        await await_or_fail(env.gate["admitted"].wait(), what="spawn admitted")
        # The host dies after the spawn was admitted and before ConfirmLead.
        await crashed.close()
        _, lane = await asyncio.to_thread(_lane, env)
        assert lane.lead.run_id is None
        env.gate["block"] = None
        await _supervise(stack, env, _RootLoop(env))
        _, lane = await asyncio.to_thread(_lane, env)
    assert lane.lead.run_id == f"{env.root}:1"
    assert len(env.spawned) == 1 and len(env.spawn.requests) == 1, "never a second lead"


async def test_a_hold_between_spawn_and_confirm_never_lets_retry_start_a_second_lead(lanes):
    env = lanes
    await asyncio.to_thread(_create, env, ["ZETA-1"])
    env.gate["block"], env.gate["own"] = asyncio.Event(), True
    loop = _RootLoop(env)
    async with AsyncExitStack() as stack:
        supervisor = LaneSupervisor(loop, env.project, ROLE)
        stack.push_async_callback(supervisor.close)
        supervisor.start()
        await await_or_fail(env.gate["admitted"].wait(), what="spawn admitted")
        _, lane = await asyncio.to_thread(_lane, env)
        assert lane.lead.run_id is None
        # A person holds the lane while its spawn runs, then asks for a retry.
        await asyncio.to_thread(
            run_lane_command, env.registry, env.sessions, env.project, action="hold", lane_id=lane.lane_id,
        )
        with pytest.raises(LaneCommandError, match="has not settled"):
            await asyncio.to_thread(
                run_lane_command, env.registry, env.sessions, env.project, action="retry", lane_id=lane.lane_id,
            )
        env.gate["block"].set()
        await await_or_fail(supervisor.settled.wait(), what="late spawn result binds while held")
        _, lane = await asyncio.to_thread(_lane, env)
        assert (lane.lead.run_id, lane.lead.hold_reason.value) == (f"{env.root}:1", "manual")
        with pytest.raises(LaneCommandError, match="has not stopped"):
            await asyncio.to_thread(
                run_lane_command, env.registry, env.sessions, env.project, action="retry", lane_id=lane.lane_id,
            )
    assert len(env.spawned) == 1 and len(env.spawn.requests) == 1, "never a second lead"


@pytest.mark.parametrize("status", ["blocked", "failed", None])
async def test_a_lead_that_does_not_finish_done_holds_until_retry_or_skip(lanes, status):
    env = lanes
    await asyncio.to_thread(_create, env, ["ZETA-1", "ZETA-2"])
    loop = _RootLoop(env)
    async with AsyncExitStack() as stack:
        supervisor = await _supervise(stack, env, loop)
        loop.finish(f"{env.root}:1", status)
        await _settle(supervisor, "finish folded")
        _, lane = await asyncio.to_thread(_lane, env)
        assert lane.queue[0] == "ZETA-1" and len(env.spawned) == 1
        expected = "stopped without a finish report" if status is None else f"ZETA-1 finished {status}"
        assert expected in loop.notices[-1]
        if status is None:
            assert lane.lead.hold_reason.value == "ambiguous"
            # Retry replaces a lead only once its run is durably terminal: never a second lead.
            with pytest.raises(LaneCommandError, match="has not stopped"):
                await asyncio.to_thread(
                    run_lane_command, env.registry, env.sessions, env.project, action="retry", lane_id=lane.lane_id,
                )
            run_dir = env.sessions / env.root / "agents" / "1"
            run_dir.mkdir(parents=True)
            (run_dir / "agent_lifecycle.json").write_text(json.dumps({
                "handle": f"{env.root}:1", "state": "canceled", "started_at": "2026-12-30T00:00:00+00:00",
                "finished_at": "2026-12-30T00:01:00+00:00", "depth": 1, "current_step": "canceled",
                "agent_type": "lead",
            }))
        retried = await asyncio.to_thread(
            run_lane_command, env.registry, env.sessions, env.project, action="retry", lane_id=lane.lane_id,
        )
        assert retried["attempt"] == 2
        await _settle(supervisor, "retry starts a new attempt")
        _, lane = await asyncio.to_thread(_lane, env)
        assert (lane.lead.reservation.ticket, lane.lead.reservation.attempt) == ("ZETA-1", 2)
        assert lane.lead.run_id == f"{env.root}:2"
        loop.finish(lane.lead.run_id, "blocked")
        await _settle(supervisor, "second hold")
        skipped = await asyncio.to_thread(
            run_lane_command, env.registry, env.sessions, env.project, action="skip", lane_id=lane.lane_id,
        )
        assert skipped["queue"] == ["ZETA-2"]
        await _settle(supervisor, "skip starts the next ticket")
        _, lane = await asyncio.to_thread(_lane, env)
        assert lane.lead.reservation.ticket == "ZETA-2" and lane.lead.run_id == f"{env.root}:3"


async def test_hold_and_release_and_retry_refuses_a_running_lead(lanes):
    env = lanes
    await asyncio.to_thread(_create, env, ["ZETA-1"])
    loop = _RootLoop(env)
    async with AsyncExitStack() as stack:
        supervisor = await _supervise(stack, env, loop)
        _, lane = await asyncio.to_thread(_lane, env)
        for action in ("retry", "skip"):
            with pytest.raises(LaneCommandError, match="is running; hold it first"):
                await asyncio.to_thread(
                    run_lane_command, env.registry, env.sessions, env.project, action=action, lane_id=lane.lane_id,
                )
        held = await asyncio.to_thread(
            run_lane_command, env.registry, env.sessions, env.project, action="hold", lane_id=lane.lane_id,
        )
        assert (held["status"], held["blocker"]) == ("held", "manual")
        # A held lead whose run has not stopped is still not replaced.
        with pytest.raises(LaneCommandError, match="has not stopped; cancel it first"):
            await asyncio.to_thread(
                run_lane_command, env.registry, env.sessions, env.project, action="retry", lane_id=lane.lane_id,
            )
        released = await asyncio.to_thread(
            run_lane_command, env.registry, env.sessions, env.project, action="release", lane_id=lane.lane_id,
        )
        assert released["status"] == "confirmed"
        await _settle(supervisor, "release")
    assert len(env.spawned) == 1


async def test_skip_revalidates_its_ticket_and_queue_edits_never_retry(lanes):
    env = lanes
    await asyncio.to_thread(_create, env, ["ZETA-1", "ZETA-2"])
    stale, lane = await asyncio.to_thread(_lane, env)
    # Another writer moves the revision but keeps the head the skip names.
    await asyncio.to_thread(
        run_lane_command, env.registry, env.sessions, env.project, action="queue", lane_id=lane.lane_id,
        args={"tickets": ["ZETA-1", "ZETA-2", "ZETA-3"]},
    )
    after = await asyncio.to_thread(
        commit_lane, env.registry, env.project, stale, lane.lane_id, SkipTicket("ZETA-1", None),
        sessions_dir=env.sessions, retries=1,
    )
    [committed] = after.lanes
    assert committed.queue == ("ZETA-2", "ZETA-3")
    with pytest.raises(LaneConflict) as conflict:
        await asyncio.to_thread(
            commit_lane, env.registry, env.project, stale, lane.lane_id, EditQueue(("ZETA-9",)),
            sessions_dir=env.sessions, retries=1,
        )
    assert conflict.value.queue == ("ZETA-2", "ZETA-3")
    # A skip whose ticket is no longer the head is refused, not applied to the new head.
    with pytest.raises(RoleConflict) as stale_skip:
        await asyncio.to_thread(
            commit_lane, env.registry, env.project, stale, lane.lane_id, SkipTicket("ZETA-1", None),
            sessions_dir=env.sessions, retries=1,
        )
    assert type(stale_skip.value) is RoleConflict
    _, lane = await asyncio.to_thread(_lane, env)
    assert lane.queue == ("ZETA-2", "ZETA-3")


async def test_an_outside_commit_is_seen_by_the_document_scan(lanes):
    env = lanes
    await asyncio.to_thread(_create, env, [])
    loop = _RootLoop(env)
    async with AsyncExitStack() as stack:
        supervisor = await _supervise(stack, env, loop, interval=0.01)
        assert env.spawned == {}
        _, lane = await asyncio.to_thread(_lane, env)
        supervisor.settled.clear()
        # Another process edits the queue; nobody pokes this supervisor.
        await asyncio.to_thread(
            run_lane_command, env.registry, env.sessions, env.project, action="queue", lane_id=lane.lane_id,
            args={"tickets": ["ZETA-7"]},
        )
        for _ in range(100):
            if env.spawned:
                break
            await await_or_fail(supervisor.settled.wait(), what="scan sees the outside commit")
            supervisor.settled.clear()
    assert list(env.spawned.values()) == [f"{env.root}:1"], (env.spawned, loop.notices)


async def test_a_paused_host_starts_nothing_until_resume(lanes):
    env = lanes
    await asyncio.to_thread(_create, env, ["ZETA-1"])
    loop = _RootLoop(env)
    fence = RoleHost(lambda: [loop])
    loop._role_opened = SimpleNamespace()
    loop._runtime_watches = None
    loop.role_host = fence
    fence.pause()
    async with AsyncExitStack() as stack:
        supervisor = await _supervise(stack, env, loop)
        _, lane = await asyncio.to_thread(_lane, env)
        assert lane.lead is None and env.spawned == {}
        supervisor.settled.clear()
        fence.resume()
        await await_or_fail(supervisor.settled.wait(), what="resume rescans")
        _, lane = await asyncio.to_thread(_lane, env)
    assert lane.lead.run_id == f"{env.root}:1"


async def test_a_failed_lock_order_notice_does_not_end_the_supervisor(lanes, monkeypatch, caplog):
    env = lanes
    await asyncio.to_thread(_create, env, ["ZETA-1"])
    loop = _RootLoop(env)

    async def refused(_message):
        raise SessionError("root store refused the notice")

    loop._append_turn_message = refused
    supervisor = LaneSupervisor(loop, env.project, ROLE)
    real_rescan, rescans = supervisor._rescan, []

    async def rescan():
        rescans.append(len(rescans))
        if len(rescans) == 1:
            raise ChildSpawnLockOrderError("fixture lock-order error")
        await real_rescan()

    # test-contract: seam the first rescan hits a lock-order error; later rescans are real.
    monkeypatch.setattr(supervisor, "_rescan", rescan)
    caplog.set_level("ERROR", logger="zeta.durable_roles.lane_supervisor")
    async with AsyncExitStack() as stack:
        stack.push_async_callback(supervisor.close)
        supervisor.start()
        settled = asyncio.ensure_future(asyncio.wait_for(supervisor.settled.wait(), hang_guard(10)))
        stack.callback(settled.cancel)
        await await_or_fail(
            asyncio.wait({settled, supervisor._task}, return_when=asyncio.FIRST_COMPLETED), what="first rescan",
        )
        assert not supervisor._task.done(), "the supervisor ended on a failed lock-order notice"
        assert [record.getMessage() for record in caplog.records if record.exc_info] == [
            f"lane supervisor lock-order error for role {ROLE}",
            f"lane supervisor lock-order notice failed for role {ROLE}",
        ]
        await _settle(supervisor, "the next rescan runs")
        _, lane = await asyncio.to_thread(_lane, env)
    assert rescans == [0, 1] and lane.lead.run_id == f"{env.root}:1"


@pytest.mark.parametrize(("blocker", "profile"), [("worktree-unavailable", "lead"), ("policy-unavailable", "missing")])
async def test_an_unavailable_worktree_or_profile_holds_the_lane(lanes, blocker, profile):
    env = lanes
    await asyncio.to_thread(_create, env, ["ZETA-1"], profile=profile)
    if blocker == "worktree-unavailable":
        await asyncio.to_thread(_git, Path(env.worktree).parent.parent, "worktree", "remove", "--force", env.worktree)
    loop = _RootLoop(env)
    async with AsyncExitStack() as stack:
        await _supervise(stack, env, loop)
    _, lane = await asyncio.to_thread(_lane, env)
    assert lane.lead.hold_reason.value == blocker and env.spawned == {}
    assert loop.notices[-1] == f"[zeta] lane: lane durable: held: {blocker}"


def _hold_spawn(env, reservation):
    """Hold the reservation's spawn operation, as a spawn still running in another process does."""
    generation = ParentGeneration.from_directory(
        env.sessions, reservation.source_root, observed_storage_epoch=env.registry._storage_lease.observed_epoch,
    )
    digest = ChildSpawnOperationIdentity.from_wire(reservation.operation_id, {}).operation_digest
    return ChildSpawnOperation.acquire(generation, digest)


@pytest.mark.parametrize("action", ["retry", "skip"])
async def test_a_lost_cas_retry_or_skip_checks_again_that_the_lead_stopped(lanes, action):
    """Checked while held and unspawned; then released, spawned and held again before the commit lands."""
    env = lanes
    await asyncio.to_thread(_create, env, ["ZETA-1", "ZETA-2"])
    record, lane = await asyncio.to_thread(_lane, env)
    await asyncio.to_thread(
        commit_lane, env.registry, env.project, record, lane.lane_id, ReserveLead(), sessions_dir=env.sessions, retries=0,
    )

    def lane_action(name):
        return run_lane_command(env.registry, env.sessions, env.project, action=name, lane_id=lane.lane_id)

    await asyncio.to_thread(lane_action, "hold")
    stale, lane = await asyncio.to_thread(_lane, env)
    reservation = lane.lead.reservation
    command = RetryLead(reservation) if action == "retry" else SkipTicket("ZETA-1", reservation)
    await asyncio.to_thread(lane_action, "release")
    spawning = await asyncio.to_thread(_hold_spawn, env, reservation)
    try:
        await asyncio.to_thread(lane_action, "hold")
        with pytest.raises(LeadSpawnUnsettled, match="has not settled"):
            await asyncio.to_thread(
                commit_lane, env.registry, env.project, stale, lane.lane_id, command,
                sessions_dir=env.sessions, retries=1,
            )
    finally:
        await asyncio.to_thread(spawning.close)
    _, lane = await asyncio.to_thread(_lane, env)
    # The spawn may still start the lead: the reservation stands, so never a second lead.
    assert (lane.queue, lane.lead.reservation, lane.last_attempt) == (("ZETA-1", "ZETA-2"), reservation, 1)


@pytest.mark.parametrize("spawn", ["unstarted", "in-flight", "root-removed"])
async def test_an_unbound_reservation_of_an_earlier_root_is_settled_by_its_spawn_record(lanes, spawn):
    env = lanes
    await asyncio.to_thread(_create, env, ["ZETA-1"])
    record, lane = await asyncio.to_thread(_lane, env)
    await asyncio.to_thread(
        commit_lane, env.registry, env.project, record, lane.lane_id, ReserveLead(), sessions_dir=env.sessions, retries=0,
    )
    _, lane = await asyncio.to_thread(_lane, env)
    earlier = lane.lead.reservation
    opened = await asyncio.to_thread(
        env.manager.create, provider="codex", model=MODEL, cwd=env.tmp_path, project_id=env.project,
    )
    opened.store.close()
    successor = opened.metadata.session_id

    def switch():
        with claim_role(env.registry, env.project, ROLE) as claim:
            claim.switch(expected=claim.read(), switch_id="c" * 32, new_root=successor, refs=(), permit=host.host_permit)

    await asyncio.to_thread(switch)
    if spawn == "root-removed":
        # No parent session, no run: the reservation is proven unstarted.
        await asyncio.to_thread(shutil.rmtree, env.sessions / earlier.source_root)
    held = await asyncio.to_thread(_hold_spawn, env, earlier) if spawn == "in-flight" else None
    loop = _RootLoop(env)
    loop.store.session_id = successor
    try:
        async with AsyncExitStack() as stack:
            supervisor = await _supervise(stack, env, loop)
            if held is None:
                await _settle(supervisor, "the proven-unstarted reservation retries here")
            else:
                for action, refusal in (("release", "cannot be released"), ("retry", "has not settled")):
                    with pytest.raises(LaneCommandError, match=refusal):
                        await asyncio.to_thread(
                            run_lane_command, env.registry, env.sessions, env.project, action=action,
                            lane_id=lane.lane_id,
                        )
            _, lane = await asyncio.to_thread(_lane, env)
    finally:
        if held is not None:
            await asyncio.to_thread(held.close)
    if spawn == "in-flight":
        # The earlier root may be starting a lead right now: never a second one on a guess.
        assert lane.lead.reservation == earlier and lane.lead.hold_reason.value == "ambiguous"
        assert env.spawned == {}
    else:
        # Its spawn record proves the earlier root started no lead: a new attempt here, exactly one lead.
        assert (lane.lead.reservation.source_root, lane.lead.reservation.attempt) == (successor, 2)
        assert list(env.spawned.values()) == [f"{successor}:1"] and lane.lead.run_id == f"{successor}:1"


async def test_lane_tool_row_renders_its_status():
    event = StreamEvent(
        StreamEventType.TOOL_EXECUTION_END,
        tool_call=ToolCall("call-1", "lane", {"action": "skip", "lane_id": "e" * 32}),
        tool_result=ToolResult("call-1", "", structured_content={"lane": {"name": "durable", "status": "ready"}}),
    )
    assert tool_summary(event).plain == "⏺ lane skip · durable · ready"


async def test_tui_lane_command_lists_and_steers_through_the_role_root(lanes, monkeypatch):
    env = lanes
    home = env.registry.root.parent
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(env.tmp_path)
    account = AccountId("codex", "fixture")
    await asyncio.to_thread(build_account_home, home, [account], defaults=[account], available=[account])

    def backend(*_args, **_kwargs):
        fake = FakeBackend([])
        fake.model, fake.provider = MODEL, "codex"
        return fake, MODEL

    # test-contract: seam no network provider; keep the real open, claim and runtime lifecycle.
    monkeypatch.setattr("zeta.tui.app.build_backend", backend)
    manager = await asyncio.to_thread(SessionManager, home)
    opened = await asyncio.to_thread(
        manager.create, provider="codex", model=MODEL, cwd=env.tmp_path, project_id=env.project,
    )
    opened.store.close()
    root = opened.metadata.session_id

    def move_role():
        with claim_role(env.registry, env.project, ROLE) as claim:
            record = claim.read()
            claim.switch(expected=record, switch_id="c" * 32, new_root=root, refs=(), permit=host.host_permit)

    await asyncio.to_thread(move_role)
    args = build_parser().parse_args(["--resume", root, "--provider", "codex"])
    async with AsyncExitStack() as stack:
        app = await asyncio.to_thread(create_app, args)
        await stack.enter_async_context(owned_app(app))
        assert "lane" in app.loop.tool_registry.registered_names
        assert await app.slash_lane("") == "lanes: none · create one with /lane create"
        created = await app.slash_lane(f"create durable {env.worktree}")
        assert created.startswith("lane durable (") and "idle · empty queue" in created
        lane_id = created.split("(")[1][:8]
        queued = await app.slash_lane(f"queue {lane_id} ZETA-5")
        assert " · ZETA-5" in queued
        assert await app.slash_lane("skip nothere") == "lane nothere: no such lane"


@pytest.mark.parametrize("host_enforces", [False, True])
async def test_a_lead_started_before_a_role_switch_is_folded_by_the_new_root(lanes, monkeypatch, host_enforces):
    """Root A starts the lead; `zeta --role --new` moves the role to B; the lead finishes on A's store.

    The recovered lead runs real tool calls through its source registry and approval path:
    a gated write still denies, and `finish` reports done so the lane starts its next ticket.
    Its approval enforcement is root B's, even when settings.toml changes after B starts.
    """
    env = lanes
    home = env.registry.root.parent
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(env.tmp_path)
    account = AccountId("codex", "fixture")
    await asyncio.to_thread(build_account_home, home, [account], defaults=[account], available=[account])
    # An enforcing host asks for every call, and a recovered source denies an ask: allow its `finish`.
    settings = '[agents]\nexplicit_finish = true\n[approval]\nallow = ["finish"]\n'
    (home / "settings.toml").write_text(f"enforce_approvals = {str(host_enforces).lower()}\n{settings}")
    (home / "agents").mkdir(exist_ok=True)
    (home / "agents" / "lead.md").write_text(
        "---\nname: lead\ndescription: lane lead\naccepts_follow_ups: true\nexplicit_finish: true\n---\nCarry the ticket.\n"
    )

    def backend(*_args, **_kwargs):
        fake = FakeBackend([])
        fake.model, fake.provider = MODEL, "codex"
        return fake, MODEL

    # test-contract: seam no network provider; the open, role switch, spawn, recovery and lane CAS are real.
    monkeypatch.setattr("zeta.tui.app.build_backend", backend)
    monkeypatch.setattr("zeta.durable_roles.lane_supervisor.ROLE_DOC_SCAN_INTERVAL", 0.02)
    # test-contract: seam undo the fixture's spawn stand-in: this test starts real leads.
    monkeypatch.setattr("zeta.agent.runner.spawn_child", real_spawn_child)
    await asyncio.to_thread(_create, env, ["ZETA-1", "ZETA-2"])
    parked: dict[str, asyncio.Event] = {}
    first = f"{env.root}:1"
    recovering = {"lead": False}
    running = asyncio.Event()

    real_consume = run_consumer.consume_run
    denied = env.tmp_path / "denied.txt"

    async def consume(consume_child, child, prompt, **kwargs):
        if child.agent_instance_id == first and recovering["lead"]:
            # The recovered lead's provider turns are scripted; its tool calls run for real.
            return await real_consume(consume_child, child, prompt, **kwargs)
        parked.setdefault(child.agent_instance_id, asyncio.Event())
        running.set()
        await await_or_fail(parked[child.agent_instance_id].wait(), what="lead parked until the host closes")

    # test-contract: seam park leads; only the provider turn is scripted.
    monkeypatch.setattr(run_consumer, "consume_run", consume)
    recovered = FakeBackend([
        ScriptedTurn(tool_calls=[ToolCall("gated", "write", {"path": str(denied), "content": "x"})]),
        ScriptedTurn(tool_calls=[ToolCall("done", "finish", {"status": "done", "summary": "ZETA-1 complete"})]),
    ])
    recovered.model, recovered.provider = MODEL, "codex"
    monkeypatch.setattr("zeta.agent.resume_child.resolve_child_backend", lambda *a, **kw: (recovered, None))
    authorized: list[str] = []
    real_authorize = ChildApprovalPolicy.authorize

    async def authorize(policy, tool_call, *args, **kwargs):
        authorized.append(tool_call.id)
        return await real_authorize(policy, tool_call, *args, **kwargs)

    # test-contract: seam observe which calls reach the approval policy; the decision is real.
    monkeypatch.setattr(ChildApprovalPolicy, "authorize", authorize)

    async def lane_until(supervisor, what, predicate, rescans=200):
        for _ in range(rescans):
            supervisor.settled.clear()
            _, lane = await asyncio.to_thread(_lane, env)
            if predicate(lane):
                return lane
            await await_or_fail(supervisor.settled.wait(), what=what)
        raise AssertionError(f"{what}: lane is {lane}")

    async with AsyncExitStack() as stack:
        args = build_parser().parse_args(["--resume", env.root, "--provider", "codex"])
        app = await asyncio.to_thread(create_app, args)
        owner = await stack.enter_async_context(owned_app(app))
        await await_or_fail(app.loop.activate(), what="activate root A")
        await await_or_fail(running.wait(), what="root A's lead runs")
        await lane_until(app.loop._lane_supervisor, "root A binds its lead", lambda lane: lane.lead.run_id == first)
        await owner.close()
    parked.pop(first).set()  # the closed host suspended the lead; recovery runs it next
    recovering["lead"] = True
    async with AsyncExitStack() as stack:
        args = build_parser().parse_args(["--role", ROLE, "--new", "--provider", "codex"])
        app = await asyncio.to_thread(create_app, args)
        await stack.enter_async_context(owned_app(app))
        assert app.loop.tool_registry.enforce_approvals is host_enforces
        # The file changes while B runs: the recovered lead keeps B's enforcement, not a re-read.
        (home / "settings.toml").write_text(f"enforce_approvals = {str(not host_enforces).lower()}\n{settings}")
        successor = app.loop.store.session_id
        assert successor != env.root
        await await_or_fail(app.loop.activate(), what="activate root B")
        lane = await lane_until(
            app.loop._lane_supervisor, "root B folds the lead and starts ZETA-2",
            lambda lane: lane.queue[:1] == ("ZETA-2",) and lane.lead is not None and lane.lead.run_id is not None,
        )
        assert lane.lead.reservation.source_root == successor and lane.lead.run_id == f"{successor}:1"
        # Exactly once: one new attempt, one lead on B.
        assert (lane.last_attempt, list(app.loop.store.agent_children())) == (2, [f"{successor}:1"])
        results = {
            message.tool_result.tool_call_id: message.tool_result
            for messages, _ in recovered.calls for message in messages if message.tool_result is not None
        }
        # The gated write has no operator path from a recovered source: it still denies.
        gated = results["gated"]
        assert (gated.is_error, gated.content, denied.exists()) == (True, "tool execution denied", False), gated
        # `finish` needs no approval, yet it goes through the policy when the host enforces approvals.
        assert ("done" in authorized) is host_enforces, authorized
        # `finish` ended the run: no third provider turn was needed.
        assert len(recovered.calls) == 2, results
        for event in parked.values():
            event.set()
