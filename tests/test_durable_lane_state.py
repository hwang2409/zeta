"""Contracts for the pure lane transitions and digest projection."""

from dataclasses import replace

import pytest

from zeta.core.child_spawn_operation import RepositoryIdentity, WorktreeReservation
from zeta.durable_roles._validation import MAX_GENERATION, RoleConflict, RoleError
from zeta.durable_roles.lanes import (
    DIGEST_TICKETS,
    MAX_DIGEST_BYTES,
    MAX_TICKETS,
    FinishReceipt,
    FinishReport,
    HoldReason,
    LaneState,
    LaneWorktree,
    SpawnBinding,
    project_digest,
)

LANE = "a" * 32
ROLE = "b" * 32
OTHER_ROLE = "c" * 32
SOURCE = "1" * 32
SUCCESSOR = "2" * 32
PROJECT = "p_" + "3" * 32
HEAD = "4" * 40
FIRST, SECOND, THIRD = "ZETA-629", "ZETA-630", "ZETA-631"


@pytest.fixture
def lane():
    return LaneState(
        lane_id=LANE,
        name="durable roles",
        queue=(FIRST, SECOND),
        owner_role=ROLE,
        worktree=LaneWorktree(
            RepositoryIdentity("/private/repo", "/private/repo/.git", 1, 2),
            WorktreeReservation("lead", "/private/repo/.worktrees/lead", "topic", "main", HEAD),
            "e" * 64,
        ),
        profile_revision="profile-v1",
        model_policy_ref="models:pool-1",
        account_policy_ref="accounts:pool-1",
    )


def binding(reserved, number=1):
    key = reserved.pending_spawn
    assert key is not None
    return SpawnBinding(key, key.operation_id, f"{key.source_root}:{number}")


def test_retry_original_source_then_reserve_next_under_current_root(lane):
    pending = lane.reserve(SOURCE)
    assert pending.queue == (FIRST, SECOND)
    spawn = binding(pending)
    assert spawn.reservation.ticket == FIRST
    assert spawn.reservation.source_root == SOURCE
    assert pending.reserve(SUCCESSOR) is pending

    # The spawn already returned under the old source, but binding was lost.
    active = pending.confirm(spawn)
    assert active.confirm(spawn) is active
    assert active.reserve(SUCCESSOR).pending_spawn is None
    with pytest.raises(RoleConflict, match="conflicting handle"):
        active.confirm(binding(pending, number=2))

    receipt = FinishReceipt(spawn, stopped=True, report=FinishReport.DONE)
    advanced = active.complete(receipt, current_root=SUCCESSOR)
    assert advanced.queue == (SECOND,)
    next_spawn = binding(advanced)
    assert next_spawn.reservation.ticket == SECOND
    assert next_spawn.reservation.source_root == SUCCESSOR
    assert next_spawn.operation_id != spawn.operation_id
    assert advanced.complete(receipt, current_root=SOURCE) is advanced
    assert advanced.confirm(spawn) is advanced
    assert advanced.hold(spawn.reservation, HoldReason.MANUAL) is advanced

    last = advanced.confirm(next_spawn)
    empty = last.complete(
        FinishReceipt(next_spawn, stopped=True, report=FinishReport.DONE),
        current_root=SUCCESSOR,
    )
    assert empty.queue == ()
    assert empty.lead is None
    assert empty.reserve(SOURCE) is empty
    assert empty.edit_queue((FIRST,)).reserve(SOURCE).pending_spawn != spawn.reservation


def test_explicit_success_requires_matching_bound_and_stopped_lead(lane):
    pending = lane.reserve(SOURCE)
    spawn = binding(pending)
    done = FinishReceipt(spawn, stopped=True, report=FinishReport.DONE)
    assert pending.complete(done, current_root=SOURCE) is pending

    active = pending.confirm(spawn)
    assert active.complete(replace(done, stopped=False), current_root=SOURCE) is active
    wrong_run = FinishReceipt(binding(pending, number=2), stopped=True, report=FinishReport.DONE)
    assert active.complete(wrong_run, current_root=SOURCE) is active

    # Replay against a later attempt of the same ticket and source.
    replay_target = active.complete(done, current_root=SOURCE)
    next_spawn = binding(replay_target, number=2)
    replay_target = replay_target.confirm(next_spawn).complete(
        FinishReceipt(next_spawn, stopped=True, report=FinishReport.DONE), current_root=SOURCE
    )
    replay_target = replay_target.edit_queue((FIRST,)).reserve(SOURCE)
    replay_target = replay_target.confirm(binding(replay_target, number=3))
    assert replay_target.complete(done, current_root=SOURCE) is replay_target


@pytest.mark.parametrize("reason", [HoldReason.WORKTREE_UNAVAILABLE, HoldReason.POLICY_UNAVAILABLE])
def test_hold_before_bind_keeps_original_reservation_and_blocks_launch(lane, reason):
    pending = lane.reserve(SOURCE)
    spawn = binding(pending)
    held = pending.hold(spawn.reservation, reason)
    assert held.queue == lane.queue
    assert held.pending_spawn is None
    assert held.reserve(SUCCESSOR) is held
    assert held.release_hold(spawn.reservation).reserve(SUCCESSOR).pending_spawn == spawn.reservation

    # Work already in flight may still confirm, but must not release the hold.
    late_bind = held.confirm(spawn)
    assert late_bind.lead.run_id == spawn.run_id
    assert late_bind.lead.hold_reason is reason
    assert late_bind.release_hold(spawn.reservation).pending_spawn is None
    assert late_bind.queue == lane.queue


def test_a_proven_run_settles_an_ambiguous_hold(lane):
    # An earlier root's unbound reservation is held ambiguous until its spawn record proves a run.
    pending = lane.reserve(SOURCE)
    spawn = binding(pending)
    proven = pending.hold(spawn.reservation, HoldReason.AMBIGUOUS).confirm(spawn)
    assert (proven.lead.run_id, proven.lead.hold_reason) == (spawn.run_id, None)


@pytest.mark.parametrize("report", [None, FinishReport.BLOCKED, FinishReport.FAILED])
def test_stopped_without_explicit_success_never_advances(lane, report):
    pending = lane.reserve(SOURCE)
    spawn = binding(pending)
    active = pending.confirm(spawn)
    receipt = FinishReceipt(spawn, stopped=True, report=report)
    held = active.complete(receipt, current_root=SUCCESSOR)
    assert held.queue == lane.queue
    assert held.lead.run_id == spawn.run_id
    assert held.pending_spawn is None
    assert held.complete(receipt, current_root=SUCCESSOR) is held
    if report is None:
        assert held.lead.hold_reason is HoldReason.AMBIGUOUS
    else:
        assert held.lead.terminal_report is report
        assert held.release_hold(spawn.reservation) is held
        assert held.complete(replace(receipt, report=FinishReport.DONE), current_root=SUCCESSOR) is held


def test_queue_edits_keep_an_occupied_head_and_owner(lane):
    pending = lane.reserve(SOURCE)
    with pytest.raises(RoleConflict, match="occupied lane head"):
        pending.edit_queue((SECOND, FIRST))
    with pytest.raises(RoleConflict, match="occupied lane"):
        pending.change_owner(OTHER_ROLE)
    edited = pending.edit_queue((FIRST, THIRD, SECOND))
    assert edited.pending_spawn == pending.pending_spawn
    spawn = binding(edited)
    advanced = edited.confirm(spawn).complete(
        FinishReceipt(spawn, stopped=True, report=FinishReport.DONE), current_root=SOURCE
    )
    assert advanced.queue == (THIRD, SECOND)
    assert lane.change_owner(OTHER_ROLE).owner_role == OTHER_ROLE


def test_fail_closed_on_invalid_or_mismatched_identity(lane):
    with pytest.raises(RoleError, match="duplicate"):
        lane.edit_queue((FIRST, FIRST))
    with pytest.raises(RoleError, match="ticket ID"):
        lane.edit_queue(("zeta-629",))
    with pytest.raises(RoleError, match="queue size"):
        lane.edit_queue(tuple(f"ZETA-{i}" for i in range(1, MAX_TICKETS + 2)))
    with pytest.raises(RoleError, match="does not match its repository"):
        replace(lane.worktree, target=replace(lane.worktree.target, path="/other/.worktrees/lead"))
    with pytest.raises(RoleError, match="receipt fingerprint"):
        replace(lane.worktree, receipt_fingerprint="../../receipt")
    with pytest.raises(RoleError, match="policy reference"):
        replace(lane, account_policy_ref="../account")
    with pytest.raises(RoleError, match="invalid lane name"):
        replace(lane, name="name\nstatus:")
    pending = lane.reserve(SOURCE)
    spawn = binding(pending)
    with pytest.raises(RoleError, match="does not match lane reservation"):
        replace(spawn, operation_id="other-op")
    with pytest.raises(RoleError, match="invalid lane lead run ID"):
        replace(spawn, run_id=f"{SUCCESSOR}:1")
    with pytest.raises(RoleError, match="direct child"):
        replace(spawn, run_id=f"{SOURCE}:1:1")
    with pytest.raises(RoleError, match="slot does not match lane"):
        replace(pending, last_attempt=2)
    with pytest.raises(RoleError, match="lead attempt"):
        replace(lane, last_attempt=MAX_GENERATION).reserve(SOURCE)


def test_digest_is_bounded_deterministic_and_allowlisted(lane):
    queue = tuple(f"ZETA-{i:059d}" for i in range(10**58, 10**58 + MAX_TICKETS))
    name = "[x](https://x)<img>"
    lane = replace(lane, name=name.ljust(128, "&")).edit_queue(queue)
    pending = lane.reserve(SOURCE)
    spawn = binding(pending)
    held = pending.confirm(spawn).hold(spawn.reservation, HoldReason.INTERRUPTED)
    owner = "o" * 64
    digest = project_digest(held, project_id=PROJECT, role_revision=7, head=HEAD, owner_name=owner)
    assert digest.queue_preview == queue[:DIGEST_TICKETS]
    assert digest.omitted_tickets == MAX_TICKETS - DIGEST_TICKETS
    assert (digest.current_ticket, digest.head, digest.owner_role) == (queue[0], HEAD, ROLE)
    assert (digest.status, digest.blocker, digest.lead_run) == ("held", "interrupted", spawn.run_id)
    markdown = digest.markdown()
    assert markdown == project_digest(held, project_id=PROJECT, role_revision=7, head=HEAD, owner_name=owner).markdown()
    assert f"- owner: `{owner}`" in markdown
    assert len(markdown.encode("utf-8")) <= MAX_DIGEST_BYTES
    assert markdown.startswith("<!-- generated by zeta; read-only -->\n")
    assert "- role revision: `7`" in markdown
    assert "&#91;x&#93;" in markdown
    assert "<img>" not in markdown
    for restricted in (lane.worktree.target.path, lane.worktree.receipt_fingerprint,
                       lane.profile_revision, lane.model_policy_ref, lane.account_policy_ref):
        assert restricted not in markdown
