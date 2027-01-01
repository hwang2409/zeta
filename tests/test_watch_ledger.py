"""Durable result and operation semantics at the owner ledger seam."""

from pathlib import Path

import pytest

from zeta.storage_format import open_writer
from zeta.watch.ledger import WATCH_RETRY_SECONDS, Ledger, new_operation_id

BINDING = {"project": "project-1", "principal": "owner"}
CHILD = {"selector": "child", "handle": "session:1"}
TERMINAL = {"state": "completed", "handle": "session:1"}
NOW = 1000


def test_retries_and_equivalent_pending_operations_share_a_stable_id(tmp_path: Path):
    with open_writer(tmp_path) as lease:
        ledger = Ledger(lease, lease.directory_fd, "session")
        refs = []
        op = new_operation_id(NOW)
        [current] = ledger.register(op, (CHILD,), BINDING, publish_refs=refs.extend, now=NOW)
        assert current.state == "pending" and current.result_id is None
        assert ledger.register(op, (CHILD,), BINDING, publish_refs=refs.extend, now=NOW) == (current,)
        assert ledger.register(new_operation_id(NOW), (CHILD,), BINDING, publish_refs=refs.extend, now=NOW) == (current,)
        assert refs == [current]
        with pytest.raises(ValueError, match="conflicts"):
            ledger.register(op, (CHILD,), {"principal": "other"}, publish_refs=refs.extend, now=NOW)
        assert ledger.records(lambda row: row.binding == {"principal": "other"}) == ()
        assert ledger.cancel(current.watch_id, lambda row: False) is None


def test_only_one_terminal_transition_survives_and_result_is_not_acceptance(tmp_path: Path):
    op = new_operation_id(NOW)
    with open_writer(tmp_path) as lease:
        ledger = Ledger(lease, lease.directory_fd, "session")
        refs = []
        [pending] = ledger.register(op, (CHILD,), BINDING, publish_refs=refs.extend, now=NOW)
        assert ledger.settle(pending, TERMINAL)
        assert not ledger.settle(pending, {"state": "failed", "handle": "session:1"})
    with open_writer(tmp_path) as lease:
        ledger = Ledger(lease, lease.directory_fd, "session")
        [settled] = ledger.records(lambda row: True)
        assert settled.result_id == pending.watch_id and settled.result == TERMINAL
        assert ledger.cancel(pending.watch_id, lambda row: True) == settled
        assert not ledger.compact(settled, lambda watch_id: False)
        assert ledger.compact(settled, lambda watch_id: watch_id == pending.watch_id)
        [retry] = ledger.register(op, (CHILD,), BINDING, publish_refs=refs.extend, now=NOW)
        assert retry.state == "settled" and retry.result_id == pending.watch_id
        with pytest.raises(ValueError, match="expired"):
            ledger.register(op, (CHILD,), BINDING, publish_refs=refs.extend, now=NOW + WATCH_RETRY_SECONDS)
        [replacement] = ledger.register(
            new_operation_id(NOW + WATCH_RETRY_SECONDS), (CHILD,), BINDING,
            publish_refs=refs.extend, now=NOW + WATCH_RETRY_SECONDS,
        )
        assert replacement.watch_id != pending.watch_id
        cancelled = ledger.cancel(replacement.watch_id, lambda row: True)
        assert cancelled is not None and cancelled.state == "canceled" and cancelled.result_id is None
        assert not ledger.settle(replacement, TERMINAL)
        assert ledger.records(lambda row: True) == (cancelled,)


def test_interrupted_reference_publication_reuses_planned_identity(tmp_path: Path):
    op = new_operation_id(NOW)
    refs = []

    def interrupted(records):
        refs.extend(records)
        raise RuntimeError("interrupted after reference publication")

    with open_writer(tmp_path) as lease:
        ledger = Ledger(lease, lease.directory_fd, "session")
        with pytest.raises(RuntimeError, match="interrupted after"):
            ledger.register(op, (CHILD,), BINDING, publish_refs=interrupted, now=NOW)
        assert ledger.records(lambda row: True) == ()
        [retry] = ledger.register(op, (CHILD,), BINDING, publish_refs=refs.extend, now=NOW)
        assert refs == [retry, retry]
