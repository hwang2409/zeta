from __future__ import annotations

import asyncio
import fcntl
import os
import threading
import uuid

import pytest

from zeta.core.session_files import (
    REFERENCES_DOMAIN,
    SessionError,
    SessionReferenceGate,
    SessionReferenceUnavailable,
    read_reference_generation,
    reference_publication,
)
from zeta.locking import RETENTION_HOME_ID, domain_lock_name
from zeta.storage_format import open_writer


def test_shared_reference_gate_publishes_generation_and_rejects_reserved_id(tmp_path):
    lease = open_writer(tmp_path)
    try:
        with reference_publication(
            tmp_path,
            lease,
            installed_ids=("root",),
            referenced_ids=("parent",),
        ):
            generation = int((tmp_path / "session-reference-generation").read_text())
            assert generation == 1

        reservation_dir = tmp_path / "session-trash" / "reservations"
        reservation_dir.mkdir(parents=True)
        (reservation_dir / "root.json").write_text("{}")
        with pytest.raises(
            SessionReferenceUnavailable,
            match=r"session reference unavailable: root is being deleted",
        ), reference_publication(tmp_path, lease, installed_ids=("root",)):
            pass
    finally:
        lease.close()


def test_reference_gate_is_dormant_below_feature_epoch(tmp_path):
    (tmp_path / "storage-format.json").write_text('{"writer_epoch":7}\n')
    lease = open_writer(tmp_path)

    async def use_gate() -> None:
        with reference_publication(tmp_path, lease, installed_ids=("bad/id",)):
            pass

    try:
        asyncio.run(use_gate())
        assert not (tmp_path / ".domain-locks").exists()
        assert not (tmp_path / "session-reference-generation").exists()
    finally:
        lease.close()


@pytest.mark.parametrize("content", ["bad\n", "1", "-1\n", f"{2**63 - 1}\n"])
def test_reference_gate_rejects_malformed_generation(tmp_path, content):
    lease = open_writer(tmp_path)
    try:
        path = tmp_path / "session-reference-generation"
        path.write_text(content, encoding="ascii")
        with (
            pytest.raises(SessionError, match="session reference generation"),
            reference_publication(tmp_path, lease, installed_ids=("root",)),
        ):
            pass
        assert path.read_text(encoding="ascii") == content
    finally:
        lease.close()


def _hold_references(home, operation):
    fd = os.open(
        home / ".domain-locks" / domain_lock_name(RETENTION_HOME_ID, REFERENCES_DOMAIN),
        os.O_RDWR,
    )
    fcntl.flock(fd, operation)
    return fd


def test_exclusive_retry_lets_a_caller_error_propagate(tmp_path):
    # The first try is refused, the timeout retry wins; an error raised by
    # the caller inside the block must leave the gate unchanged, not retry.
    lease = open_writer(tmp_path)
    gate = SessionReferenceGate(tmp_path, lease)
    try:
        with reference_publication(tmp_path, lease):
            pass
        holder = _hold_references(tmp_path, fcntl.LOCK_SH)
        release = threading.Timer(0.05, os.close, (holder,))
        release.start()
        try:
            with (
                pytest.raises(BlockingIOError, match="caller"),
                gate.exclusive(timeout=10),
            ):
                raise BlockingIOError("caller")
        finally:
            release.join(10)
    finally:
        lease.close()


def test_concurrent_generation_bumps_are_not_lost(tmp_path, monkeypatch):
    # Writers hold the references gate shared; two bumps that read the same
    # value must still publish two increments.
    from zeta.core import session_files

    lease = open_writer(tmp_path)
    paused = threading.Event()
    second_done = threading.Event()
    real_uuid4 = uuid.uuid4

    def uuid4():
        if not paused.is_set():
            paused.set()
            # without serialization the second bump runs here; with it, the
            # second bump waits and this wait times out.
            second_done.wait(0.5)
        return real_uuid4()

    monkeypatch.setattr(session_files.uuid, "uuid4", uuid4)

    def publish():
        with reference_publication(tmp_path, lease, installed_ids=("root",)):
            pass

    try:
        first = threading.Thread(target=publish)
        first.start()
        assert paused.wait(10), "first bump never started"
        second = threading.Thread(target=lambda: (publish(), second_done.set()))
        second.start()
        first.join(10)
        second.join(10)
        assert read_reference_generation(tmp_path) == 2
        assert not list(tmp_path.glob(".session-reference-generation.*.tmp"))
    finally:
        lease.close()
