from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path

import pytest

from zeta.core.session_execution.retention_access import (
    RetentionYieldError,
    acquire_after_retention_yield,
    retention_home,
)
from zeta.locking import RETENTION_HOME_ID, domain_lock_name


def _lock_path(home: Path, domain: str) -> Path:
    return home / ".domain-locks" / domain_lock_name(RETENTION_HOME_ID, domain)


def _prepare(home: Path, *, epoch: int = 11) -> None:
    (home / ".domain-locks").mkdir(parents=True)
    (home / "storage-format.json").write_text(json.dumps({"writer_epoch": epoch}))
    for domain in ("planner-active", "user-open-request", "target"):
        _lock_path(home, domain).touch()


def _target(home: Path) -> int:
    return os.open(_lock_path(home, "target"), os.O_RDWR)


def _blocked(fd: int):
    def acquire() -> object:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return fd

    return acquire


class _Holder:
    """Shared flocks on fresh fds of this process.

    flock binds to the open file description, so the primitive's own fds
    conflict with these exactly as with a holder in another process.
    """

    def __init__(self, home: Path, *domains: str) -> None:
        self._fds: list[int] = []
        try:
            for domain in domains:
                self._fds.append(os.open(_lock_path(home, domain), os.O_RDWR))
                fcntl.flock(self._fds[-1], fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BaseException:
            self.release()
            raise

    def release(self) -> None:
        # closing the last fd drops the flock, as process death does
        while self._fds:
            os.close(self._fds.pop())


def _start_target_holder(home: Path) -> _Holder:
    return _Holder(home, "target")


def _start_holder(home: Path) -> _Holder:
    return _Holder(home, "planner-active", "target")


def test_non_retention_holder_keeps_original_typed_error(tmp_path: Path) -> None:
    (tmp_path / "storage-format.json").write_text('{"writer_epoch":11}')
    lock_dir = tmp_path / ".domain-locks"
    lock_dir.mkdir()
    target_path = lock_dir / domain_lock_name(RETENTION_HOME_ID, "target")
    target_path.touch()
    holder = _start_target_holder(tmp_path)
    target = _target(tmp_path)
    try:
        error = RuntimeError("original")
        with pytest.raises(RuntimeError, match="original"):
            acquire_after_retention_yield(
                tmp_path, _blocked(target), lambda _: error
            )
        assert not (lock_dir / domain_lock_name(RETENTION_HOME_ID, "planner-active")).exists()
        assert not (lock_dir / domain_lock_name(RETENTION_HOME_ID, "user-open-request")).exists()
    finally:
        os.close(target)
        holder.release()


def test_request_ack_and_retry_releases_the_target(tmp_path: Path) -> None:
    _prepare(tmp_path)
    holder = _start_holder(tmp_path)
    target = _target(tmp_path)
    now = [0.0]
    waits = 0
    sent = False

    def clock() -> float:
        return now[0]

    def wait(_: float) -> None:
        nonlocal waits, sent
        waits += 1
        if not sent:
            holder.release()
            sent = True
        now[0] += 0.1

    try:
        assert acquire_after_retention_yield(
            tmp_path, _blocked(target), lambda exc: exc,
            clock=clock, wait=wait,
        ) == target
        assert waits == 1
    finally:
        os.close(target)
        holder.release()


def test_timeout_then_retry_can_safely_succeed(tmp_path: Path) -> None:
    _prepare(tmp_path)
    holder = _start_holder(tmp_path)
    target = _target(tmp_path)
    now = [0.0]

    def wait(_: float) -> None:
        holder.release()
        now[0] = 3.0

    try:
        assert acquire_after_retention_yield(
            tmp_path, _blocked(target), lambda exc: exc,
            clock=lambda: now[0], wait=wait,
        ) == target
    finally:
        os.close(target)
        holder.release()


def test_timeout_with_active_planner_is_a_retention_yield_error(tmp_path: Path) -> None:
    _prepare(tmp_path)
    holder = _start_holder(tmp_path)
    target = _target(tmp_path)
    now = [3.0]
    try:
        with pytest.raises(RetentionYieldError, match="did not yield"):
            acquire_after_retention_yield(
                tmp_path, _blocked(target), lambda exc: exc,
                clock=lambda: now[0], wait=lambda _: now.__setitem__(0, 6.0),
            )
    finally:
        os.close(target)
        holder.release()


def test_planner_crash_releases_the_target(tmp_path: Path) -> None:
    _prepare(tmp_path)
    _start_holder(tmp_path).release()  # the planner dies holding its locks
    target = _target(tmp_path)
    try:
        assert acquire_after_retention_yield(
            tmp_path, _blocked(target), lambda exc: exc,
            clock=lambda: 3.0, wait=lambda _: None,
        ) == target
    finally:
        os.close(target)



def test_planner_that_ends_its_pass_after_the_refusal_does_not_refuse_the_user(
    tmp_path: Path,
) -> None:
    # The planner releases its target and then planner-active between the
    # user's refused try and the active-planner check (a listing once dropped
    # an idle session from `list_sessions` this way).
    _prepare(tmp_path)
    holder = _start_holder(tmp_path)
    target = _target(tmp_path)
    tries = 0

    def acquire() -> object:
        nonlocal tries
        tries += 1
        try:
            return _blocked(target)()
        except BlockingIOError:
            if tries == 1:
                holder.release()
            raise

    try:
        try:
            result = acquire_after_retention_yield(
                tmp_path, acquire, lambda exc: RuntimeError("refused"),
                clock=lambda: 0.0, wait=lambda _: None,
            )
        except RuntimeError as exc:
            result = exc
        assert result == target, "a finished planner must not refuse the user"
    finally:
        os.close(target)
        holder.release()


def test_new_planner_pass_after_a_failed_retry_still_yields_to_the_user(
    tmp_path: Path,
) -> None:
    # One pass ends after the user's refusal and the next pass takes the
    # target before the user's retry: the user must wait for that pass to
    # yield instead of getting "in use".
    _prepare(tmp_path)
    first_pass = _start_holder(tmp_path)
    second_pass = None
    target = _target(tmp_path)
    tries = 0

    def acquire() -> object:
        nonlocal tries, second_pass
        tries += 1
        if tries == 2:
            second_pass = _start_holder(tmp_path)
        try:
            return _blocked(target)()
        except BlockingIOError:
            if tries == 1:
                first_pass.release()
            raise

    def wait(_: float) -> None:
        # the second pass sees the user request and yields.
        second_pass.release()

    try:
        try:
            result = acquire_after_retention_yield(
                tmp_path, acquire, lambda exc: RuntimeError("refused"),
                clock=lambda: 0.0, wait=wait,
            )
        except RuntimeError as exc:
            result = exc
        assert result == target, "a new planner pass must yield, not refuse the user"
    finally:
        os.close(target)
        for holder in (first_pass, second_pass):
            if holder is not None:
                holder.release()


@pytest.mark.asyncio
@pytest.mark.retention_on_loop_allowed
async def test_on_loop_contention_keeps_typed_refusal_before_wait(tmp_path: Path) -> None:
    _prepare(tmp_path)
    holder = _start_holder(tmp_path)
    target = _target(tmp_path)
    waited = False

    def wait(_: float) -> None:
        nonlocal waited
        waited = True

    try:
        with pytest.raises(LookupError, match="refused"):
            acquire_after_retention_yield(
                tmp_path, _blocked(target), lambda exc: LookupError("refused"), wait=wait
            )
        assert not waited
    finally:
        os.close(target)
        holder.release()


def test_epoch_ten_keeps_old_refusal_without_handshake_files(tmp_path: Path) -> None:
    (tmp_path / "storage-format.json").write_text('{"writer_epoch":10}')
    lock_dir = tmp_path / ".domain-locks"
    lock_dir.mkdir()
    target_path = lock_dir / domain_lock_name(RETENTION_HOME_ID, "target")
    target_path.touch()
    holder = _start_target_holder(tmp_path)
    target = os.open(target_path, os.O_RDWR)
    try:
        with pytest.raises(RuntimeError, match="original"):
            acquire_after_retention_yield(
                tmp_path, _blocked(target), lambda _: RuntimeError("original")
            )
        assert not (lock_dir / domain_lock_name(RETENTION_HOME_ID, "planner-active")).exists()
        assert not (lock_dir / domain_lock_name(RETENTION_HOME_ID, "user-open-request")).exists()
    finally:
        os.close(target)
        holder.release()


@pytest.mark.asyncio
@pytest.mark.retention_on_loop_allowed
async def test_on_loop_contention_refuses_before_request_flock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "storage-format.json").write_text('{"writer_epoch":11}')
    lock_dir = tmp_path / ".domain-locks"
    lock_dir.mkdir()
    (lock_dir / domain_lock_name(RETENTION_HOME_ID, "user-open-request")).touch()
    active_fd = os.open(
        lock_dir / domain_lock_name(RETENTION_HOME_ID, "planner-active"),
        os.O_RDWR | os.O_CREAT,
    )
    # test-contract: seam exercise the primitive's cheap active-lock probe
    monkeypatch.setattr("zeta.core.session_execution.retention_access._active", lambda _: active_fd)
    try:
        with pytest.raises(LookupError, match="original"):
            acquire_after_retention_yield(
                tmp_path, lambda: (_ for _ in ()).throw(BlockingIOError()),
                lambda _: LookupError("original"),
            )
    finally:
        try:
            os.close(active_fd)
        except OSError:
            pass


def test_user_open_polls_instead_of_sleeping_out_the_deadline(tmp_path: Path) -> None:
    # The planner yields at its next check; one long sleep would hold the
    # user open for the whole deadline after the planner already yielded.
    _prepare(tmp_path)
    holder = _start_holder(tmp_path)
    target = _target(tmp_path)
    now = [0.0]
    waits: list[float] = []

    def wait(seconds: float) -> None:
        waits.append(seconds)
        now[0] += seconds
        if now[0] >= 0.05:
            holder.release()

    try:
        assert acquire_after_retention_yield(
            tmp_path, _blocked(target), lambda exc: exc,
            clock=lambda: now[0], wait=wait,
        ) == target
        assert max(waits) <= 0.01, f"slept {max(waits)} s in one wait"
    finally:
        os.close(target)
        holder.release()


def test_retention_home_strips_child_levels(tmp_path: Path) -> None:
    home = tmp_path / "home"
    sessions = home / "sessions"
    assert retention_home(sessions) == home
    assert retention_home(sessions / "root" / "agents") == home
    assert retention_home(sessions / "root" / "agents" / "1" / "agents") == home
    # a non-home root keeps its parent, which has no manifest: today's refusal stays
    assert retention_home(tmp_path / "store") == tmp_path
