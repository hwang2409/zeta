"""The repo election and cadence survive a process losing its lease."""
from __future__ import annotations

import multiprocessing
from pathlib import Path

import pytest

from tests.support.owned import hang_guard
from zeta.storage_format import open_writer
from zeta.watch.polling import RateLimited, Repository, poll_repo

REPO = Repository("github.com", "owner/repo")


def _blocked_poller(home, entered, wait):
    with open_writer(home) as lease:
        def poll(_):
            entered.set()
            wait.wait(hang_guard())

        poll_repo(lease, Repository("GitHub.COM", "Owner/Repo"), {"x": 1}, poll, clock=lambda: 1000)


@pytest.mark.platform
def test_canonical_repo_election_and_interrupted_cadence_cross_process(tmp_path: Path):
    ctx = multiprocessing.get_context("spawn")
    entered = ctx.Event()
    wait = ctx.Event()
    with open_writer(tmp_path) as lease:
        proc = ctx.Process(target=_blocked_poller, args=(tmp_path, entered, wait))
        proc.start()
        try:
            assert entered.wait(hang_guard())
            called = []
            candidates = {"y": 2}
            assert not poll_repo(lease, REPO, candidates, called.append, clock=lambda: 1400)
            proc.kill()
            proc.join(hang_guard())
            assert proc.exitcode is not None and proc.exitcode < 0
            assert not poll_repo(lease, REPO, candidates, called.append, clock=lambda: 1359)
            assert called == []
            assert poll_repo(lease, REPO, candidates, called.append, clock=lambda: 1360)
            assert called == [2]
        finally:
            if proc.is_alive():
                proc.kill()
            proc.join(hang_guard())
            proc.close()


@pytest.mark.parametrize("reset_at", [0, 1800])
def test_rate_limited_repo_waits_for_later_of_reset_or_five_minutes(tmp_path: Path, reset_at: float):
    def rate_limited(_):
        raise RateLimited(reset_at)

    with open_writer(tmp_path) as lease:
        assert poll_repo(lease, REPO, {"x": 1}, rate_limited, clock=lambda: 1000)
        next_allowed = max(1300, reset_at)
        called = []
        assert not poll_repo(lease, REPO, {"y": 2}, called.append, clock=lambda: next_allowed - 1)
        assert poll_repo(lease, REPO, {"y": 2}, called.append, clock=lambda: next_allowed)
        assert called == [2]


def test_repo_batch_carries_remainder_and_starts_no_more_often_than_sixty_seconds(tmp_path: Path):
    called = []
    candidates = {str(i): i for i in range(4)}
    with open_writer(tmp_path) as lease:
        assert poll_repo(lease, REPO, candidates, called.append, clock=lambda: 1000)
        assert called == [0, 1]
        assert not poll_repo(lease, REPO, candidates, called.append, clock=lambda: 1059)
        assert poll_repo(lease, REPO, candidates, called.append, clock=lambda: 1060)
        assert called == [0, 1, 2, 3]
