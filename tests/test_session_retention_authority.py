from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from tests.support.retention_owner import _age_tree, _create_closed, _run_sweep
from tests.support.serve_close import close_serve
from tests.support.storage_homes import initialize_storage_home
from tests.test_server import _connect, _request
from tests.test_session_retention_surfaces import _hello
from zeta.core.session import SessionManager
from zeta.server import ZetaServer
from zeta.session_retention import (
    RetentionBounds,
    RetentionPlanner,
    disarm_retention,
    retention_authority,
)
from zeta.storage_format import open_writer


async def _slash(home: Path, text: str) -> dict[str, object]:
    server = ZetaServer(home=home, cwd=home, port=0, provider="codex")
    reader, writer = await _connect(server)
    try:
        await _hello(reader, writer, 1, features=["session_retention"])
        sid = (await _request(reader, writer, 2, "new_session", {"provider": "codex"}))[-1]["result"]["session"]["session_id"]
        return (await _request(reader, writer, 3, "slash_run", {"session_id": sid, "text": text}))[-1]["result"]
    finally:
        writer.close()
        await writer.wait_closed()
        await close_serve(server)


@pytest.mark.asyncio
@pytest.mark.parametrize(("epoch", "writes"), [(11, True), (10, False)])
async def test_public_authority_table(tmp_path: Path, epoch: int, writes: bool) -> None:
    home = tmp_path / "home"
    initialize_storage_home(home)
    (home / "storage-format.json").write_text(f'{{"writer_epoch":{epoch}}}\n')
    if epoch == 11:
        def seed_preview() -> None:
            lease = open_writer(home)
            try:
                planner = RetentionPlanner(home, lease)
                try:
                    assert planner.run_pass(days=30).complete
                finally:
                    planner.close()
            finally:
                lease.close()
        await asyncio.to_thread(seed_preview)
    arm = home / "retention-arm.json"
    history = home / "retention-history.jsonl"
    arm_result = await _slash(home, "/retention arm")
    disarm_result = await _slash(home, "/retention disarm")
    if writes:
        assert arm_result["kind"] == "output"
        assert disarm_result["kind"] == "output"
        assert "disabled" in disarm_result["text"]
        assert not arm.exists()
        assert history.exists()
        assert '"mode":"disarmed"' in history.read_text()
    else:
        assert not arm.exists()
        assert not history.exists()

@pytest.mark.asyncio
async def test_authority_zero_to_thirty_requires_fresh_preview(tmp_path: Path) -> None:
    home = tmp_path / "home"
    initialize_storage_home(home)
    (home / "storage-format.json").write_text('{"writer_epoch":11}\n')

    def cycle() -> tuple[bool, bool, bool]:
        lease = open_writer(home)
        try:
            planner = RetentionPlanner(home, lease)
            try:
                assert planner.run_pass(days=30).complete
            finally:
                planner.close()
            # an unarmed completed preview is also invalidated by disabling retention
            assert disarm_retention(home, lease).applied
            stale = retention_authority(home, lease, days=lambda: 30).applied
            planner = RetentionPlanner(home, lease)
            try:
                fresh = planner.run_pass(days=30).complete
            finally:
                planner.close()
            reapplied = retention_authority(home, lease, days=lambda: 30).applied
            return stale, fresh, reapplied
        finally:
            lease.close()

    stale, fresh, reapplied = await asyncio.to_thread(cycle)
    assert not stale
    assert fresh
    assert reapplied


@pytest.mark.asyncio
async def test_slash_arm_with_days_zero_disarms(tmp_path: Path) -> None:
    home = tmp_path / "home"
    initialize_storage_home(home)
    (home / "storage-format.json").write_text('{"writer_epoch":11}\n')

    def seed_armed() -> None:
        with open_writer(home) as lease:
            with RetentionPlanner(home, lease) as planner:
                assert planner.run_pass(days=30).complete
            assert retention_authority(home, lease, days=lambda: 30).applied

    await asyncio.to_thread(seed_armed)
    (home / "settings.toml").write_text("[retention]\ndays = 0\n")
    result = await _slash(home, "/retention arm")
    # serve's own owner may disarm first; either way the arm is gone and nothing was armed
    assert result["text"] in {"retention disabled", "retention already disabled"}
    assert not (home / "retention-arm.json").exists()
    assert '"mode":"armed"' not in (home / "retention-history.jsonl").read_text().splitlines()[-1]


def _armed_old_home(home: Path, count: int, armed_days: int, young: int = 0) -> list[str]:
    initialize_storage_home(home)
    (home / "storage-format.json").write_text('{"writer_epoch":11}\n')
    manager = SessionManager(home)
    roots = [_create_closed(manager, [], name=f"old-{i}") for i in range(count)]
    for i in range(young):
        _create_closed(manager, [], name=f"young-{i}")
    for root in roots:
        _age_tree(home / "sessions" / root, days=100)
    with open_writer(home) as lease:
        with RetentionPlanner(home, lease) as planner:
            _run_sweep(planner, days=armed_days)
        assert retention_authority(home, lease, days=lambda: armed_days).applied
    return roots


def _remaining(home: Path) -> set[str]:
    return {path.name for path in (home / "sessions").iterdir()}


def test_days_change_disarms_instead_of_deleting_under_the_old_arm(tmp_path: Path) -> None:
    home = tmp_path / "home"
    roots = _armed_old_home(home, 2, armed_days=365)  # the armed preview lists nothing
    with open_writer(home) as lease, RetentionPlanner(home, lease) as planner:
        for _ in range(20):
            planner.run_pass(days=30)
    assert _remaining(home) >= set(roots), "deleted under an arm made for different days"
    assert not (home / "retention-arm.json").exists()
    assert '"mode":"disarmed"' in (home / "retention-history.jsonl").read_text()


def _run_to_removal(home: Path, lease, days: int) -> None:
    state = home / "retention-state.json"
    with RetentionPlanner(home, lease) as planner:
        for _ in range(200):
            planner.run_pass(days=days)
            if state.exists() and json.loads(state.read_text())["phase"] == "removing":
                return
    raise AssertionError("retention never reached the removing phase")


def test_days_change_mid_removal_finishes_only_the_reserved_root(tmp_path: Path) -> None:
    home = tmp_path / "home"
    roots = _armed_old_home(home, 3, armed_days=30)
    with open_writer(home) as lease:
        _run_to_removal(home, lease, days=30)
        reserved = set(roots) - _remaining(home)
        assert len(reserved) == 1
        # a restart with new days while the reserved root is being removed
        with RetentionPlanner(home, lease) as planner:
            for _ in range(200):
                planner.run_pass(days=10)
    assert _remaining(home) >= set(roots) - reserved, "deleted under an arm made for different days"
    assert not (home / "retention-arm.json").exists()


def test_restart_mid_removal_with_same_days_keeps_the_arm(tmp_path: Path) -> None:
    home = tmp_path / "home"
    roots = _armed_old_home(home, 3, armed_days=30, young=4)
    with open_writer(home) as lease:
        _run_to_removal(home, lease, days=30)
        # a new process with the same days; its sweep takes more than one pass
        bounds = RetentionBounds(roots_advanced=1, metadata_candidates=1)
        with RetentionPlanner(home, lease, bounds=bounds) as planner:
            for _ in range(400):
                planner.run_pass(days=30)
    assert (home / "retention-arm.json").exists(), "a restart with unchanged days disarmed"
    assert not set(roots) & _remaining(home), "the arm stopped deleting old sessions"
