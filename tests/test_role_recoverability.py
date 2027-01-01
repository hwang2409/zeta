"""Negative-by-default recoverability proof for parked role roots (upgrade drain adapter)."""

from __future__ import annotations

import asyncio
import json
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.support.storage_homes import initialize_storage_home
from zeta.attention_records import AttentionRecord
from zeta.core.session import SessionManager
from zeta.core.store._step_delivery import AdmittedWatchInput, _commit_watch_input
from zeta.durable_roles import claim_role
from zeta.durable_roles.records import RoleRef
from zeta.durable_roles.recovery import ROLE_RECOVERABILITY, DrainKind, drain_kind
from zeta.project_registry import ProjectRegistry
from zeta.session_incarnation import current_owner
from zeta.watch.input import result_message

pytestmark = pytest.mark.platform

ROLE = "a" * 32
ADOPT = "b" * 32
ATTENTION = "d" * 32
ATTEMPT = "e" * 32
STAMP = "2026-01-01T00:00:00+00:00"
CASES = ("accepted", "staged_input", "running_child", "corrupt_doc", "missing_ref", "not_role_root")


def _write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    path.write_text(json.dumps(value), encoding="utf-8")
    path.chmod(0o600)


def _lifecycle(root: str, run: str, state: str, **fields) -> dict:
    return {
        "handle": f"{root}:{run}", "depth": run.count(":") + 1, "state": state, "started_at": STAMP,
        "agent_type": "general", "current_step": "work", **fields,
    }


def _suspended(resume_mode: str, **fields) -> dict:
    return {
        "suspension_episode": 1, "resume_mode": resume_mode, "suspension_reason": "owner_lost",
        "suspended_at": STAMP, **fields,
    }


def _tree(home: Path, root: str, *, running: bool) -> None:
    """A committed tree: parked lead, suspended active/blocked and idle children, one completed child."""
    base = home / "sessions" / root / "agents"
    _write(base / "1" / "agent_lifecycle.json", _lifecycle(root, "1", "parked", parked_count=1))
    _write(base / "1" / "agents" / "1" / "agent_lifecycle.json", _lifecycle(
        root, "1:1", "suspended", **_suspended("active", recovery_blocked="saved model or account is unavailable"),
    ))
    _write(base / "2" / "agent_lifecycle.json", (
        _lifecycle(root, "2", "running") if running else _lifecycle(root, "2", "suspended", **_suspended("idle"))
    ))
    _write(base / "3" / "agent_lifecycle.json", _lifecycle(root, "3", "completed", finished_at=STAMP))


def _stage_watch_input(manager: SessionManager, home: Path, root: str) -> None:
    owner = current_owner(home, root)
    watch_id = "c" * 32
    result = {"selector": "gh_run", "repo": "owner/repo", "run_id": 1, "attempt": 1, "conclusion": "success"}
    data = {
        "kind": "watch_result", "origin": "notification", "result_id": watch_id,
        "owner": {"session_id": root, "incarnation_id": owner.source_incarnation_id, "run_id": None},
        "scope": {"principal": "host"}, "result": result,
    }
    with manager.open(root).store as store:
        # test-contract: seam commit one accepted watch input the provider has not consumed yet.
        _commit_watch_input(store, AdmittedWatchInput(
            data, result_message(watch_id, result), ("codex", "gpt-5.6-sol"),
            store.conversation_generation, nullcontext,
        ))
        assert store.delivery_fold.staged_watch_inputs


def _home(tmp_path: Path, case: str) -> tuple[Path, str]:
    home = tmp_path / "home"
    initialize_storage_home(home)
    manager = SessionManager(home)
    registry = ProjectRegistry(home / "projects")
    project = registry.create_project("role", "recoverability", str(home)).project_id
    root = manager.create(provider="codex", model="gpt-5.6-sol", cwd=home, project_id=project)
    root.store.close()
    root_id = root.metadata.session_id
    _tree(home, root_id, running=case == "running_child")
    _write(home / "sessions" / root_id / "attention" / f"{ATTENTION}.json", AttentionRecord(
        id=ATTENTION, created_at=STAMP, session_id=root_id, project_id=project, entry_id=None, entry_seq=None,
        lane="test", title="title", why="why", options=(), recommendation=None, status="open",
    ).to_dict())
    refs = (RoleRef("attention", root_id, ATTENTION), RoleRef("child", root_id, f"{root_id}:1:1"))
    with claim_role(registry, project, ROLE) as claim:
        claim.switch(expected=None, switch_id=ADOPT, new_root=root_id, refs=refs, permit=lambda *_: True)
    match case:
        case "staged_input":
            _stage_watch_input(manager, home, root_id)
        case "corrupt_doc":
            document = registry.root / project / "durable_roles.json"
            document.write_bytes(document.read_bytes().replace(b'"generation":1', b'"generation":true'))
        case "missing_ref":
            (home / "sessions" / root_id / "attention" / f"{ATTENTION}.json").unlink()
        case "not_role_root":
            other = manager.create(provider="codex", model="gpt-5.6-sol", cwd=home, project_id=project)
            other.store.close()
            root_id = other.metadata.session_id
    return home, root_id


@pytest.mark.parametrize("case", CASES)
def test_only_a_fully_committed_role_root_is_recoverable(tmp_path, case):
    home, root = _home(tmp_path, case)
    sessions = sorted(path.name for path in (home / "sessions").iterdir())
    proof = ROLE_RECOVERABILITY.is_state_recoverable(home=home, session_id=root, attempt_id=ATTEMPT)
    assert proof is (case == "accepted"), case
    # The proof never writes: no new session, root stays as it was.
    assert sorted(path.name for path in (home / "sessions").iterdir()) == sessions


@pytest.mark.asyncio
async def test_proof_runs_off_loop_like_the_upgrade_caller(tmp_path):
    home, root = await asyncio.to_thread(_home, tmp_path, "accepted")
    assert await asyncio.to_thread(
        ROLE_RECOVERABILITY.is_state_recoverable, home=home, session_id=root, attempt_id=ATTEMPT,
    ) is True


def _loop(states: dict[str, str], *, role: bool) -> SimpleNamespace:
    stores = {run: SimpleNamespace(agent_lifecycle=lambda state=state: {"state": state}) for run, state in states.items()}
    owner = SimpleNamespace(active_instance_ids=frozenset(stores), store_for_run=stores.get)
    return SimpleNamespace(_background_owner=owner, _role_opened=object() if role else None)


@pytest.mark.parametrize(("states", "role", "kind"), [
    ({}, False, DrainKind("finished", True)),
    ({"r:1": "parked", "r:1:1": "parked"}, True, DrainKind("parked_recoverable", True)),
    ({"r:1": "parked", "r:2": "running"}, True, DrainKind("finished", False)),
    ({"r:1": "parked"}, False, DrainKind("finished", False)),
])
def test_drain_kind_drains_only_parked_role_trees(states, role, kind):
    assert drain_kind(_loop(states, role=role)) == kind
