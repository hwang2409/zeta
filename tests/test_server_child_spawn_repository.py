"""ZETA-595: serve child_run_spawn `worktree.repository` creates the worktree in a named checkout root."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.support.owned import await_or_fail
from tests.test_server_idempotent_child_spawn import (
    _IDEMPOTENT_FEATURES,
    _GatedBackend,
    _git,
    _init_repo,
    _serve_session,
)
from zeta import storage_format
from zeta.core.child_spawn_operation import (
    OPERATIONS_DIR,
    OPERATIONS_FILE,
    ChildSpawnOperationIdentity,
)

pytest_plugins = ("tests.support.socket_fixtures",)

_FEATURES = (*_IDEMPOTENT_FEATURES, "child_run_spawn_worktree_repository_v1")


def _home(tmp_path: Path, name: str = "home") -> Path:
    home = tmp_path / name
    storage_format.advance(home, expected_epoch=0, target_epoch=21)
    return home


async def _settle(server) -> None:
    ctrl = server.controllers.attached().control
    if ctrl._notification_task is not None and not ctrl._notification_task.done():
        await await_or_fail(ctrl._notification_task, what="parent notification wake turn")


def test_identity_without_repository_keeps_the_pre_feature_digest() -> None:
    params = {
        "session_id": "s1",
        "agent_type": "general",
        "task": "t",
        "worktree": {"name": "w1", "base": "main"},
    }
    # Pinned from origin/main 7a3f45978, before `repository` existed.
    identity = ChildSpawnOperationIdentity.from_wire("op-1", params)
    assert identity.request_identity_digest == (
        "7d00edb88f1a9150591494ad60ce340c4c39dc3c5e8c6e2dbd4fdee06c064cdc"
    )
    with_repository = ChildSpawnOperationIdentity.from_wire(
        "op-1", {**params, "worktree": {**params["worktree"], "repository": "/r"}}
    )
    assert with_repository.request_identity_digest != identity.request_identity_digest


@pytest.mark.asyncio
async def test_malformed_or_unnegotiated_repository_is_invalid_params(tmp_path: Path) -> None:
    tmp_path = tmp_path.resolve()
    repo = tmp_path / "repo"
    other = tmp_path / "other"
    _init_repo(repo)
    _init_repo(other)

    def params(session_id: str, repository: object, op: str) -> dict[str, object]:
        return {
            "session_id": session_id,
            "agent_type": "general",
            "task": "bad repository",
            "worktree": {"name": "wt-bad", "base": "main", "repository": repository},
            "operation_id": op,
        }

    backend = _GatedBackend()
    backend.release.set()
    async with _serve_session(
        tmp_path, backend, cwd=repo, home=_home(tmp_path, "home-off")
    ) as (server, client, session_id, hello):
        assert "child_run_spawn_worktree_repository_v1" not in hello["capabilities"]["features"]
        reply = await client.request(3, "child_run_spawn", params(session_id, str(other), "op-off"))
        assert reply["error"]["code"] == -32602
        store = server.controllers.attached().runtime.loop.store
        assert not (store.session_dir / OPERATIONS_DIR / OPERATIONS_FILE).exists()

    async with _serve_session(
        tmp_path, backend, cwd=repo, home=_home(tmp_path), features=_FEATURES
    ) as (server, client, session_id, hello):
        assert "child_run_spawn_worktree_repository_v1" in hello["capabilities"]["features"]
        for req_id, bad in enumerate(
            (
                "other",
                f"{tmp_path}/repo/../other",
                f"{other}\0",
                "/" + "a" * 4096,
                "",
                7,
            ),
            start=4,
        ):
            reply = await client.request(req_id, "child_run_spawn", params(session_id, bad, f"op-{req_id}"))
            assert reply["error"]["code"] == -32602, (bad, reply)
        store = server.controllers.attached().runtime.loop.store
        assert not (store.session_dir / OPERATIONS_DIR / OPERATIONS_FILE).exists()
    for root in (repo, other):
        assert not (root / ".worktrees").exists()


@pytest.mark.asyncio
async def test_a_path_that_is_not_a_checkout_root_creates_nothing_on_both_paths(
    tmp_path: Path,
) -> None:
    tmp_path = tmp_path.resolve()
    repo = tmp_path / "repo"
    other = tmp_path / "other"
    _init_repo(repo)
    _init_repo(other)
    (other / "sub").mkdir()
    linked = tmp_path / "linked"
    _git(other, "worktree", "add", "-q", "-b", "linked", str(linked), "main")
    link = tmp_path / "link"
    link.symlink_to(other)
    bare = tmp_path / "bare"
    bare.mkdir()
    _git(bare, "init", "-q", "--bare", str(bare / ".git"))
    superproject = tmp_path / "super"
    _init_repo(superproject)
    _git(
        superproject, "-c", "protocol.file.allow=always",
        "submodule", "add", "-q", str(other), "mod",
    )
    submodule = superproject / "mod"
    cases = {
        "subdir": other / "sub",
        "linked": linked,
        "symlink": link,
        "missing": tmp_path / "missing",
        "bare": bare,
        "submodule": submodule,
    }

    backend = _GatedBackend()
    backend.release.set()
    async with _serve_session(
        tmp_path, backend, cwd=repo, home=_home(tmp_path), features=_FEATURES
    ) as (server, client, session_id, _hello):
        req_id = 3
        for label, candidate in cases.items():
            for with_op in (True, False):
                req_id += 1
                name = f"wt-{label}-{int(with_op)}"
                spawn = {
                    "session_id": session_id,
                    "agent_type": "general",
                    "task": f"refused {label}",
                    "worktree": {"name": name, "base": "main", "repository": str(candidate)},
                    **({"operation_id": f"op-{name}"} if with_op else {}),
                }
                reply = await client.request(req_id, "child_run_spawn", spawn)
                assert reply["error"]["code"] == -32602, (label, with_op, reply)
                assert reply["error"]["data"] == {"code": "invalid_params"}, reply
                for root in (repo, other, linked, superproject, submodule, bare):
                    assert not (root / ".worktrees" / name).exists(), (label, root)
        await _settle(server)
    for root in (repo, other, superproject, submodule, bare):
        assert not (root / ".worktrees").exists()


@pytest.mark.asyncio
async def test_worktree_is_created_in_the_named_repository_and_retries_by_identity(
    tmp_path: Path,
) -> None:
    tmp_path = tmp_path.resolve()
    repo = tmp_path / "repo"
    other = tmp_path / "other"
    _init_repo(repo)
    other_sha = _init_repo(other)
    home = _home(tmp_path)
    spawn = {
        "session_id": "",
        "agent_type": "general",
        "task": "work in the other repository",
        "worktree": {"name": "wt-b", "base": "main", "repository": str(other)},
        "operation_id": "op-b",
    }
    expected = {
        "path": str(other / ".worktrees" / "wt-b"),
        "branch": "wt-b",
        "base": "main",
        "base_sha": other_sha,
    }

    backend = _GatedBackend()
    async with _serve_session(
        tmp_path, backend, cwd=repo, home=home, features=_FEATURES
    ) as (server, client, session_id, _hello):
        spawn["session_id"] = session_id
        joined = await client.request(3, "session_history_and_subscribe", {"session_id": session_id})
        assert "result" in joined, joined
        first = await client.request(4, "child_run_spawn", spawn)
        assert "result" in first, first
        run_id = first["result"]["data"]["run_id"]
        assert first["result"]["data"] == {
            "accepted": True, "run_id": run_id, "duplicate": False, "worktree": expected,
        }
        await await_or_fail(backend.started.wait(), what="child started in the other repository")
        assert Path(expected["path"]).is_dir()
        assert not (repo / ".worktrees").exists()

        for req_id, worktree in (
            (5, {"name": "wt-b", "base": "main", "repository": str(repo)}),
            (6, {"name": "wt-b", "base": "main"}),
        ):
            conflict = await client.request(req_id, "child_run_spawn", {**spawn, "worktree": worktree})
            assert conflict["error"]["code"] == -32005, conflict
            assert conflict["error"]["data"]["code"] == "child_run_spawn_operation_conflict"
        assert not (repo / ".worktrees").exists()

        # Without operation_id the same field reaches the non-idempotent create path.
        plain = await client.request(
            7,
            "child_run_spawn",
            {
                "session_id": session_id,
                "agent_type": "general",
                "task": "plain spawn in the other repository",
                "worktree": {"name": "wt-plain", "base": "main", "repository": str(other)},
            },
        )
        assert "result" in plain, plain
        plain_run = plain["result"]["data"]["run_id"]
        assert plain["result"]["data"]["worktree"]["path"] == str(other / ".worktrees" / "wt-plain")

        backend.release.set()
        ended = await client.event("child_ended", {"run_id": run_id})
        assert ended["child"]["worktree"] == {**expected, "state": "removed"}
        assert not Path(expected["path"]).exists()
        await client.event("child_ended", {"run_id": plain_run})
        await _settle(server)

    # After a restart the exact retry answers from the stored operation, whatever the shell directory is.
    backend2 = _GatedBackend()
    backend2.release.set()
    async with _serve_session(
        tmp_path, backend2, cwd=repo, home=home, features=_FEATURES, session_id=spawn["session_id"]
    ) as (server2, client2, _sid, _hello2):
        await _settle(server2)
        dup = await client2.request(8, "child_run_spawn", spawn)
        assert dup["result"]["data"] == {
            "accepted": True, "run_id": run_id, "duplicate": True, "worktree": expected,
        }
    assert not (repo / ".worktrees").exists()
    assert not Path(expected["path"]).exists()
