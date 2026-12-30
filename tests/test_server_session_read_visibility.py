"""One visibility rule for stored-session reads and resume over the real serve socket.

The scope of every connection is serve's launch scope; see ``zeta.server.session_visibility``.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
from pathlib import Path

import pytest

from tests.support.owned import await_or_fail
from tests.support.serve_close import close_serve
from tests.support.serve_contract import ServeClient
from tests.test_server_agent_catalog import _child
from tests.test_server_session_park import _until
from tests.test_server_session_read import Harness, out_of_scope
from zeta.core.session_execution import execution_owner_state
from zeta.core.session_files import child_directory, session_root
from zeta.project_registry import ProjectRegistry
from zeta.server.handlers import lifecycle
from zeta.server.session_controllers import _MultiGrace
from zeta.server.session_visibility import ReadScope, require_stored_visible

FEATURES = [
    "serve_observers", "session_history_read_v1", "state_read_v1", "session_cwd",
    "multi_controller", "resume_attach",
]


async def connect(harness: Harness, *, role: str = "controller", features: list[str] = FEATURES) -> ServeClient:
    reader, writer = await asyncio.open_unix_connection(str(harness.server.socket_path), limit=2 * 1024 * 1024)
    harness.writers.append(writer)
    client = ServeClient(reader, writer)
    hello = {"protocol_version": "1.2", "features": features}
    if role == "observer":
        hello["role"] = "observer"
    reply = await client.request("hello", "hello", hello)
    assert "result" in reply, reply
    return client


async def call(client: ServeClient, method: str, session_id: str, request_id: str) -> dict:
    params: dict = {"session_id": session_id}
    if method == "state_session":
        params["collection"] = "agents"
    return await client.request(request_id, method, params)


def outcome(reply: dict) -> str:
    if "result" in reply:
        return "allow"
    if "data" not in reply["error"] and "working directory no longer exists" in reply["error"]["message"]:
        return "cwd_missing"  # visible, then refused by resume itself
    return reply["error"]["data"]["code"]


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["session_history_read", "state_session", "resume"])
@pytest.mark.parametrize("launch", ["project", "projectless"])
async def test_one_rule_for_read_and_resume(tmp_path: Path, launch: str, method: str) -> None:
    """rows: same project, other project, no project, absent; for a project launch and a
    project-less launch (a connection without project)."""
    harness = await asyncio.to_thread(Harness, tmp_path, launch_project=launch == "project")
    same = await asyncio.to_thread(harness.session, harness.project, 1)
    other = await asyncio.to_thread(harness.session, harness.other_project, 1)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    none = await asyncio.to_thread(harness.session, None, 1, cwd=elsewhere)  # its cwd is in no project
    scope = harness.project if launch == "project" else None
    # refusals first: an allowed resume attaches, which must not move the scope
    rows = [("absent", "0" * 32, "session_not_found")]
    if launch == "project":
        rows += [("other", other, "session_out_of_scope"), ("none", none, "session_out_of_scope"), ("same", same, "allow")]
    else:
        rows += [("other", other, "session_out_of_scope"), ("project", same, "session_out_of_scope"), ("same", none, "allow")]
    try:
        await harness.server.start()
        client = await connect(harness, role="controller" if method == "resume" else "observer")
        replies = {name: await call(client, method, session_id, name) for name, session_id, _ in rows}
        assert {name: outcome(reply) for name, reply in replies.items()} == {name: want for name, _, want in rows}
        for name, session_id, expected in rows:
            if expected == "session_out_of_scope":
                assert replies[name].get("error") == out_of_scope(session_id, scope), name
            elif expected == "session_not_found":
                assert replies[name]["error"]["code"] == -32602
    finally:
        await close_serve(harness.server, *harness.writers)


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["session_history_read", "state_session", "resume"])
async def test_projectless_session_counts_as_the_project_its_cwd_resolves_into(tmp_path: Path, method: str) -> None:
    """The resolver uses the real path: symlinks are followed and ``..`` removed, and a cwd
    that no longer exists is matched by that path. A project_id that is no longer in the
    registry counts as no project."""
    harness = await asyncio.to_thread(Harness, tmp_path, launch_project=True)
    launch = harness.server.controllers.attached().runtime.cwd
    elsewhere = tmp_path / "elsewhere"
    (launch / "sub").mkdir()
    elsewhere.mkdir()
    (tmp_path / "link-in").symlink_to(launch / "sub")
    (launch / "link-out").symlink_to(elsewhere)
    registry = ProjectRegistry(harness.server.home / "projects")
    deleted = (await asyncio.to_thread(registry.create_project, "deleted", "repo")).project_id
    await asyncio.to_thread(shutil.rmtree, harness.server.home / "projects" / deleted)
    cases = {
        "outside": (None, elsewhere, "session_out_of_scope"),
        "symlink-out-of-root": (None, launch / "link-out", "session_out_of_scope"),
        "dotdot-out-of-root": (None, Path(f"{launch}/sub/../../elsewhere"), "session_out_of_scope"),
        "under-root": (None, launch / "sub", "allow"),
        "symlink-into-root": (None, tmp_path / "link-in", "allow"),
        "missing-under-root": (None, launch / "gone", "allow"),
        "deleted-project-under-root": (deleted, launch, "allow"),
    }
    ids = {}
    for name, (project_id, cwd, _) in cases.items():
        ids[name] = await asyncio.to_thread(harness.session, project_id, 1, cwd=cwd)
    try:
        await harness.server.start()
        client = await connect(harness, role="controller" if method == "resume" else "observer")
        replies = {name: await call(client, method, ids[name], name) for name in cases}
        expected = {name: want for name, (_, _, want) in cases.items()}
        if method == "resume":
            expected["missing-under-root"] = "cwd_missing"
        assert {name: outcome(reply) for name, reply in replies.items()} == expected
        for name, (_, _, want) in cases.items():
            if want == "session_out_of_scope":
                assert replies[name].get("error") == out_of_scope(ids[name], harness.project), name
    finally:
        await close_serve(harness.server, *harness.writers)


def _snapshot(home: Path, session_id: str) -> list[tuple[str, int, int]]:
    root = home / "sessions" / session_id
    entries = []
    for directory, _, files in os.walk(root):
        for name in files:
            info = (Path(directory) / name).lstat()
            entries.append((str(Path(directory, name).relative_to(root)), info.st_size, info.st_mtime_ns))
    return sorted(entries)


SINGLE = ["serve_observers", "session_history_read_v1", "state_read_v1", "session_cwd"]
CONTROLLER_MODES = {
    "multi": FEATURES,
    "single-plain": SINGLE,
    "single-resume_attach": [*SINGLE, "resume_attach"],
    "single-resume_attach-session_park": [*SINGLE, "resume_attach", "session_park"],
}


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", list(CONTROLLER_MODES))
@pytest.mark.parametrize("attached", [False, True], ids=["idle", "attached"])
async def test_refused_resume_has_no_side_effect(tmp_path: Path, attached: bool, mode: str) -> None:
    harness = await asyncio.to_thread(Harness, tmp_path, launch_project=True)
    same = await asyncio.to_thread(harness.session, harness.project, 1)
    other = await asyncio.to_thread(harness.session, harness.other_project, 1)
    try:
        await harness.server.start()
        controller = await connect(harness, features=CONTROLLER_MODES[mode])
        assert (harness.server.controllers.controller_mode == "multi") == (mode == "multi")
        if attached:
            assert "result" in await controller.request("attach", "resume", {"session_id": same})
        record = harness.server.controllers.resident(same) if attached else None
        runtime = None if mode == "multi" else harness.server.controllers.attached().runtime
        before = await asyncio.to_thread(_snapshot, harness.server.home, other)
        sessions_before = sorted(os.listdir(harness.server.home / "sessions"))
        reply = await controller.request("refused", "resume", {"session_id": other})
        assert reply.get("error") == out_of_scope(other, harness.project)
        assert await asyncio.to_thread(_snapshot, harness.server.home, other) == before, "nothing written"
        assert sorted(os.listdir(harness.server.home / "sessions")) == sessions_before
        with session_root(harness.server.home / "sessions") as root, child_directory(root, other) as fd:
            assert execution_owner_state(fd) is None, "no lease taken"
        assert harness.server.controllers.resident(other) is None
        if attached:
            assert harness.server.controllers.resident(same) is record, "the attached session stays"
        if runtime is not None:
            assert harness.server.controllers.attached().runtime is runtime, "no swap"
            assert harness.server.parking.get(same) is None, "nothing parked"
        status = (await controller.request("status", "status", {}))["result"]
        assert (status.get("session") or {}).get("session_id") == (same if attached else None)
    finally:
        await close_serve(harness.server, *harness.writers)


@pytest.mark.asyncio
async def test_created_in_another_project_reaches_only_itself(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A session that new_session creates in project Q does not widen the scope to Q:
    only that session is reachable, as the connection's own session and while resident."""
    harness = await asyncio.to_thread(Harness, tmp_path, launch_project=True)
    q_root = tmp_path / "q"
    q_root.mkdir()
    q_project = (await asyncio.to_thread(
        ProjectRegistry(harness.server.home / "projects").create_project, "gamma", "repo", str(q_root.resolve()),
    )).project_id
    q_other = await asyncio.to_thread(harness.session, q_project, 1)
    expire = asyncio.Event()

    async def held_deadline() -> None:
        await await_or_fail(expire.wait(), what="grace deadline", timeout=60)

    try:
        await harness.server.start()
        owner = await connect(harness)
        created = await owner.request("new", "new_session", {"cwd": str(q_root)})
        assert created["result"]["session"]["project_id"] == q_project, created
        created_id = created["result"]["session"]["session_id"]

        # its own session reads through the resident methods; by-id state reads and other
        # Q sessions stay out of scope
        assert "result" in await owner.request("own-history", "session_history", {"session_id": created_id})
        reply = await call(owner, "state_session", created_id, "own-state")
        assert reply.get("error") == out_of_scope(created_id, harness.project)
        for method in ("session_history_read", "state_session", "resume"):
            reply = await call(owner, method, q_other, f"q-{method}")
            assert reply.get("error") == out_of_scope(q_other, harness.project), method
        observer = await connect(harness, role="observer")
        reply = await call(observer, "state_session", created_id, "not-own")
        assert reply.get("error") == out_of_scope(created_id, harness.project)

        # reconnect within the grace: the resident session resumes
        record = harness.server.controllers.resident(created_id)
        assert record is not None
        # test-contract: seam an event in place of the wall-clock grace deadline.
        monkeypatch.setattr(record.control, "_grace_deadline", held_deadline)
        await await_or_fail(owner.close(), what="drop the controller")
        await _until(lambda: isinstance(harness.server.controllers.owner_of(record), _MultiGrace), "idle grace")
        reclaimer = await connect(harness)
        resumed = await reclaimer.request("reclaim", "resume", {"session_id": created_id})
        assert outcome(resumed) == "allow", resumed

        # after the grace ends the session is stored only, and out of scope
        await await_or_fail(reclaimer.close(), what="drop the reclaimer")
        await _until(lambda: isinstance(harness.server.controllers.owner_of(record), _MultiGrace), "second grace")
        expire.set()
        await _until(lambda: record.closing, "grace expiry starts retirement")
        await await_or_fail(harness.server.controllers.wait_closed(created_id), what="grace expiry closes")
        late = await connect(harness)
        reply = await late.request("late", "resume", {"session_id": created_id})
        assert reply.get("error") == out_of_scope(created_id, harness.project)
    finally:
        expire.set()
        await close_serve(harness.server, *harness.writers)


@pytest.mark.asyncio
async def test_resume_with_unresolved_launch_scope_is_unavailable(tmp_path: Path) -> None:
    harness = await asyncio.to_thread(Harness, tmp_path, launch_project=False, registry=False)
    try:
        target = await asyncio.to_thread(harness.session, None, 1)
        await asyncio.to_thread((harness.server.home / "projects").mkdir, mode=0o755)
        await asyncio.to_thread(os.chmod, harness.server.home / "projects", 0o755)  # unsafe: scope unresolved
        await harness.server.start()
        controller = await connect(harness)
        reply = await controller.request("unsafe", "resume", {"session_id": target})
        assert reply.get("error", {}).get("data", {}).get("code") == "state_unavailable", reply
        assert reply["error"]["code"] == -32005
        assert harness.server.controllers.resident(target) is None
    finally:
        await close_serve(harness.server, *harness.writers)


@pytest.mark.asyncio
@pytest.mark.parametrize(("method", "invalid", "valid"), [
    pytest.param("rename_session", {"name": None}, {"name": "renamed"}, id="rename-type"),
    pytest.param("rename_session", {"name": "x" * 61}, {"name": "renamed"}, id="rename-length"),
    pytest.param(
        "repair_transcript", {"confirm": True, "child_run_id": 42}, {"confirm": True},
        id="repair-child-type",
    ),
    pytest.param(
        "repair_transcript", {"confirm": True, "child_run_id": "bad"}, {"confirm": True},
        id="repair-child-id",
    ),
    pytest.param(
        "state_session", {"collection": "agents", "limit": 0}, {"collection": "agents"},
        id="state-session-limit",
    ),
    pytest.param("state_agents", {"limit": 0}, {}, id="state-agents-limit"),
    pytest.param("state_background_tasks", {"limit": 0}, {}, id="state-background-tasks-limit"),
])
async def test_invalid_session_params_precede_unavailable_scope(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, method: str, invalid: dict, valid: dict,
) -> None:
    def unavailable(_projects, _cwd):
        raise OSError("launch scope discovery failed")

    monkeypatch.setattr(ReadScope, "at_launch", unavailable)
    harness = await asyncio.to_thread(Harness, tmp_path, launch_project=False, registry=False)
    try:
        target = await asyncio.to_thread(harness.session, None, 1)
        await harness.server.start()
        controller = await connect(harness)
        reply = await controller.request("invalid", method, {"session_id": target, **invalid})
        assert reply["error"]["code"] == -32602, reply
        reply = await controller.request("valid", method, {"session_id": target, **valid})
        assert reply["error"]["code"] == -32005, reply
        assert outcome(reply) == "state_unavailable"
    finally:
        await close_serve(harness.server, *harness.writers)


MOVES = {  # registration -> does the None scope move to the registered project
    "exact_root_init": True,  # achilles' first run: serve starts in the pages root, then project_init of it
    "symlinked_launch_cwd": True,  # serve starts through a symlink; the real root is registered (realpath on both sides)
    "ancestor_init": False,  # a folder above the launch cwd (~/me); a later exact-root registration still moves it
    "child_folder_init": False,
    "other_folder_init": False,
    "unrelated_registry": False,
}


@pytest.mark.asyncio
@pytest.mark.parametrize("registration", list(MOVES))
async def test_projectless_launch_scope_moves_once_only_to_the_exact_launch_root(tmp_path: Path, registration: str) -> None:
    """The scope moves None -> P once, and only when P's root is exactly the launch cwd
    (both by real path); never to an ancestor's project or a child folder's. A pair made
    before the move moves with it."""
    me = tmp_path / "me"
    root = me / "launch"
    launch = root
    if registration == "symlinked_launch_cwd":
        root.mkdir(parents=True)
        launch = tmp_path / "link"
        launch.symlink_to(root)
    harness = await asyncio.to_thread(Harness, tmp_path, launch_project=False, cwd=launch)
    elsewhere = tmp_path / "elsewhere"
    q_root = tmp_path / "q"
    for folder in (elsewhere, q_root, root / "child"):
        folder.mkdir()
    none = await asyncio.to_thread(harness.session, None, 1, cwd=elsewhere)  # in no project, ever
    registry = ProjectRegistry(harness.server.home / "projects")
    try:
        await harness.server.start()
        controller = await connect(harness)
        sibling = await connect(harness)
        # a second pair, made while the scope is still None
        assert "result" in await sibling.request("pair", "new_session", {}), "sibling pair"
        assert outcome(await call(controller, "state_session", none, "before")) == "allow"
        if registration == "unrelated_registry":
            registered = (await asyncio.to_thread(
                registry.create_project, "gamma", "repo", str(q_root.resolve()),
            )).project_id
        else:
            reader, writer = await asyncio.open_unix_connection(str(harness.server.socket_path))
            harness.writers.append(writer)
            initializer = ServeClient(reader, writer)
            init_features = {"protocol_version": "1.2", "features": [*FEATURES, "project_init_v1"]}
            assert "result" in await initializer.request("hello", "hello", init_features)
            folder = {"ancestor_init": me, "child_folder_init": root / "child", "other_folder_init": q_root}.get(
                registration, root,
            )
            initialized = await initializer.request("init", "project_init", {"directory": str(folder)})
            assert "result" in initialized, initialized
            registered = initialized["result"]["data"]["project_id"]
        stored = await asyncio.to_thread(harness.session, registered, 1)
        if MOVES[registration]:
            for client, name in ((controller, "controller"), (sibling, "sibling")):
                for method in ("state_session", "session_history_read"):
                    reply = await call(client, method, stored, f"{name}-{method}")
                    assert outcome(reply) == "allow", (name, method, reply)
            assert (await call(controller, "state_session", none, "after")).get("error") == out_of_scope(none, registered)
            assert outcome(await call(controller, "resume", stored, "resume")) == "allow"
            return
        for method in ("state_session", "session_history_read", "resume"):
            reply = await call(controller, method, stored, f"q-{method}")
            assert reply.get("error") == out_of_scope(stored, None), (registration, method, reply)
        assert outcome(await call(sibling, "state_session", none, "after")) == "allow"
        if registration == "ancestor_init":
            exact = (await asyncio.to_thread(registry.create_project, "exact", "repo", str(root.resolve()))).project_id
            in_root = await asyncio.to_thread(harness.session, exact, 1)
            assert outcome(await call(sibling, "state_session", in_root, "exact")) == "allow"
            assert (await call(controller, "state_session", stored, "ancestor")).get("error") == out_of_scope(stored, exact)
    finally:
        await close_serve(harness.server, *harness.writers)


@pytest.mark.platform
async def test_warm_agent_cursor_rechecks_by_id_scope(tmp_path, monkeypatch):
    from time import time_ns

    from zeta.server import page_snapshot

    # test-contract: seam age only the capture clock, keeping the production scope resolver live.
    monkeypatch.setattr(page_snapshot, "_capture_cutoff_ns", lambda: time_ns() + 2_000_000_000, raising=False)
    harness = await asyncio.to_thread(Harness, tmp_path, launch_project=False)
    home = harness.server.home
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    sid = await asyncio.to_thread(harness.session, None, cwd=elsewhere)
    _child(home / "sessions", f"{sid}:1")
    _child(home / "sessions", f"{sid}:2")
    try:
        await harness.server.start()
        client = await connect(harness)
        first = await client.request("first", "state_agents", {"session_id": sid, "limit": 1})
        cursor = first["result"]["next_cursor"]
        assert cursor is not None
        registry = ProjectRegistry(home / "projects")
        project = await asyncio.to_thread(registry.create_project, "exact", "repo", str(tmp_path / "launch"))
        reply = await client.request("next", "state_agents", {"session_id": sid, "cursor": cursor})
        assert reply.get("error") == out_of_scope(sid, project.project_id)
    finally:
        await close_serve(harness.server, *harness.writers)


def _files(home: Path, session_id: str) -> dict[str, bytes]:
    root = home / "sessions" / session_id
    return {
        str(path.relative_to(root)): path.read_bytes()
        for path in sorted(root.rglob("*")) if path.is_file() and not path.is_symlink()
    }


WRITES = {
    "rename_session": {"name": "renamed"},
    "delete_session": {},
    "repair_transcript": {"confirm": True},
}


@pytest.mark.asyncio
@pytest.mark.parametrize("write", list(WRITES))
async def test_writes_by_id_are_refused_exactly_when_state_session_is(tmp_path: Path, write: str) -> None:
    """rows: same project, other project, project-less outside the root, project-less under
    the root, absent. A refused write changes no file and returns no session metadata."""
    harness = await asyncio.to_thread(Harness, tmp_path, launch_project=True)
    launch = harness.server.controllers.attached().runtime.cwd
    (launch / "sub").mkdir()
    (tmp_path / "elsewhere").mkdir()
    targets = {
        "same": (harness.project, None, False),
        "other": (harness.other_project, None, True),
        "projectless-outside": (None, tmp_path / "elsewhere", True),
        "projectless-under-root": (None, launch / "sub", False),
    }
    ids = {name: await asyncio.to_thread(harness.session, project, 1, cwd=cwd) for name, (project, cwd, _) in targets.items()}
    ids["absent"] = "0" * 32
    try:
        await harness.server.start()
        observer = await connect(harness, role="observer")
        controller = await connect(harness)
        read_refused = {}
        for name, session_id in ids.items():
            reply = await call(observer, "state_session", session_id, f"read-{name}")
            read_refused[name] = reply.get("error", {}).get("data", {}).get("code") == "session_out_of_scope"
        assert read_refused == {**{name: refused for name, (_, _, refused) in targets.items()}, "absent": False}
        for name, session_id in ids.items():
            before = await asyncio.to_thread(_files, harness.server.home, session_id) if name != "absent" else None
            reply = await controller.request(f"{write}-{name}", write, {"session_id": session_id, **WRITES[write]})
            refused = reply.get("error", {}).get("data", {}).get("code") == "session_out_of_scope"
            assert refused == read_refused[name], (name, reply)
            if refused:
                assert reply.get("error") == out_of_scope(session_id, harness.project), name
                assert "result" not in reply, name
                assert await asyncio.to_thread(_files, harness.server.home, session_id) == before, name
    finally:
        await close_serve(harness.server, *harness.writers)


def _rewrite_meta(home: Path, session_id: str, change: str) -> None:
    path = home / "sessions" / session_id / "meta.json"
    value = json.loads(path.read_text())
    if change == "missing":
        path.unlink()
        return
    if change == "bytes":
        path.write_bytes(b"{not json")
        return
    if change.startswith(("no-cwd", "empty-cwd")):  # the stored project_id stays unless named
        if change.startswith("no-cwd"):
            value.pop("cwd")
        else:
            value["cwd"] = ""
        if change.endswith("no-project"):
            value.pop("project_id")
        elif change.endswith("unknown-project"):
            value["project_id"] = "p_" + "0" * 32
    elif change == "newer":
        value["version"] = 999
    elif change == "older":
        value["version"] = 0
    elif change == "id-mismatch":
        value["session_id"] = "f" * 32
    path.write_text(json.dumps(value))


DELETE_META = {  # (stored project, meta.json change) -> outcome of delete_session
    "corrupt-bytes-other": ("other", "bytes", "deleted"),
    "no-cwd-no-project": ("other", "no-cwd-no-project", "deleted"),
    "no-cwd-unknown-project": ("other", "no-cwd-unknown-project", "deleted"),
    "no-cwd-with-project-other": ("other", "no-cwd", "session_out_of_scope"),
    "no-cwd-with-project-same": ("same", "no-cwd", "deleted"),
    "empty-cwd-with-project-other": ("other", "empty-cwd", "session_out_of_scope"),
    "empty-cwd-with-project-same": ("same", "empty-cwd", "deleted"),
    "older-other": ("other", "older", "session_out_of_scope"),
    "older-same": ("same", "older", "deleted"),
    "id-mismatch-other": ("other", "id-mismatch", "session_out_of_scope"),
    "id-mismatch-same": ("same", "id-mismatch", "deleted"),
    "newer-same": ("same", "newer", "state_unavailable"),
    "newer-other": ("other", "newer", "state_unavailable"),
    "missing-same": ("same", "missing", "state_unavailable"),
    "unreadable-dir-same": ("same", "unreadable", "state_unavailable"),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("case", list(DELETE_META))
async def test_delete_exempts_only_corrupt_meta_bytes(tmp_path: Path, case: str) -> None:
    """delete_session skips the check only for meta.json bytes that hold no project (not
    JSON, not an object, no cwd and no registered project_id); a readable cwd or a
    registered project_id is checked, and a missing meta.json, an
    unreadable directory, or a newer version is refused and nothing is deleted."""
    stored, change, want = DELETE_META[case]
    harness = await asyncio.to_thread(Harness, tmp_path, launch_project=True)
    project = harness.project if stored == "same" else harness.other_project
    target = await asyncio.to_thread(harness.session, project, 1)
    directory = harness.server.home / "sessions" / target
    if change == "unreadable":
        await asyncio.to_thread(os.chmod, directory, 0)
    else:
        await asyncio.to_thread(_rewrite_meta, harness.server.home, target, change)
    try:
        await harness.server.start()
        controller = await connect(harness)
        if change == "newer":
            resumed = await controller.request("resume", "resume", {"session_id": target})
            assert resumed.get("error", {}).get("code") == -32005, resumed
        reply = await controller.request("delete", "delete_session", {"session_id": target})
        exists = await asyncio.to_thread(directory.exists)
        if want == "deleted":
            assert reply.get("result") == {"session_id": target, "index_repair": None}, reply
            assert not exists
        elif want == "session_out_of_scope":
            assert reply.get("error") == out_of_scope(target, harness.project), reply
            assert exists
        else:
            assert reply.get("error", {}).get("code") == -32005, reply
            assert reply["error"]["data"]["code"] == "state_unavailable"
            assert exists
    finally:
        if change == "unreadable":
            await asyncio.to_thread(os.chmod, directory, 0o700)
        await close_serve(harness.server, *harness.writers)


@pytest.mark.asyncio
async def test_repair_with_a_malformed_id_is_invalid_params(tmp_path: Path) -> None:
    harness = await asyncio.to_thread(Harness, tmp_path, launch_project=True)
    try:
        await harness.server.start()
        controller = await connect(harness)
        reply = await controller.request("repair", "repair_transcript", {"session_id": "../x", "confirm": True})
        assert reply.get("error", {}).get("code") == -32602, reply
        assert reply["error"].get("data", {}).get("code") != "state_unavailable", reply
        assert "invalid session id" in reply["error"]["message"]
    finally:
        await close_serve(harness.server, *harness.writers)


@pytest.mark.asyncio
async def test_slash_repair_transcript_has_the_request_checks(tmp_path: Path) -> None:
    harness = await asyncio.to_thread(Harness, tmp_path, launch_project=True)
    try:
        other = await asyncio.to_thread(harness.session, harness.other_project, 1)
        await harness.server.start()
        controller = await connect(harness)
        active = (await controller.request("new", "new_session", {}))["result"]["session"]["session_id"]
        before = await asyncio.to_thread(_files, harness.server.home, other)
        reply = await controller.request(
            "slash-other", "slash_run", {"session_id": active, "text": f"/repair-transcript {other} confirm"},
        )
        assert reply.get("error") == out_of_scope(other, harness.project), reply
        assert await asyncio.to_thread(_files, harness.server.home, other) == before
        reply = await controller.request(
            "slash-malformed", "slash_run", {"session_id": active, "text": "/repair-transcript ../x confirm"},
        )
        assert reply.get("error", {}).get("code") == -32602, reply
        assert "invalid session id" in reply["error"]["message"]
    finally:
        await close_serve(harness.server, *harness.writers)


@pytest.mark.asyncio
async def test_resume_rechecks_when_the_grace_ends_after_the_resident_exemption(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The resident exemption is decided before the resume waits; a grace that ends in
    between leaves a stored session only, which is checked again before it opens."""
    harness = await asyncio.to_thread(Harness, tmp_path, launch_project=True)
    q_root = tmp_path / "q"
    q_root.mkdir()
    await asyncio.to_thread(
        ProjectRegistry(harness.server.home / "projects").create_project, "gamma", "repo", str(q_root.resolve()),
    )
    expire = asyncio.Event()

    async def held_deadline() -> None:
        await await_or_fail(expire.wait(), what="grace deadline", timeout=60)

    try:
        await harness.server.start()
        owner = await connect(harness)
        created = await owner.request("new", "new_session", {"cwd": str(q_root)})
        created_id = created["result"]["session"]["session_id"]
        record = harness.server.controllers.resident(created_id)
        assert record is not None
        # test-contract: seam an event in place of the wall-clock grace deadline.
        monkeypatch.setattr(record.control, "_grace_deadline", held_deadline)
        await await_or_fail(owner.close(), what="drop the controller")
        await _until(lambda: isinstance(harness.server.controllers.owner_of(record), _MultiGrace), "idle grace")
        exempted = []

        async def grace_ends_after_check(runtime, session_id, *, resident=False, **kwargs):
            await require_stored_visible(runtime, session_id, resident=resident, **kwargs)
            if resident and not exempted:
                exempted.append(session_id)
                expire.set()
                await _until(lambda: record.closing, "grace expiry starts retirement")
                await harness.server.controllers.wait_closed(session_id)

        # test-contract: seam end the grace right after the resident exemption is granted.
        monkeypatch.setattr(lifecycle, "require_stored_visible", grace_ends_after_check)
        late = await connect(harness)
        reply = await late.request("late", "resume", {"session_id": created_id})
        assert exempted == [created_id], "the exemption was used"
        assert reply.get("error") == out_of_scope(created_id, harness.project), reply
        assert harness.server.controllers.resident(created_id) is None
    finally:
        expire.set()
        await close_serve(harness.server, *harness.writers)

