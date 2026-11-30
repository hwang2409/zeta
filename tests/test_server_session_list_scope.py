"""The session lists keep every row and flag ``in_scope`` by the visibility rule, over the
real serve socket. The read scope guards against opening the wrong session; it is not a
privacy boundary, so no row is hidden. See ``zeta.server.session_visibility``."""

from __future__ import annotations

import asyncio
import os
import shutil
from pathlib import Path

import pytest

from tests.support.serve_close import close_serve
from tests.support.serve_contract import ServeClient
from tests.test_server_session_read import Harness
from zeta.project_registry import ProjectRegistry

BASE = ["serve_observers", "state_read_v1", "projects", "list_sessions_paging"]
FEATURES = [*BASE, "session_in_scope"]
METHODS = ["list_sessions", "state_sessions"]


async def connect(
    harness: Harness, features: list[str] = FEATURES, *, version: str = "1.2", role: str = "controller",
) -> ServeClient:
    reader, writer = await asyncio.open_unix_connection(str(harness.server.socket_path), limit=2 * 1024 * 1024)
    harness.writers.append(writer)
    client = ServeClient(reader, writer)
    hello = {"protocol_version": version, "features": features}
    if role == "observer":
        hello["role"] = "observer"
    reply = await client.request("hello", "hello", hello)
    assert "result" in reply, reply
    granted = reply["result"]["capabilities"].get("features", [])
    assert ("session_in_scope" in granted) == ("session_in_scope" in features and version != "1.0"), granted
    return client


async def rows(client: ServeClient, method: str, request_id: str, **params) -> dict[str, dict]:
    reply = await client.request(request_id, method, params)
    assert "result" in reply, reply
    items = reply["result"]["sessions" if method == "list_sessions" else "items"]
    return {item["session_id"]: item for item in items}


def broken_git_dir(path: Path) -> Path:
    """A directory where git itself fails (a .git file naming a missing git dir), so the
    project of a session stored there cannot be resolved."""
    path.mkdir()
    (path / ".git").write_text("gitdir: /nonexistent/zeta-test-gitdir\n")
    return path


@pytest.mark.asyncio
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("launch", ["project", "projectless"])
async def test_every_row_is_listed_and_flagged_by_the_visibility_rule(tmp_path: Path, launch: str, method: str) -> None:
    harness = await asyncio.to_thread(Harness, tmp_path, launch_project=launch == "project")
    launch_cwd = harness.server.controllers.attached().runtime.cwd
    elsewhere = tmp_path / "elsewhere"
    await asyncio.to_thread(elsewhere.mkdir)
    await asyncio.to_thread((launch_cwd / "sub").mkdir)
    broken = await asyncio.to_thread(broken_git_dir, tmp_path / "broken")
    cases = {  # name: (stored project_id, cwd, in_scope for a project launch, for a project-less launch)
        "same": (harness.project, launch_cwd, True, False),
        "other": (harness.other_project, launch_cwd, False, False),
        "none-under-root": (None, launch_cwd / "sub", True, True),
        "none-elsewhere": (None, elsewhere, False, True),
        "none-git-fails": (None, broken, None, None),
        "none-git-fails-again": (None, broken, None, None),  # the cached failure
    }
    ids = {}
    for name, (project_id, cwd, _, _) in cases.items():
        ids[name] = await asyncio.to_thread(harness.session, project_id, 1, cwd=cwd)
    want = {name: flags[2] if launch == "project" else flags[3] for name, flags in cases.items()}
    try:
        await harness.server.start()
        client = await connect(harness)
        listed = await rows(client, method, "list")
        assert {name: listed[ids[name]]["in_scope"] for name in cases} == want, "no row is hidden"
        assert all("in_scope" in row for row in listed.values())
    finally:
        await close_serve(harness.server, *harness.writers)


@pytest.mark.asyncio
@pytest.mark.parametrize("method", METHODS)
async def test_in_scope_is_only_sent_when_negotiated(tmp_path: Path, method: str) -> None:
    harness = await asyncio.to_thread(Harness, tmp_path, launch_project=True)
    same = await asyncio.to_thread(harness.session, harness.project, 1)
    other = await asyncio.to_thread(harness.session, harness.other_project, 1)
    try:
        await harness.server.start()
        plain = await rows(await connect(harness, BASE, role="observer"), method, "plain")
        flagged = await rows(await connect(harness, role="observer"), method, "flagged")
        assert {same, other} <= plain.keys() and {same, other} <= flagged.keys()
        assert not any("in_scope" in row for row in plain.values())
        assert {flagged[same]["in_scope"], flagged[other]["in_scope"]} == {True, False}
        assert {key: value for key, value in flagged[same].items() if key != "in_scope"}.keys() == plain[same].keys()
    finally:
        await close_serve(harness.server, *harness.writers)


@pytest.mark.asyncio
async def test_protocol_1_0_list_sessions_has_no_in_scope(tmp_path: Path) -> None:
    harness = await asyncio.to_thread(Harness, tmp_path, launch_project=True)
    same = await asyncio.to_thread(harness.session, harness.project, 1)
    try:
        await harness.server.start()
        legacy = await connect(harness, FEATURES, version="1.0")  # 1.0 negotiates no features
        row = (await rows(legacy, "list_sessions", "legacy"))[same]
        assert not {"in_scope", "resident", "name"} & row.keys(), row
    finally:
        await close_serve(harness.server, *harness.writers)


@pytest.mark.asyncio
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("when", ["at_launch", "after_launch"])
async def test_unreadable_registry_flags_every_row_unknown_and_the_list_still_works(
    tmp_path: Path, when: str, method: str,
) -> None:
    """``at_launch``: the read scope was never resolved; ``after_launch``: the registry stops
    being readable while serve runs. Both leave every flag null; no row is hidden."""
    harness = await asyncio.to_thread(Harness, tmp_path, launch_project=True)
    same = await asyncio.to_thread(harness.session, harness.project, 1)
    other = await asyncio.to_thread(harness.session, harness.other_project, 1)
    projects = harness.server.home / "projects"
    try:
        if when == "at_launch":
            await asyncio.to_thread(os.chmod, projects, 0o755)  # an unsafe registry is not read
        await harness.server.start()
        client = await connect(harness)
        if when == "after_launch":
            assert (await rows(client, method, "before"))[same]["in_scope"] is True
            await asyncio.to_thread(os.chmod, projects, 0o755)
        listed = await rows(client, method, "unknown")
        assert {listed[same]["in_scope"], listed[other]["in_scope"]} == {None}
    finally:
        await asyncio.to_thread(os.chmod, projects, 0o700)
        await close_serve(harness.server, *harness.writers)


@pytest.mark.asyncio
@pytest.mark.parametrize("method", METHODS)
async def test_project_id_filter_matches_the_project_each_session_counts_as(
    tmp_path: Path, method: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The filter uses the visibility rule's project, not the raw stored ``project_id``: a
    project-less session (or one whose project was deleted) under the project's root is in
    it; one stored with the project is in it; a session whose cwd git cannot resolve falls
    back to its stored ``project_id``."""
    harness = await asyncio.to_thread(Harness, tmp_path, launch_project=True)
    launch_cwd = harness.server.controllers.attached().runtime.cwd
    elsewhere = tmp_path / "elsewhere"
    await asyncio.to_thread(elsewhere.mkdir)
    broken = await asyncio.to_thread(broken_git_dir, tmp_path / "broken")
    registry = ProjectRegistry(harness.server.home / "projects")
    deleted = (await asyncio.to_thread(registry.create_project, "deleted", "repo")).project_id
    await asyncio.to_thread(shutil.rmtree, harness.server.home / "projects" / deleted)
    cases = {  # name: (stored project_id, cwd, listed under harness.project)
        "stored-project": (harness.project, elsewhere, True),
        "none-under-root": (None, launch_cwd, True),
        "deleted-under-root": (deleted, launch_cwd, True),
        "other-under-root": (harness.other_project, launch_cwd, False),
        "none-elsewhere": (None, elsewhere, False),
        "stored-project-git-fails": (harness.project, broken, True),
        "none-git-fails": (None, broken, False),
    }
    ids = {}
    for name, (project_id, cwd, _) in cases.items():
        ids[name] = await asyncio.to_thread(harness.session, project_id, 1, cwd=cwd)
    try:
        await harness.server.start()
        client = await connect(harness)
        registry_reads = 0
        read_projects = ProjectRegistry._list_locked

        def count_registry_read(registry, root_fd):
            nonlocal registry_reads
            registry_reads += 1
            return read_projects(registry, root_fd)

        # test-contract: complexity count registry scans made by the request, not startup.
        monkeypatch.setattr(ProjectRegistry, "_list_locked", count_registry_read)
        listed = await rows(client, method, "filtered", project_id=harness.project)
        assert {name: ids[name] in listed for name in cases} == {name: want for name, (_, _, want) in cases.items()}
        assert all(row["in_scope"] is True for row in listed.values())
        assert registry_reads == 1
    finally:
        await close_serve(harness.server, *harness.writers)


@pytest.mark.asyncio
async def test_session_project_filters_reject_unknown_project(tmp_path: Path) -> None:
    harness = await asyncio.to_thread(Harness, tmp_path, launch_project=True)
    project_id = "p_" + "f" * 32
    try:
        await harness.server.start()
        client = await connect(harness)
        for method in METHODS:
            reply = await client.request(method, method, {"project_id": project_id})
            assert reply.get("error") == {
                "code": -32602,
                "message": f"project not found: {project_id}",
                "data": {"code": "project_not_found", "project_id": project_id},
            }, reply
    finally:
        await close_serve(harness.server, *harness.writers)


@pytest.mark.asyncio
async def test_list_projects_counts_sessions_resolved_by_cwd(tmp_path: Path) -> None:
    harness = await asyncio.to_thread(Harness, tmp_path, launch_project=True)
    cwd = harness.server.controllers.attached().runtime.cwd
    session_id = await asyncio.to_thread(harness.session, None, 1, cwd=cwd)
    try:
        await harness.server.start()
        client = await connect(harness)
        filtered = await rows(client, "list_sessions", "filtered", project_id=harness.project)
        assert set(filtered) == {session_id}
        reply = await client.request("projects", "list_projects", {})
        counts = {project["id"]: project["session_count"] for project in reply["result"]["projects"]}
        assert counts[harness.project] == len(filtered)
    finally:
        await close_serve(harness.server, *harness.writers)
