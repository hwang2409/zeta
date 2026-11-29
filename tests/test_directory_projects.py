"""A non-git folder inside a registered project's root joins that project."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from tests.support.fake_backend import FakeBackend
from tests.support.serve_close import close_serve
from tests.test_server import _connect, _request
from zeta.cli.main import build_parser
from zeta.core.project_context import (
    PROJECT_MEMORY_START,
    discover_project,
    resolve_project_context_from_projects,
)
from zeta.project_registry import ProjectRegistry
from zeta.server import ZetaServer


def _server(home: Path, cwd: Path) -> ZetaServer:
    return ZetaServer(
        home=home,
        cwd=cwd,
        provider="codex",
        port=0,
        backend_factory=lambda provider, model, home: (FakeBackend([]), model or "offline"),
    )


def _directory_project(tmp_path: Path, home: Path) -> tuple[Path, Path, str]:
    """Register a non-git project at R with walked, private, and memory instructions."""
    root = (tmp_path / "R").resolve()
    nested = root / "x" / "y"
    nested.mkdir(parents=True)
    (root / "AGENTS.md").write_text("ROOT-AGENTS-MARK", encoding="utf-8")
    (nested / "AGENTS.md").write_text("NESTED-AGENTS-MARK", encoding="utf-8")
    registry = ProjectRegistry(home / "projects")
    project = registry.create_project("pages", "manual", root)
    registry.initialize_memory(project.project_id)
    (home / "projects" / project.project_id / "memory" / "state.md").write_text(
        "DIRECTORY-MEMORY-MARK", encoding="utf-8"
    )
    (home / "projects" / project.project_id / "AGENTS.md").write_text(
        "PRIVATE-AGENTS-MARK", encoding="utf-8"
    )
    return root, nested, project.project_id


def _assert_directory_prompt(prompt: str, project_id: str) -> None:
    root_at, nested_at = prompt.find("ROOT-AGENTS-MARK"), prompt.find("NESTED-AGENTS-MARK")
    assert root_at != -1, "the AGENTS.md walk must reach the project root"
    assert nested_at > root_at, "the nearest AGENTS.md must come last"
    assert "PRIVATE-AGENTS-MARK" in prompt, "private project instructions are missing"
    assert f"{PROJECT_MEMORY_START}\nproject-id: {project_id}" in prompt
    assert "DIRECTORY-MEMORY-MARK" in prompt


async def _new_session(server: ZetaServer, cwd: Path, init: Path | None = None):
    reader, writer = await _connect(server)
    features = ["session_cwd", "projects", "project_init_v1"]
    hello = {"protocol_version": "1.2", "client_version": "1.1", "features": features}
    assert "result" in (await _request(reader, writer, 1, "hello", hello))[-1]
    if init is not None:
        initialized = (await _request(reader, writer, 3, "project_init", {"directory": str(init)}))[-1]
        assert initialized["result"]["data"]["created"] is True, initialized
    created = (await _request(reader, writer, 2, "new_session", {"cwd": str(cwd)}))[-1]
    assert "result" in created, created
    return writer, server.controllers.attached().runtime.metadata


@pytest.mark.asyncio
async def test_serve_new_session_in_folder_joins_directory_project(tmp_path: Path) -> None:
    home = tmp_path / "zeta"
    _, nested, project_id = await asyncio.to_thread(_directory_project, tmp_path, home)
    server = _server(home, tmp_path)
    writer = None
    try:
        writer, metadata = await _new_session(server, nested)
        assert metadata.project_id == project_id
        _assert_directory_prompt(metadata.system_prompt, project_id)
    finally:
        await close_serve(server, *([writer] if writer else []))


@pytest.mark.asyncio
async def test_serve_new_session_outside_directory_project_is_projectless(tmp_path: Path) -> None:
    home = tmp_path / "zeta"
    await asyncio.to_thread(_directory_project, tmp_path, home)
    outside = tmp_path / "outside"
    outside.mkdir()
    server = _server(home, tmp_path)
    writer = None
    try:
        writer, metadata = await _new_session(server, outside)
        assert metadata.project_id is None
        assert "PRIVATE-AGENTS-MARK" not in metadata.system_prompt
    finally:
        await close_serve(server, *([writer] if writer else []))


@pytest.mark.asyncio
async def test_serve_launch_scope_in_folder_is_the_directory_project(tmp_path: Path) -> None:
    home = tmp_path / "zeta"
    _, nested, project_id = await asyncio.to_thread(_directory_project, tmp_path, home)
    server = _server(home, nested)
    try:
        await server.start()
        assert server.controllers.attached().runtime.launch_project_id == project_id
    finally:
        await close_serve(server)


@pytest.mark.asyncio
async def test_serve_nested_directory_projects_pick_the_most_specific(tmp_path: Path) -> None:
    home = tmp_path / "zeta"
    root, nested, _ = await asyncio.to_thread(_directory_project, tmp_path, home)
    registry = ProjectRegistry(home / "projects")
    inner = await asyncio.to_thread(registry.create_project, "inner", "manual", root / "x")
    await asyncio.to_thread(registry.initialize_memory, inner.project_id)
    server = _server(home, tmp_path)
    writer = None
    try:
        writer, metadata = await _new_session(server, nested)
        assert metadata.project_id == inner.project_id
        assert f"{PROJECT_MEMORY_START}\nproject-id: {inner.project_id}" in metadata.system_prompt
    finally:
        await close_serve(server, *([writer] if writer else []))


@pytest.mark.asyncio
@pytest.mark.parametrize("boundary", ["home", "root"])
async def test_serve_home_and_filesystem_root_projects_stay_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, boundary: str
) -> None:
    home = tmp_path / "zeta"
    folder = tmp_path / "plain" / "x"
    folder.mkdir(parents=True)
    project_root = tmp_path if boundary == "home" else Path("/")
    # the account home comes from the password database; point it at a temp dir
    monkeypatch.setattr("zeta.server.runtime.login_home", lambda: tmp_path.resolve(), raising=False)
    await asyncio.to_thread(
        ProjectRegistry(home / "projects").create_project, "boundary", "manual", project_root
    )
    server = _server(home, tmp_path)
    writer = None
    try:
        writer, metadata = await _new_session(server, folder)
        assert metadata.project_id is None
    finally:
        await close_serve(server, *([writer] if writer else []))


@pytest.mark.asyncio
async def test_custom_zeta_home_parent_is_not_home(tmp_path: Path) -> None:
    """custom ZETA_HOME under a temp dir must not make the temp dir's parent "home"."""
    root, nested, project_id = await asyncio.to_thread(
        _directory_project, tmp_path, tmp_path / "R" / "zeta"
    )
    server = _server(root / "zeta", tmp_path)
    writer = None
    try:
        writer, metadata = await _new_session(server, nested)
        assert metadata.project_id == project_id
        _assert_directory_prompt(metadata.system_prompt, project_id)
    finally:
        await close_serve(server, *([writer] if writer else []))


@pytest.mark.asyncio
async def test_project_init_folder_then_new_session_below_joins_it(tmp_path: Path) -> None:
    home = tmp_path / "zeta"
    root = (tmp_path / "pages").resolve()
    nested = root / "x" / "y"
    nested.mkdir(parents=True)
    (root / "AGENTS.md").write_text("ROOT-AGENTS-MARK", encoding="utf-8")
    server = _server(home, tmp_path)
    writer = None
    try:
        writer, metadata = await _new_session(server, nested, init=root)
        project = await asyncio.to_thread(ProjectRegistry(home / "projects").find_for_directory, root)
        assert project is not None and metadata.project_id == project.project_id
        assert "ROOT-AGENTS-MARK" in metadata.system_prompt
        assert f"{PROJECT_MEMORY_START}\nproject-id: {project.project_id}" in metadata.system_prompt
    finally:
        await close_serve(server, *([writer] if writer else []))


@pytest.mark.asyncio
async def test_serve_resume_keeps_stored_projectless_id(tmp_path: Path) -> None:
    home = tmp_path / "zeta"
    nested = tmp_path / "R" / "x" / "y"
    nested.mkdir(parents=True)
    server = _server(home, tmp_path)
    writer = None
    try:
        writer, metadata = await _new_session(server, nested)
        assert metadata.project_id is None
        await asyncio.to_thread(
            ProjectRegistry(home / "projects").create_project,
            "pages", "manual", (tmp_path / "R").resolve(),
        )
        runtime = server.controllers.attached().runtime
        resumed = await runtime.resume_session(metadata.session_id)
        assert resumed.project_id is None
    finally:
        await close_serve(server, *([writer] if writer else []))


@pytest.mark.asyncio
async def test_tui_startup_in_folder_joins_directory_project_without_creating_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zeta.tui.app import create_app

    home = tmp_path / "zeta"
    _, nested, project_id = await asyncio.to_thread(_directory_project, tmp_path, home)
    user_home = tmp_path / "user"
    user_home.mkdir()
    monkeypatch.setenv("HOME", str(user_home))
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(nested)
    app = await asyncio.to_thread(create_app, build_parser().parse_args(["--provider", "codex"]))
    try:
        metadata = app.loop.session_metadata
        assert metadata.project_id == project_id
        _assert_directory_prompt(metadata.system_prompt, project_id)
        assert len(await asyncio.to_thread(ProjectRegistry(home / "projects").list_projects)) == 1
    finally:
        await app.close()


def test_most_specific_containing_root_and_home_longest_match_is_refused(tmp_path: Path) -> None:
    from zeta.project_registry import most_specific_containing  # added with this rule

    outer = (tmp_path / "outer").resolve()
    user_home = outer / "user"
    cwd = user_home / "work" / "x"
    cwd.mkdir(parents=True)
    registry = ProjectRegistry(tmp_path / "zeta" / "projects")
    outer_project = registry.create_project("outer", "manual", outer)
    home_project = registry.create_project("home", "manual", user_home)
    sibling = registry.create_project("sibling", "manual", outer / "userx")
    projects = tuple(registry.list_projects())

    assert most_specific_containing(projects, cwd) == home_project
    assert most_specific_containing(projects, outer / "other") == outer_project
    assert most_specific_containing(projects, outer / "userx" / "y") == sibling
    assert most_specific_containing(projects, tmp_path) is None
    # the longest match is $HOME, so it is refused; a shorter ancestor does not win instead
    discovery = discover_project(cwd, user_home=user_home)
    assert resolve_project_context_from_projects(discovery, projects) is None
    assert registry.find_for_directory(cwd) == home_project
