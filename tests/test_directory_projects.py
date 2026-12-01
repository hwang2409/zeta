"""A non-git folder inside a registered project's root joins that project."""

from __future__ import annotations

import asyncio
import json
import subprocess
from pathlib import Path

import pytest

from tests.support.fake_backend import FakeBackend
from tests.support.serve_close import close_serve
from tests.test_server import _connect, _request
from zeta.cli.main import build_parser
from zeta.core.project_context import (
    PROJECT_MEMORY_START,
    discover_project,
    resolve_project_context,
    resolve_project_context_from_projects,
)
from zeta.core.session import SessionManager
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
        assert server.controllers.attached().runtime.launch_scope.project_id == project_id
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
    # a sibling sharing a name prefix is not contained (not a string prefix test)
    assert most_specific_containing(projects, outer / "userxyz") == outer_project
    assert most_specific_containing(projects, tmp_path) is None
    # the longest match is $HOME, so it is refused; a shorter ancestor does not win instead
    discovery = discover_project(cwd, user_home=user_home)
    assert resolve_project_context_from_projects(discovery, projects) is None
    assert registry.find_for_directory(cwd) == home_project


def _git(path: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=path, check=True, capture_output=True)


def _git_repo(path: Path) -> Path:
    path.mkdir(parents=True)
    _git(path, "init")
    _git(path, "-c", "user.email=t@example.com", "-c", "user.name=T", "commit", "--allow-empty", "-m", "initial")
    return path.resolve()


@pytest.mark.asyncio
async def test_git_checkout_inside_directory_project_gets_its_prompt_context(tmp_path: Path) -> None:
    """R/ws is a git repo with no project of its own; a session in R/ws/a belongs to R."""
    home = tmp_path / "zeta"
    root, _, project_id = await asyncio.to_thread(_directory_project, tmp_path, home)
    workspace = await asyncio.to_thread(_git_repo, root / "ws")
    cwd = workspace / "a"
    cwd.mkdir()
    server = _server(home, tmp_path)
    writer = None
    try:
        writer, metadata = await _new_session(server, cwd)
        assert metadata.project_id == project_id
        assert "PRIVATE-AGENTS-MARK" in metadata.system_prompt, "private project instructions are missing"
        assert "DIRECTORY-MEMORY-MARK" in metadata.system_prompt
    finally:
        await close_serve(server, *([writer] if writer else []))


@pytest.mark.asyncio
async def test_outer_ignore_drops_only_its_own_repo_agents_in_a_nested_repo(tmp_path: Path) -> None:
    """With R set to ignore repository AGENTS.md, R/ws (a nested git repo) still loads its own."""
    home = tmp_path / "zeta"
    root, _, project_id = await asyncio.to_thread(_directory_project, tmp_path, home)
    record = home / "projects" / project_id / "project.json"
    value = json.loads(record.read_text(encoding="utf-8"))
    value["repo_agents"] = "ignore"
    record.write_text(json.dumps(value) + "\n", encoding="utf-8")
    workspace = await asyncio.to_thread(_git_repo, root / "ws")
    (workspace / "AGENTS.md").write_text("WS-AGENTS-MARK", encoding="utf-8")
    cwd = workspace / "a"
    cwd.mkdir()
    server = _server(home, tmp_path)
    writer = None
    try:
        writer, metadata = await _new_session(server, cwd)
        assert metadata.project_id == project_id
        assert "PRIVATE-AGENTS-MARK" in metadata.system_prompt, "the outer private file must load"
        assert "WS-AGENTS-MARK" in metadata.system_prompt, "the nested repo's own AGENTS.md must load"
        assert "ROOT-AGENTS-MARK" not in metadata.system_prompt, "the outer's own AGENTS.md stays ignored"
    finally:
        await close_serve(server, *([writer] if writer else []))


def test_session_association_and_prompt_context_name_the_same_project(tmp_path: Path) -> None:
    home = tmp_path / "zeta"
    user_home = (tmp_path / "home").resolve()
    user_home.mkdir()
    registry = ProjectRegistry(home / "projects")
    D = (tmp_path / "D").resolve()
    (D / "x" / "y").mkdir(parents=True)
    (D / "inner" / "z").mkdir(parents=True)
    G = _git_repo(tmp_path / "G")
    (G / "sub" / "deep").mkdir(parents=True)
    workspace = _git_repo(D / "ws")
    (workspace / "a").mkdir()
    _git(G, "worktree", "add", "-q", str(tmp_path / "wt"))
    in_d = _git_repo(D / "repo")
    _git(in_d, "worktree", "add", "-q", str(tmp_path / "wt-d"))
    fresh = _git_repo(tmp_path / "N")
    (tmp_path / "out").mkdir()
    (user_home / "notes").mkdir()
    ids = {
        "D": registry.create_project("D", "directory", D).project_id,
        "inner": registry.create_project("inner", "directory", D / "inner").project_id,
        "G": registry.create_project("G", "git", G).project_id,
        "G/sub": registry.create_project("G-sub", "directory", G / "sub").project_id,
    }
    registry.create_project("home", "manual", user_home)
    cases = {
        D / "x" / "y": "D",  # non-git folder under a directory project
        D / "inner" / "z": "inner",  # nested directory projects: the most specific
        G: "G",  # git root project
        G / "sub" / "deep": "G",  # git subdir: the exact primary root wins over a nested folder project
        workspace / "a": "D",  # git repo inside a directory project
        (tmp_path / "wt").resolve(): "G",  # worktree of a repo whose main root is a project
        (tmp_path / "wt-d").resolve(): "D",  # worktree of a repo inside a directory project
        fresh: "N",  # new git repo: association creates its project
        (tmp_path / "out").resolve(): None,  # outside any project
        user_home: None,  # the login home itself
        user_home / "notes": None,  # below a refused home project
        Path("/"): None,
    }
    manager = SessionManager(home, user_home=user_home)
    for cwd, expected in cases.items():
        opened = manager.create(provider="codex", model="test", cwd=cwd)
        opened.store.close()
        associated = opened.metadata.project_id
        prompt = resolve_project_context(discover_project(cwd, user_home=user_home), registry)
        assert associated == (prompt.project_id if prompt else None), cwd
        if expected == "N":
            assert prompt is not None and prompt.canonical_integration_root == str(fresh), cwd
        else:
            assert associated == ids.get(expected), cwd


@pytest.mark.asyncio
async def test_tui_and_serve_agree_with_home_overridden(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """$HOME pointing at a project root must not refuse that project on one surface only."""
    from zeta.tui.app import create_app

    home = tmp_path / "zeta"
    root, nested, project_id = await asyncio.to_thread(_directory_project, tmp_path, home)
    monkeypatch.setenv("HOME", str(root))
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(nested)
    server = _server(home, tmp_path)
    writer = None
    try:
        writer, served = await _new_session(server, nested)
    finally:
        await close_serve(server, *([writer] if writer else []))
    app = await asyncio.to_thread(create_app, build_parser().parse_args(["--provider", "codex"]))
    try:
        assert app.loop.session_metadata.project_id == served.project_id == project_id
    finally:
        await app.close()


@pytest.mark.asyncio
async def test_uid_without_passwd_entry_falls_back_to_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A uid with no passwd entry (containers, some CI) must not stop zeta from starting."""
    from zeta.core.session import login_home
    from zeta.tui.app import create_app

    def no_entry(uid: int) -> object:
        raise KeyError(f"getpwuid(): uid not found: {uid}")

    home = tmp_path / "zeta"
    _, nested, project_id = await asyncio.to_thread(_directory_project, tmp_path, home)
    user_home = tmp_path / "user"
    user_home.mkdir()
    monkeypatch.setattr("pwd.getpwuid", no_entry)
    monkeypatch.setenv("HOME", str(user_home))
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(nested)
    manager = SessionManager(home)
    assert manager.user_home == user_home.resolve()
    assert login_home() == Path.home().resolve() == user_home.resolve()
    server = _server(home, tmp_path)
    writer = None
    try:
        writer, served = await _new_session(server, nested)
        assert served.project_id == project_id
    finally:
        await close_serve(server, *([writer] if writer else []))
    app = await asyncio.to_thread(create_app, build_parser().parse_args(["--provider", "codex"]))
    try:
        assert app.loop.session_metadata.project_id == project_id
    finally:
        await app.close()
