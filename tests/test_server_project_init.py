"""``project_init_v1`` through a real ``zeta serve`` socket: idempotence, names, roles, refusals."""

from __future__ import annotations

import asyncio
import os
import pwd
import subprocess
from pathlib import Path

import pytest

from tests.support.fake_backend import FakeBackend
from tests.support.owned import await_or_fail
from tests.support.serve_close import close_serve
from tests.support.serve_contract import ServeClient, ServeContract
from tests.test_server import _request
from tests.test_server_project_writes import _in_process, _off_loop, _registry_write
from tests.test_server_projects import _server
from zeta.project_errors import ProjectRegistryBusyError
from zeta.project_registry import ProjectRegistry
from zeta.server import ZetaServer
from zeta.server.handlers.resources import project_init

FEATURES = ["projects", "project_init_v1"]
# The account home from the password database; a changed `$HOME` does not move it.
ACCOUNT_HOME = Path(pwd.getpwuid(os.getuid()).pw_dir).resolve()


async def _client(contract: ServeContract, features: list[str], role: str = "controller") -> ServeClient:
    client = await contract.connect(role)  # type: ignore[arg-type]
    hello = await client.request("hello", "hello", {
        "protocol_version": "1.2", "features": features, **({"role": "observer"} if role == "observer" else {}),
    })
    assert "result" in hello, hello
    return client


async def _project_ids(client: ServeClient) -> list[str]:
    reply = await client.request("list", "list_projects", {})
    return [item["id"] for item in reply["result"]["projects"]]


async def _start(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ServeContract:
    # The home rules read the password database, so a fake `$HOME` must not move them.
    (tmp_path / "user-home").mkdir()
    monkeypatch.setenv("HOME", str(tmp_path / "user-home"))
    return await ServeContract.start(tmp_path, "unix")


@pytest.mark.asyncio
async def test_project_init_is_idempotent_and_suffixes_name_collisions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for path in ("pages", "a/site", "b/site"):
        (tmp_path / path).mkdir(parents=True)
    contract = await _start(tmp_path, monkeypatch)
    try:
        controller = await _client(contract, FEATURES)
        before = await _project_ids(controller)
        pages = str((tmp_path / "pages").resolve())
        first = await controller.request("1", "project_init", {"directory": pages, "name": "achilles pages"})
        second = await controller.request("2", "project_init", {"directory": pages})
        after = await _project_ids(controller)
        site_a = await controller.request("3", "project_init", {"directory": str(tmp_path / "a" / "site")})
        site_b = await controller.request("4", "project_init", {"directory": str(tmp_path / "b" / "site")})
    finally:
        await contract.close()
    assert first.get("result", {}).get("data", {}).get("created") is True, first
    created = first["result"]["data"]
    assert created["name"] == "achilles pages" and created["root"] == pages
    assert second["result"]["data"] == {**created, "created": False}
    assert sorted(after) == sorted([*before, created["project_id"]])
    assert site_a["result"]["data"]["name"] == "site"
    assert site_b["result"]["data"]["name"] == "site-b"
    assert site_a["result"]["data"]["project_id"] != site_b["result"]["data"]["project_id"]


@pytest.mark.asyncio
async def test_project_init_refusals_write_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = tmp_path / "repo"
    (repo / "sub").mkdir(parents=True)
    await await_or_fail(
        asyncio.to_thread(subprocess.run, ["git", "init", "-q", str(repo)], check=True), what="git init",
    )
    (tmp_path / "pages" / "p1").mkdir(parents=True)
    (tmp_path / "file.txt").write_text("x")
    contract = await _start(tmp_path, monkeypatch)
    try:
        controller = await _client(contract, FEATURES)
        outer = await controller.request("outer", "project_init", {"directory": str(tmp_path / "pages")})
        before = await _project_ids(controller)
        cases = {
            # Refusals write nothing, so the real account home is safe to name here.
            "home_directory": str(ACCOUNT_HOME),
            "contains_home_directory": str(ACCOUNT_HOME.parent),
            "inside_zeta_home": str(tmp_path / "home"),
            "filesystem_root": "/",
            "inside_git_repository": str(repo / "sub"),
            "inside_project": str(tmp_path / "pages" / "p1"),
            "not_a_directory": str(tmp_path / "file.txt"),
            "relative_path": "pages",
        }
        replies = {
            reason: await controller.request(reason, "project_init", {"directory": directory})
            for reason, directory in cases.items()
        }
        if ACCOUNT_HOME.parent == Path("/"):
            del replies["contains_home_directory"]
        bad_name = await controller.request("name", "project_init", {"directory": str(tmp_path), "name": ""})
        bad_params = await controller.request("bad", "project_init", {"directory": str(tmp_path), "scope": "x"})
        after = await _project_ids(controller)
    finally:
        await contract.close()
    for reason, reply in replies.items():
        assert reply.get("error", {}).get("code") == -32602, (reason, reply)
        expected = {"code": "invalid_params", "reason": reason}
        if reason == "inside_project":
            expected["detail"] = outer["result"]["data"]["project_id"]
        assert reply["error"]["data"] == expected, (reason, reply)
    assert bad_name["error"]["data"] == {"code": "invalid_params", "reason": "invalid_name"}, bad_name
    assert bad_params["error"]["data"] == {"code": "invalid_params"}, bad_params
    assert after == before


@pytest.mark.asyncio
async def test_project_init_needs_a_controller_and_the_feature(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "pages").mkdir()
    contract = await _start(tmp_path, monkeypatch)
    params = {"directory": str(tmp_path / "pages")}
    try:
        observer = await _client(contract, ["serve_observers", *FEATURES], "observer")
        observed = await observer.request("observer", "project_init", params)
        await observer.close()
        legacy = await _client(contract, ["projects"])
        unnegotiated = await legacy.request("legacy", "project_init", params)
        projects = await _project_ids(legacy)
    finally:
        await contract.close()
    assert observed["error"]["code"] == -32008, observed
    assert observed["error"]["data"] == {
        "code": "observer_read_only", "reason": "observer_read_only", "method": "project_init",
    }
    assert unnegotiated["error"]["code"] == -32601, unnegotiated
    assert projects == []


@pytest.mark.asyncio
async def test_project_init_ignores_custom_homes_and_refuses_zeta_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # ZETA_HOME is `tmp_path/home` and $HOME is `tmp_path/user-home`; neither is the account home.
    (tmp_path / "home").mkdir(mode=0o700)
    (tmp_path / "home" / "sub").mkdir()
    contract = await _start(tmp_path, monkeypatch)
    try:
        controller = await _client(contract, FEATURES)
        fake_home = await controller.request("1", "project_init", {"directory": str(tmp_path / "user-home")})
        zeta_parent = await controller.request("2", "project_init", {"directory": str(tmp_path)})
        inside = await controller.request("3", "project_init", {"directory": str(tmp_path / "home" / "sub")})
    finally:
        await contract.close()
    assert fake_home["result"]["data"]["created"] is True, fake_home
    assert zeta_parent["result"]["data"]["created"] is True, zeta_parent
    assert inside["error"]["data"]["reason"] == "inside_zeta_home", inside


def _case_insensitive(directory: Path) -> bool:
    probe = directory / "CaseProbe"
    probe.mkdir()
    try:
        return (directory / "caseprobe").exists()
    finally:
        probe.rmdir()


async def _in_process_server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, home: Path):
    home.mkdir(mode=0o700, parents=True)
    # test-contract: seam the account home comes from the password database, not the environment
    monkeypatch.setattr(project_init, "login_home", lambda: home, raising=False)
    server = _server(tmp_path)
    reader, writer = await _in_process(server, FEATURES)
    return server, reader, writer


async def _call(reader, writer, request_id: str, directory: Path) -> dict:
    return (await _request(reader, writer, request_id, "project_init", {"directory": str(directory)}))[-1]


@pytest.mark.asyncio
async def test_project_init_refuses_ancestors_of_the_account_home_and_allows_parents_of_projects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "work" / "a").mkdir(parents=True)
    server, reader, writer = await _in_process_server(tmp_path, monkeypatch, tmp_path / "users" / "me")
    try:
        home = await _call(reader, writer, "home", tmp_path / "users" / "me")
        users = await _call(reader, writer, "users", tmp_path / "users")
        child = await _call(reader, writer, "child", tmp_path / "work" / "a")
        parent = await _call(reader, writer, "parent", tmp_path / "work")
    finally:
        await close_serve(server, writer)
    assert home["error"]["data"]["reason"] == "home_directory", home
    assert users["error"]["data"]["reason"] == "contains_home_directory", users
    assert child["result"]["data"]["created"] is True, child
    assert parent["result"]["data"]["created"] is True, parent


@pytest.mark.asyncio
async def test_project_init_returns_the_stored_case_on_a_case_insensitive_disk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not _case_insensitive(tmp_path):
        pytest.skip("filesystem is case-sensitive")
    (tmp_path / "Proj").mkdir()
    server, reader, writer = await _in_process_server(tmp_path, monkeypatch, tmp_path / "me")
    try:
        first = await _call(reader, writer, "1", tmp_path / "Proj")
        second = await _call(reader, writer, "2", tmp_path / "proj")
        projects = (await _request(reader, writer, "list", "list_projects", {}))[-1]["result"]["projects"]
    finally:
        await close_serve(server, writer)
    assert second["result"]["data"] == {**first["result"]["data"], "created": False}, second
    assert second["result"]["data"]["root"] == str((tmp_path / "Proj").resolve())
    assert len(projects) == 1


@pytest.mark.asyncio
async def test_project_init_git_root_registered_earlier_and_git_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    (repo / "sub").mkdir(parents=True)
    (tmp_path / "plain").mkdir()
    await await_or_fail(
        asyncio.to_thread(subprocess.run, ["git", "init", "-q", str(repo)], check=True), what="git init",
    )
    await _off_loop(_registry_write, tmp_path, lambda registry: registry.find_or_create_for_directory(repo))
    server, reader, writer = await _in_process_server(tmp_path, monkeypatch, tmp_path / "me")
    try:
        root = await _call(reader, writer, "root", repo)
        sub = await _call(reader, writer, "sub", repo / "sub")
        (tmp_path / "bin").mkdir()
        with monkeypatch.context() as patch:
            patch.setenv("PATH", str(tmp_path / "bin"))  # no `git` on PATH
            no_git = await _call(reader, writer, "nogit", tmp_path / "plain")
        projects = (await _request(reader, writer, "list", "list_projects", {}))[-1]["result"]["projects"]
    finally:
        await close_serve(server, writer)
    assert root["result"]["data"]["created"] is False, root
    assert root["result"]["data"]["root"] == str(repo.resolve())
    assert sub["error"]["data"] == {
        "code": "invalid_params", "reason": "inside_project", "detail": root["result"]["data"]["project_id"],
    }, sub
    assert no_git["error"]["data"]["reason"] == "git_unavailable", no_git
    assert len(projects) == 1


@pytest.mark.asyncio
async def test_project_init_busy_registry_is_retryable_and_never_suffixes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "pages").mkdir()
    server, reader, writer = await _in_process_server(tmp_path, monkeypatch, tmp_path / "me")
    names: list[str] = []
    real_create = ProjectRegistry.create_project

    def busy(self, name, *args, **kwargs):
        names.append(name)
        raise ProjectRegistryBusyError()

    try:
        with monkeypatch.context() as patch:
            # test-contract: seam another process holds the registry lock past its deadline
            patch.setattr(ProjectRegistry, "create_project", busy)
            blocked = await _call(reader, writer, "busy", tmp_path / "pages")
        assert ProjectRegistry.create_project is real_create
        retried = await _call(reader, writer, "retry", tmp_path / "pages")
    finally:
        await close_serve(server, writer)
    assert blocked["error"]["code"] == -32004, blocked
    assert blocked["error"]["data"]["code"] == "operation_busy"
    assert names == ["pages"]
    assert retried["result"]["data"]["name"] == "pages" and retried["result"]["data"]["created"] is True


@pytest.mark.asyncio
async def test_project_init_refuses_zeta_home_spelled_in_another_case(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not _case_insensitive(tmp_path):
        pytest.skip("filesystem is case-sensitive")
    (tmp_path / "ZetaHome").mkdir(mode=0o700)
    (tmp_path / "ZetaHome" / "sub").mkdir()
    (tmp_path / "launch").mkdir()
    # test-contract: seam the account home comes from the password database, not the environment
    monkeypatch.setattr(project_init, "login_home", lambda: tmp_path / "me", raising=False)
    server = ZetaServer(
        home=tmp_path / "zetahome",  # ZETA_HOME set with letter case the disk does not store
        cwd=tmp_path / "launch",
        provider="codex",
        port=0,
        backend_factory=lambda provider, model, home: (FakeBackend([]), model or "offline"),
    )
    (server.home / "settings.toml").write_text("[retention]\ndays = 0\n")
    reader, writer = await _in_process(server, FEATURES)
    try:
        inside = await _call(reader, writer, "inside", tmp_path / "ZetaHome" / "sub")
    finally:
        await close_serve(server, writer)
    assert inside.get("error", {}).get("data", {}).get("reason") == "inside_zeta_home", inside


@pytest.mark.asyncio
async def test_project_init_reports_not_created_when_another_creator_wins_the_race(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "pages").mkdir()
    server, reader, writer = await _in_process_server(tmp_path, monkeypatch, tmp_path / "me")
    real_create = ProjectRegistry.create_project
    published: list[str] = []

    def lose_race(self, name, scope, root, **kwargs):
        if not published:
            # Another process publishes the exact root after our find and before our create.
            published.append(real_create(self, name, scope, root, **kwargs).project_id)
        return real_create(self, name, scope, root, **kwargs)

    try:
        with monkeypatch.context() as patch:
            # test-contract: seam another creator registers the same root between find and create
            patch.setattr(ProjectRegistry, "create_project", lose_race)
            raced = await _call(reader, writer, "race", tmp_path / "pages")
        projects = (await _request(reader, writer, "list", "list_projects", {}))[-1]["result"]["projects"]
    finally:
        await close_serve(server, writer)
    assert raced["result"]["data"]["created"] is False, raced
    assert raced["result"]["data"]["project_id"] == published[0]
    assert len(projects) == 1


@pytest.mark.asyncio
async def test_project_init_without_an_fd_path_api_falls_back_to_the_resolved_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "pages").mkdir()

    def no_fd_path_api(descriptor: int) -> str:
        raise OSError("no supported file-descriptor path API on this platform")

    # test-contract: seam a host with neither F_GETPATH nor /proc
    monkeypatch.setattr(project_init, "_path_from_fd", no_fd_path_api)
    server, reader, writer = await _in_process_server(tmp_path, monkeypatch, tmp_path / "me")
    try:
        made = await _call(reader, writer, "made", tmp_path / "pages")
    finally:
        await close_serve(server, writer)
    assert made.get("result", {}).get("data", {}).get("created") is True, made
    assert made["result"]["data"]["root"] == str((tmp_path / "pages").resolve())
