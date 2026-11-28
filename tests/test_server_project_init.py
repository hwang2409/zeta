"""``project_init_v1`` through a real ``zeta serve`` socket: idempotence, names, roles, refusals."""

from __future__ import annotations

import asyncio
import subprocess
from pathlib import Path

import pytest

from tests.support.owned import await_or_fail
from tests.support.serve_contract import ServeClient, ServeContract

FEATURES = ["projects", "project_init_v1"]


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
    # The serve process inherits this HOME, so the `$HOME` refusal never sees the real home.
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
            "home_directory": str(tmp_path / "user-home"),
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
