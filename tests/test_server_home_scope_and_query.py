"""Table tests for home read scope (home_read_scope_v1) and state_sessions query (state_sessions_query_v1)."""

from __future__ import annotations

import asyncio
import io
import os
from pathlib import Path
from typing import Any

import pytest

from tests.support.fake_backend import FakeBackend
from tests.support.serve_close import close_serve
from tests.support.serve_contract import ServeClient
from tests.support.sockets import short_socket_path
from zeta.cli import session as cli_session
from zeta.cli.main import build_parser
from zeta.core.session import SessionManager
from zeta.durable_roles import claim_role
from zeta.durable_roles import host as role_host
from zeta.project_registry import ProjectRegistry
from zeta.protocol.types import (
    Message,
    MessageOrigin,
    MessageRole,
    TextContent,
    with_message_origin,
)
from zeta.server import ZetaServer
from zeta.server.runtime import ServerRuntime


def _append_user(store: Any, text: str) -> None:
    store.append_message(
        with_message_origin(Message(MessageRole.USER, [TextContent(text)]), MessageOrigin.USER)
    )
    store.append_message(Message(MessageRole.ASSISTANT, [TextContent("ok")]))


async def _connect(
    server: ZetaServer,
    writers: list[asyncio.StreamWriter],
    *,
    features: list[str],
    role: str = "controller",
) -> tuple[ServeClient, dict[str, Any]]:
    reader, writer = await asyncio.open_unix_connection(str(server.socket_path), limit=2 * 1024 * 1024)
    writers.append(writer)
    client = ServeClient(reader, writer)
    hello: dict[str, Any] = {"protocol_version": "1.2", "features": features}
    if role == "observer":
        hello["role"] = "observer"
    reply = await client.request("hello", "hello", hello)
    assert "result" in reply, reply
    return client, reply["result"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "expected_scope", "other_admitted"),
    [
        pytest.param("default", "launch", False, id="default-is-launch"),
        pytest.param("launch", "launch", False, id="explicit-launch"),
        pytest.param("home", "home", True, id="explicit-home"),
    ],
)
async def test_read_scope_public_handlers_table(
    tmp_path: Path, mode: str, expected_scope: str, other_admitted: bool,
) -> None:
    """Read scope is a permission boundary: default and launch refuse other-project sessions
    with session_out_of_scope across public handlers; home admits every stored session."""
    home = tmp_path / "home"
    launch_cwd = tmp_path / "alpha"
    other_cwd = tmp_path / "beta"
    launch_cwd.mkdir()
    other_cwd.mkdir()

    kwargs: dict[str, Any] = {
        "home": home,
        "cwd": launch_cwd,
        "provider": "codex",
        "socket_path": short_socket_path(tmp_path),
        "backend_factory": lambda provider, model, _home: (FakeBackend([]), model or "offline"),
    }
    if mode != "default":
        kwargs["read_scope"] = mode
    server = ZetaServer(**kwargs)
    (server.home / "settings.toml").write_text("[retention]\ndays = 0\n")

    role_id = "a" * 32

    def seed() -> tuple[str, str, str, str]:
        manager = server.manager
        registry = manager.project_registry
        assert registry is not None
        proj_a = registry.create_project("alpha", "repo", str(launch_cwd.resolve())).project_id
        proj_b = registry.create_project("beta", "repo", str(other_cwd.resolve())).project_id
        s_same = manager.create(
            provider="codex", model="offline", cwd=launch_cwd, project_id=proj_a, auto_project=False,
        )
        _append_user(s_same.store, "alpha prompt")
        s_same.store.close()
        with claim_role(registry, proj_a, role_id) as claim:
            claim.switch(
                expected=None,
                switch_id="b" * 32,
                new_root=s_same.metadata.session_id,
                refs=(),
                permit=role_host.host_permit,
            )
        s_other = manager.create(
            provider="codex", model="offline", cwd=other_cwd, project_id=proj_b, auto_project=False,
        )
        _append_user(s_other.store, "beta prompt")
        s_other.store.close()
        s_delete = manager.create(
            provider="codex", model="offline", cwd=other_cwd, project_id=proj_b, auto_project=False,
        )
        s_delete.store.close()
        return proj_a, s_same.metadata.session_id, s_other.metadata.session_id, s_delete.metadata.session_id

    proj_a, same_id, other_id, delete_id = await asyncio.to_thread(seed)
    writers: list[asyncio.StreamWriter] = []
    features = [
        "multi_controller",
        "session_in_scope",
        "session_history_read_v1",
        "state_read_v1",
        "home_read_scope_v1",
        "durable_roles_v1",
    ]
    try:
        await server.start()
        client, hello = await _connect(server, writers, features=features)
        caps = hello["capabilities"]
        assert "home_read_scope_v1" in caps["features"]
        assert caps["read_scope"] == expected_scope

        # Durable roles stay bound to the launch project in both launch and home modes.
        roles_reply = await client.request("roles", "state_roles", {})
        assert "result" in roles_reply, (mode, roles_reply)
        [role_row] = roles_reply["result"]["roles"]
        assert (role_row["role_id"], role_row["current_root"], role_row["generation"]) == (role_id, same_id, 1)
        role_open_reply = await client.request("role-open", "role_open", {"role_id": role_id})
        assert "result" in role_open_reply, (mode, role_open_reply)
        assert (role_open_reply["result"]["role_id"], role_open_reply["result"]["session"]["session_id"]) == (
            role_id, same_id,
        )

        # Connection without home_read_scope_v1 does not get capabilities.read_scope,
        # yet still inherits the server's scope enforcement.
        plain, plain_hello = await _connect(
            server, writers,
            features=["multi_controller", "session_history_read_v1"],
        )
        assert "read_scope" not in plain_hello["capabilities"]

        # Observer with home_read_scope_v1 also sees capabilities.read_scope.
        _obs, obs_hello = await _connect(
            server, writers,
            features=["serve_observers", "home_read_scope_v1"],
            role="observer",
        )
        assert obs_hello["capabilities"]["read_scope"] == expected_scope

        # list_sessions and state_sessions flag in_scope on every row
        listed = await client.request("ls", "list_sessions", {})
        by_id = {row["session_id"]: row for row in listed["result"]["sessions"]}
        assert by_id[same_id]["in_scope"] is True
        assert by_id[other_id]["in_scope"] is other_admitted

        stated = await client.request("ss", "state_sessions", {})
        state_by_id = {row["session_id"]: row for row in stated["result"]["items"]}
        assert state_by_id[same_id]["in_scope"] is True
        assert state_by_id[other_id]["in_scope"] is other_admitted

        # Public by-id handlers against the other-project session
        checks = [
            ("history-plain", plain, "session_history_read", {"session_id": other_id}),
            ("history", client, "session_history_read", {"session_id": other_id}),
            ("state-detail", client, "state_session", {"session_id": other_id, "collection": "agents"}),
            ("rename", client, "rename_session", {"session_id": other_id, "name": "renamed-beta"}),
            ("delete", client, "delete_session", {"session_id": delete_id}),
            ("resume", client, "resume", {"session_id": other_id}),
        ]
        for req_id, conn, method, params in checks:
            reply = await conn.request(req_id, method, params)
            if other_admitted:
                assert "result" in reply, (mode, req_id, reply)
            else:
                assert "error" in reply, (mode, req_id, reply)
                assert reply["error"]["code"] == -32602, (mode, req_id, reply)
                assert reply["error"]["data"]["code"] == "session_out_of_scope", (mode, req_id, reply)
                assert reply["error"]["data"]["scope_project_id"] == proj_a
    finally:
        await close_serve(server, *writers)


@pytest.mark.asyncio
async def test_home_read_scope_works_without_readable_project_registry(tmp_path: Path) -> None:
    home = tmp_path / "home"
    cwd = tmp_path / "work"
    cwd.mkdir()
    server = ZetaServer(
        home=home, cwd=cwd, provider="codex", socket_path=short_socket_path(tmp_path),
        backend_factory=lambda provider, model, _home: (FakeBackend([]), model or "offline"),
        read_scope="home",
    )
    (server.home / "settings.toml").write_text("[retention]\ndays = 0\n")
    opened = await asyncio.to_thread(
        server.manager.create, provider="codex", model="offline", cwd=cwd, auto_project=False,
    )
    sid = opened.metadata.session_id
    await asyncio.to_thread(_append_user, opened.store, "hello")
    opened.store.close()
    projects_dir = server.home / "projects"
    projects_dir.mkdir(mode=0o755)
    os.chmod(projects_dir, 0o755)
    writers: list[asyncio.StreamWriter] = []
    try:
        await server.start()
        client, hello = await _connect(
            server, writers,
            features=["home_read_scope_v1", "session_in_scope", "session_history_read_v1", "state_read_v1"],
        )
        assert hello["capabilities"]["read_scope"] == "home"
        stated = await client.request("ss", "state_sessions", {})
        assert stated["result"]["items"][0]["in_scope"] is True
        hist = await client.request("hist", "session_history_read", {"session_id": sid})
        assert "result" in hist, hist
    finally:
        os.chmod(projects_dir, 0o700)
        await close_serve(server, *writers)


@pytest.mark.asyncio
async def test_hello_reports_prebuilt_runtime_read_scope(tmp_path: Path) -> None:
    """hello reads the mode from the runtime's ReadScope rather than a duplicate ZetaServer field."""
    home = tmp_path / "home"
    cwd = tmp_path / "work"
    cwd.mkdir()
    runtime = await asyncio.to_thread(
        ServerRuntime,
        home,
        cwd=cwd,
        provider="codex",
        backend_factory=lambda provider, model, _home: (FakeBackend([]), model or "offline"),
        read_scope="home",
    )
    (home / "settings.toml").write_text("[retention]\ndays = 0\n")
    server = ZetaServer(
        home=home,
        socket_path=short_socket_path(tmp_path),
        runtime=runtime,
    )
    writers: list[asyncio.StreamWriter] = []
    try:
        await server.start()
        _client, hello = await _connect(server, writers, features=["home_read_scope_v1"])
        assert hello["capabilities"]["read_scope"] == "home"
    finally:
        await close_serve(server, *writers)


def test_serve_cli_read_scope_argument() -> None:
    parser = build_parser()
    assert parser.parse_args(["serve"]).read_scope == "launch"
    assert parser.parse_args(["serve", "--read-scope", "launch"]).read_scope == "launch"
    assert parser.parse_args(["serve", "--read-scope", "home"]).read_scope == "home"
    with pytest.raises(SystemExit):
        parser.parse_args(["serve", "--read-scope", "all"])
    with pytest.raises(ValueError, match="read_scope"):
        ZetaServer(read_scope="all")  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_state_sessions_query_table_and_cli_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Table test covering title/preview/cwd/session_id-prefix matching, filter combination,
    preview truncation (<=160 code points), feature gating, cursor binding, empty results,
    and CLI parity via `zeta session list --query`."""
    home = tmp_path / "home"
    cwd_one = tmp_path / "workspace-orchid"
    cwd_two = tmp_path / "workspace-granite"
    cwd_one.mkdir()
    cwd_two.mkdir()

    server = ZetaServer(
        home=home, cwd=cwd_one, provider="codex", socket_path=short_socket_path(tmp_path),
        backend_factory=lambda provider, model, _home: (FakeBackend([]), model or "offline"),
        read_scope="home",
    )
    (server.home / "settings.toml").write_text("[retention]\ndays = 0\n")

    def seed() -> dict[str, str]:
        registry = ProjectRegistry(server.home / "projects")
        proj_a = registry.create_project("orchid", "repo", str(cwd_one.resolve())).project_id
        proj_b = registry.create_project("granite", "repo", str(cwd_two.resolve())).project_id
        manager = server.manager

        s_title = manager.create(
            provider="codex", model="offline", cwd=cwd_one, project_id=proj_a,
            name="Release Checklist", auto_project=False,
        )
        _append_user(s_title.store, "alpha regular message")
        s_title.store.close()

        s_preview = manager.create(
            provider="codex", model="offline", cwd=cwd_one, project_id=proj_a,
            name="Misc", auto_project=False,
        )
        long_prompt = "\x1b[31mZephyr\x1b[0m   deployment\n" + ("a\u0301" * 120)
        _append_user(s_preview.store, long_prompt)
        s_preview.store.close()

        s_cwd = manager.create(
            provider="codex", model="offline", cwd=cwd_two, project_id=proj_b,
            name="Granite Work", auto_project=False,
        )
        _append_user(s_cwd.store, "sharedtoken in granite")
        s_cwd.store.close()

        s_empty = manager.create(
            provider="codex", model="offline", cwd=cwd_one, project_id=proj_a,
            name="sharedtoken empty", auto_project=False,
        )
        s_empty.store.close()

        return {
            "proj_a": proj_a,
            "proj_b": proj_b,
            "title": s_title.metadata.session_id,
            "preview": s_preview.metadata.session_id,
            "cwd": s_cwd.metadata.session_id,
            "empty": s_empty.metadata.session_id,
        }

    ids = await asyncio.to_thread(seed)
    writers: list[asyncio.StreamWriter] = []
    try:
        await server.start()
        # Without state_sessions_query_v1: no preview/cwd and query param is rejected.
        plain, _ = await _connect(server, writers, features=["state_read_v1"])
        plain_page = await plain.request("plain-list", "state_sessions", {})
        assert "result" in plain_page, plain_page
        assert all("preview" not in row and "cwd" not in row for row in plain_page["result"]["items"])
        rejected = await plain.request("plain-query", "state_sessions", {"query": "release"})
        assert rejected["error"]["code"] == -32602
        assert rejected["error"]["data"]["code"] == "invalid_params"

        # With state_sessions_query_v1 (also works for observer: Access.READ).
        client, hello = await _connect(
            server, writers,
            features=["serve_observers", "state_read_v1", "state_sessions_query_v1"],
            role="observer",
        )
        assert "state_sessions_query_v1" in hello["capabilities"]["features"]

        # Unfiltered query-enabled list adds preview (<=160 code points) and cwd.
        full = (await client.request("full", "state_sessions", {}))["result"]
        rows_by_id = {row["session_id"]: row for row in full["items"]}
        assert len(rows_by_id[ids["preview"]]["preview"]) <= 160
        assert rows_by_id[ids["preview"]]["preview"].startswith("Zephyr deployment ")
        assert "\x1b" not in rows_by_id[ids["preview"]]["preview"]
        assert rows_by_id[ids["empty"]]["preview"] == ""
        assert rows_by_id[ids["cwd"]]["cwd"] == str(cwd_two)

        # Pick a middle substring of ids["title"] that cannot match title/preview/cwd/prefix.
        middle_hex = ids["title"][10:22]
        assert not ids["title"].startswith(middle_hex)

        # Table of query cases: (params, expected session ids set)
        query_cases: list[tuple[str, dict[str, Any], set[str]]] = [
            ("title-substring", {"query": "CHECKLIST"}, {ids["title"]}),
            ("preview-substring", {"query": "zephyr DEPLOYMENT"}, {ids["preview"]}),
            ("cwd-substring", {"query": "WORKSPACE-GRANITE"}, {ids["cwd"]}),
            ("id-prefix", {"query": ids["empty"][:10].upper()}, {ids["empty"]}),
            ("id-middle-no-match", {"query": middle_hex}, set()),
            ("empty-result", {"query": "definitely-no-session-matches-this"}, set()),
            ("multi-match", {"query": "SHAREDTOKEN"}, {ids["cwd"], ids["empty"]}),
            ("combined-project", {"query": "sharedtoken", "project_id": ids["proj_b"]}, {ids["cwd"]}),
            ("combined-status", {"query": "sharedtoken", "status": "running"}, set()),
        ]
        for name, params, want_ids in query_cases:
            reply = await client.request(f"q-{name}", "state_sessions", params)
            assert "result" in reply, (name, reply)
            got_ids = {row["session_id"] for row in reply["result"]["items"]}
            assert got_ids == want_ids, (name, got_ids, want_ids)
            if not want_ids:
                assert reply["result"]["next_cursor"] is None

        # Cursor pagination + binding to query
        page1 = (await client.request("p1", "state_sessions", {"query": "sharedtoken", "limit": 1}))["result"]
        assert len(page1["items"]) == 1
        cursor = page1["next_cursor"]
        assert cursor is not None

        page2 = (
            await client.request("p2", "state_sessions", {"query": "sharedtoken", "limit": 1, "cursor": cursor})
        )["result"]
        assert len(page2["items"]) == 1
        assert page2["next_cursor"] is None
        assert {page1["items"][0]["session_id"], page2["items"][0]["session_id"]} == {ids["cwd"], ids["empty"]}

        # Cursor from query="sharedtoken" refused for another query or omitted query
        for bad_id, bad_params in (
            ("other-query", {"query": "checklist", "cursor": cursor}),
            ("case-diff-query", {"query": "SHAREDTOKEN", "cursor": cursor}),
            ("no-query", {"cursor": cursor}),
            ("null-query", {"query": None, "cursor": cursor}),
        ):
            err = await client.request(bad_id, "state_sessions", bad_params)
            assert err["error"]["code"] == -32602, (bad_id, err)
            assert err["error"]["data"]["code"] == "invalid_params", (bad_id, err)

        # Cursor from unfiltered query refused when query is added
        unfiltered_p1 = (await client.request("u1", "state_sessions", {"limit": 1}))["result"]
        assert unfiltered_p1["next_cursor"] is not None
        err = await client.request("u-mismatch", "state_sessions", {
            "query": "sharedtoken", "cursor": unfiltered_p1["next_cursor"],
        })
        assert err["error"]["code"] == -32602
        assert err["error"]["data"]["code"] == "invalid_params"

        # Invalid query values
        for bad_val in ("", "x" * 201, 42, True, ["a"]):
            err = await client.request("bad-q", "state_sessions", {"query": bad_val})
            assert err["error"]["code"] == -32602, (bad_val, err)
            assert err["error"]["data"]["code"] == "invalid_params", (bad_val, err)

        # CLI parity: `zeta session list --query <text>` returns the same rows in the same order
        monkeypatch.setenv("ZETA_HOME", str(home))
        parser = build_parser()
        for q_text in ("sharedtoken", "zephyr", "workspace-granite", ids["empty"][:8].upper()):
            serve_items = (await client.request("cli-cmp", "state_sessions", {"query": q_text}))["result"]["items"]
            out, err_buf = io.StringIO(), io.StringIO()
            code = await asyncio.to_thread(
                cli_session.run,
                parser.parse_args(["session", "list", "--query", q_text]),
                stdout=out,
                stderr=err_buf,
            )
            assert code == 0, err_buf.getvalue()
            lines = [line for line in out.getvalue().splitlines()[1:] if line.strip()]
            cli_prefixes = [line.split()[0] for line in lines]
            assert cli_prefixes == [row["session_id"][:8] for row in serve_items], (q_text, lines)

        # CLI empty result, invalid length, and mutually exclusive flag
        out, err_buf = io.StringIO(), io.StringIO()
        code = await asyncio.to_thread(
            cli_session.run,
            parser.parse_args(["session", "list", "--query", "no-such-session"]),
            stdout=out, stderr=err_buf,
        )
        assert code == 0
        assert "no matching" in out.getvalue()

        for bad_args in (
            ["session", "list", "--query", ""],
            ["session", "list", "--query", "x" * 201],
            ["session", "list", "--retention-dry-run", "--query", "foo"],
        ):
            out, err_buf = io.StringIO(), io.StringIO()
            code = await asyncio.to_thread(
                cli_session.run, parser.parse_args(bad_args), stdout=out, stderr=err_buf,
            )
            assert code == 2, (bad_args, out.getvalue(), err_buf.getvalue())
    finally:
        await close_serve(server, *writers)


def test_state_sessions_query_bounded_on_large_transcript(tmp_path: Path) -> None:
    """Preview read uses the bounded prefix helper and never scans past MAX_PREFIX_BYTES."""
    from zeta.core.store.preview import MAX_PREFIX_BYTES
    from zeta.server.protocol import MethodDescriptor
    from zeta.server.read_sessions import read_session_page

    home = tmp_path / "home"
    cwd = tmp_path / "work"
    cwd.mkdir()
    manager = SessionManager(home)
    opened = manager.create(provider="codex", model="offline", cwd=cwd, auto_project=False)
    sid = opened.metadata.session_id
    # Write a huge assistant filler before a late user message past MAX_PREFIX_BYTES:
    # the bounded preview reader must stop within MAX_PREFIX_BYTES and not find the tail marker.
    opened.store.append_message(Message(MessageRole.ASSISTANT, [TextContent("x" * (MAX_PREFIX_BYTES + 1024))]))
    _append_user(opened.store, "LATE_TAIL_NEEDLE")
    opened.store.close()

    page = read_session_page(
        home, MethodDescriptor.STATE_SESSIONS, {"query": "LATE_TAIL_NEEDLE"}, lambda _: True, {},
        session_query=True,
    )
    assert page["items"] == []
    unfiltered = read_session_page(
        home, MethodDescriptor.STATE_SESSIONS, {}, lambda _: True, {},
        session_query=True,
    )
    assert [row["session_id"] for row in unfiltered["items"]] == [sid]
    assert unfiltered["items"][0]["preview"] == ""


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["home", "launch"])
async def test_state_session_groups_table(tmp_path: Path, mode: str) -> None:
    """state_session_groups: readable sessions grouped by project, newest group first, with count,
    latest_ns, and the newest rows; group paging, no_project paging, launch scope, and gating."""
    home = tmp_path / "home"
    alpha = tmp_path / "alpha"
    beta = tmp_path / "beta"
    loose = tmp_path / "loose"
    for path in (alpha, beta, loose):
        path.mkdir()
    server = ZetaServer(
        home=home, cwd=alpha, provider="codex", socket_path=short_socket_path(tmp_path),
        backend_factory=lambda provider, model, _home: (FakeBackend([]), model or "offline"),
        read_scope=mode,
    )
    (server.home / "settings.toml").write_text("[retention]\ndays = 0\n")

    def seed() -> dict[str, Any]:
        registry = server.manager.project_registry
        assert registry is not None
        proj_a = registry.create_project("alpha", "repo", str(alpha.resolve())).project_id
        proj_b = registry.create_project("beta", "repo", str(beta.resolve())).project_id
        ids: dict[str, Any] = {"proj_a": proj_a, "proj_b": proj_b}
        # creation order sets updated_at: newest group is loose (l2), then beta (b1), then alpha (a3)
        for key, cwd, project in (
            ("a1", alpha, proj_a), ("a2", alpha, proj_a), ("a3", alpha, proj_a),
            ("l1", loose, None), ("b1", beta, proj_b), ("l2", loose, None),
        ):
            opened = server.manager.create(
                provider="codex", model="offline", cwd=cwd, project_id=project, name=key, auto_project=False,
            )
            opened.store.close()
            ids[key] = opened.metadata.session_id
        return ids

    ids = await asyncio.to_thread(seed)
    writers: list[asyncio.StreamWriter] = []
    features = ["multi_controller", "state_read_v1", "state_sessions_query_v1", "state_session_groups_v1"]
    try:
        await server.start()
        client, hello = await _connect(server, writers, features=features)
        assert "state_session_groups_v1" in hello["capabilities"]["features"]

        def shape(items: list[dict[str, Any]]) -> list[tuple[Any, ...]]:
            return [
                (item["project_id"], item["name"], item["session_count"], [row["title"] for row in item["sessions"]])
                for item in items
            ]

        reply = await client.request("g", "state_session_groups", {"rows": 2})
        result = reply["result"]
        expected_all = [
            (None, None, 2, ["l2", "l1"]),
            (ids["proj_b"], "beta", 1, ["b1"]),
            (ids["proj_a"], "alpha", 3, ["a3", "a2"]),
        ]
        if mode == "home":
            assert shape(result["items"]) == expected_all, result
            assert result["next_cursor"] is None
            latest = [item["latest_ns"] for item in result["items"]]
            assert latest == sorted(latest, reverse=True) and latest[0] > 0
            assert {"preview", "cwd", "in_scope"} <= result["items"][0]["sessions"][0].keys()

            # one group per page; the cursor walks the same order and ends
            seen = []
            cursor = None
            for _ in range(4):
                page = (await client.request("gp", "state_session_groups", {
                    "rows": 2, "limit": 1, **({"cursor": cursor} if cursor else {}),
                }))["result"]
                seen.extend(shape(page["items"]))
                cursor = page["next_cursor"]
                if cursor is None:
                    break
            assert seen == expected_all
            # a cursor is bound to its rows value
            first = (await client.request("g1", "state_session_groups", {"rows": 2, "limit": 1}))["result"]
            bad = await client.request("gb", "state_session_groups", {"rows": 3, "cursor": first["next_cursor"]})
            assert bad["error"]["code"] == -32602, bad

            # no_project pages the no-project group; it does not combine with project_id
            loose_rows = (await client.request("np", "state_sessions", {"no_project": True}))["result"]["items"]
            assert [row["title"] for row in loose_rows] == ["l2", "l1"]
            paged = (await client.request("np1", "state_sessions", {"no_project": True, "limit": 1}))["result"]
            rest = (await client.request("np2", "state_sessions", {
                "no_project": True, "limit": 1, "cursor": paged["next_cursor"],
            }))["result"]
            assert [row["title"] for row in paged["items"] + rest["items"]] == ["l2", "l1"]
            mixed = await client.request("npx", "state_sessions", {"no_project": True, "project_id": ids["proj_a"]})
            assert mixed["error"]["code"] == -32602, mixed
        else:
            # launch scope: only the launch project's group
            assert shape(result["items"]) == [expected_all[2]], result

        for params in ({"rows": 0}, {"rows": 21}, {"limit": 0}, {"extra": 1}):
            invalid = await client.request("gi", "state_session_groups", params)
            assert invalid["error"]["code"] == -32602, (params, invalid)

        # without the feature: no method, and state_sessions refuses no_project
        plain, _ = await _connect(server, writers, features=["multi_controller", "state_read_v1", "state_sessions_query_v1"])
        missing = await plain.request("gm", "state_session_groups", {})
        assert "error" in missing, missing
        refused = await plain.request("nr", "state_sessions", {"no_project": True})
        assert refused["error"]["code"] == -32602, refused
    finally:
        await close_serve(server, *writers)
