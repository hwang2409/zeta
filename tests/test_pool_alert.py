"""ZETA-630 S6: one host-wide attention item while model classes have no usable account."""

from __future__ import annotations

import asyncio
import json
import multiprocessing
import os
import time
from pathlib import Path

import pytest

from tests.support.credentials import named_account_credentials
from tests.support.owned import hang_guard, owned_app
from tests.support.pool_alert_processes import choose_once, crash_after_claim, exhaust
from tests.support.serve_close import close_serve
from tests.test_accounts_exhaustion import _codex_token
from tests.test_attention_batch_ui import _make_app, _rendered_text
from tests.test_child_provider_failover import _seed_usage
from tests.test_server import _connect, _request, _seed_slash_fixtures
from zeta.accounts.pool import Mark, PoolFact, clear_login_mark
from zeta.accounts.pool_alert import alert_attention_id, class_exhausted
from zeta.accounts.store import AccountId, AccountStore
from zeta.attention_records import AttentionStore
from zeta.core.session import SessionManager
from zeta.oauth import OAuthTokens
from zeta.server import ZetaServer
from zeta.storage_format import advance

# the alert is a cross-process claim under flock (pool.lock, then the attention lock)
pytestmark = pytest.mark.platform

CODEX = "gpt-6.2-sol"
OPUS = "claude-opus-5-5"
CODEX_FIRST = AccountId("codex", "first")
CODEX_SECOND = AccountId("codex", "second")
CLAUDE_FIRST = AccountId("anthropic", "first")


def _accounts(home: Path) -> None:
    for account in (CODEX_FIRST, CODEX_SECOND, CLAUDE_FIRST):
        token = _codex_token(account.name) if account.provider == "codex" else "token-first"
        # an email and workspace give each login an identity digest the item must never carry
        named_account_credentials(home, account.provider, account.name).save(
            OAuthTokens(token, "refresh", 4_000_000_000, f"{account.name}@example.test", "Org"),
        )
    store = AccountStore(home)
    store.set_default(CODEX_FIRST)
    store.set_default(CLAUDE_FIRST)


def _home(tmp_path: Path) -> tuple[Path, Path, Path]:
    """A home with two codex accounts and one claude account, and two root sessions."""
    home = tmp_path / "home"
    advance(home, expected_epoch=0)
    _accounts(home)
    manager = SessionManager(home)
    roots = []
    for _ in range(2):
        opened = manager.create(provider="codex", model=CODEX, cwd=tmp_path)
        roots.append(opened.store.session_dir)
        opened.store.close()
    return home, roots[0], roots[1]


def _spend(home: Path, *accounts: AccountId, seconds: float = 3600) -> float:
    until = time.time() + seconds
    assert AccountStore(home).pool.commit([
        PoolFact(str(account), "mark", Mark("usage_limit", until)) for account in accounts
    ])
    return until


def _items(home: Path) -> list[dict]:
    return [json.loads(path.read_bytes()) for path in sorted((home / "sessions").glob("*/attention/*.json"))]


def _alert(home: Path) -> dict | None:
    state = AccountStore(home).pool.read()
    assert state is not None
    return None if state.alert is None else dict(state.alert)


def _wake_seq(home: Path) -> int:
    wake = home / "accounts" / "pool.wake"
    return json.loads(wake.read_text())["seq"] if wake.exists() else 0


def test_default_and_a_user_class_on_the_same_accounts_file_one_item_listing_both(tmp_path: Path) -> None:
    home, root, other = _home(tmp_path)
    until = _spend(home, CODEX_FIRST, CODEX_SECOND, CLAUDE_FIRST)
    store = AccountStore(home)
    class_exhausted(store, root / "agents" / "1", "codex_only", [CODEX])
    class_exhausted(store, other, "default", [OPUS, CODEX])
    # a repeat (a waiting child's next Deciding pass) changes nothing
    class_exhausted(store, root, "codex_only", [CODEX])
    (item,) = _items(home)
    alert = _alert(home)
    assert alert is not None and alert["classes"] == ["codex_only", "default"]
    assert alert["accounts"] == ["anthropic:first", "codex:first", "codex:second"]
    assert item["id"] == alert["attention_id"] == alert_attention_id(alert["episode"])
    assert item["session_id"] == root.name == alert["session_id"], "filed in the first claimer's root"
    assert item["kind"] == "deferred" and item["status"] == "open" and item["lane"] == "account_pool"
    assert item["title"] == "deferred: no usable account for model class codex_only, default"
    reset = time.strftime("%Y-%m-%d %H:%M", time.gmtime(until))
    for account in ("anthropic:first", "codex:first", "codex:second"):
        assert f"{account} resets {reset} UTC." in item["why"], item["why"]
    assert "`zeta login <provider> --account <name>`" in item["why"] and "`/accounts login`" in item["why"]
    assert len(item["why"]) <= 600
    raw = b"".join(path.read_bytes() for path in (home / "sessions").glob("*/attention/*.json"))
    identities = [display.identity for display in store.list_display() if display.identity]
    assert identities, "the logins carry an identity digest"
    for secret in (*identities, "first@example.test", _codex_token("first"), _codex_token("second"), "token-first", "refresh"):
        assert secret.encode() not in raw + (home / "accounts" / "pool.json").read_bytes(), secret


def test_simultaneous_exhaustion_from_two_processes_files_exactly_one_item(tmp_path: Path) -> None:
    home, root, other = _home(tmp_path)
    _spend(home, CODEX_FIRST, CODEX_SECOND)
    context = multiprocessing.get_context("spawn")
    barrier = context.Barrier(2)
    processes = [
        context.Process(target=exhaust, args=(str(home), str(session), "codex_only", [CODEX], barrier))
        for session in (root, other)
    ]
    for process in processes:
        process.start()
    for process in processes:
        process.join(hang_guard(30))
    assert [process.exitcode for process in processes] == [0, 0]
    for process in processes:
        process.close()
    (item,) = _items(home)
    alert = _alert(home)
    assert alert is not None and item["id"] == alert["attention_id"] and item["session_id"] == alert["session_id"]


def test_a_crash_after_the_claim_leaves_the_next_claimer_to_file_the_recorded_item(tmp_path: Path) -> None:
    home, root, other = _home(tmp_path)
    _spend(home, CODEX_FIRST, CODEX_SECOND)
    process = multiprocessing.get_context("spawn").Process(
        target=crash_after_claim, args=(str(home), str(root), "codex_only", [CODEX]),
    )
    process.start()
    process.join(hang_guard(30))
    assert process.exitcode == -9, "the claimer died after its claim"
    process.close()
    claimed = _alert(home)
    assert claimed is not None and claimed["session_id"] == root.name and _items(home) == []
    class_exhausted(AccountStore(home), other, "codex_only", [CODEX])
    (item,) = _items(home)
    assert _alert(home) == claimed, "the same episode"
    assert (item["id"], item["session_id"]) == (claimed["attention_id"], root.name), "filed in the recorded session"


def test_a_review_between_claim_and_request_leaves_no_orphan_open_item(tmp_path: Path, monkeypatch) -> None:
    home, root, _ = _home(tmp_path)
    _spend(home, CODEX_FIRST, CODEX_SECOND)
    store = AccountStore(home)
    real = AttentionStore.request

    def racing(self, **kwargs):
        # the pool lock is free here: a reviewer sees codex:first serve again and closes the episode
        assert store.pool.commit([PoolFact(str(CODEX_FIRST), "mark", None)])
        assert _alert(home) is None
        return real(self, **kwargs)

    # test-contract: seam run a reviewer in the window between the claim and the attention write
    monkeypatch.setattr(AttentionStore, "request", racing)
    class_exhausted(store, root, "codex_only", [CODEX])
    (item,) = _items(home)
    assert (item["status"], item["decision"]) == ("resolved", "accounts available again")
    assert _alert(home) is None


def test_a_second_zeta_home_on_the_same_account_home_leaves_no_orphan_open_item(tmp_path: Path) -> None:
    home, root, _ = _home(tmp_path)
    # another zeta home whose sessions use ``home`` as their account home (ZETA_ACCOUNT_HOME)
    elsewhere = tmp_path / "elsewhere"
    advance(elsewhere, expected_epoch=0)
    opened = SessionManager(elsewhere).create(provider="codex", model=CODEX, cwd=tmp_path)
    foreign = opened.store.session_dir
    opened.store.close()
    _spend(home, CODEX_FIRST, CODEX_SECOND)
    store = AccountStore(home)
    # a claimer in the other home files nothing: no later review could ever resolve its item
    class_exhausted(store, foreign / "agents" / "1", "codex_only", [CODEX])
    assert _alert(home) is None and _items(elsewhere) == []
    class_exhausted(store, root, "codex_only", [CODEX])
    claimed = _alert(home)
    assert claimed is not None and claimed["session_id"] == root.name
    # the other home's next claimer neither drops the account home's episode nor files its own
    class_exhausted(store, foreign, "default", [OPUS, CODEX])
    assert _alert(home) == claimed and _items(elsewhere) == []
    # the review (in the account home) resolves the one item it recorded
    assert store.pool.commit([PoolFact(str(CODEX_FIRST), "mark", None)])
    (item,) = _items(home)
    assert (item["id"], item["status"]) == (claimed["attention_id"], "resolved") and _alert(home) is None
    assert [row for row in (*_items(home), *_items(elsewhere)) if row["status"] == "open"] == []


def test_a_choose_time_review_closing_a_two_class_item_wakes_held_children_once(tmp_path: Path) -> None:
    home, root, other = _home(tmp_path)
    _spend(home, CODEX_FIRST, CODEX_SECOND)
    _seed_usage(home, CLAUDE_FIRST, 100.0)
    store = AccountStore(home)
    class_exhausted(store, root, "claude_only", [OPUS])
    class_exhausted(store, other, "codex_only", [CODEX])
    shared = _alert(home)
    assert shared is not None and shared["classes"] == ["claude_only", "codex_only"]
    before = _wake_seq(home)
    # claude's cached usage resets with no mark: only a pick of the listed account sees it
    _seed_usage(home, CLAUDE_FIRST, 10.0)
    choice = store.pool.choose([OPUS], CLAUDE_FIRST)
    assert choice is not None and str(choice.account) == "anthropic:first"
    (item,) = _items(home)
    assert item["status"] == "resolved" and _alert(home) is None
    assert _wake_seq(home) == before + 1, "one wake for the held codex_only children"
    # a woken codex_only child's next Deciding pass files a new item; filing wakes no one
    class_exhausted(store, other, "codex_only", [CODEX])
    refiled = _alert(home)
    assert refiled is not None and refiled["classes"] == ["codex_only"] and refiled["episode"] != shared["episode"]
    assert [row["id"] for row in _items(home) if row["status"] == "open"] == [refiled["attention_id"]]
    assert _wake_seq(home) == before + 1


def test_the_attention_write_runs_with_the_pool_lock_free(tmp_path: Path, monkeypatch) -> None:
    home, root, _ = _home(tmp_path)
    _spend(home, CODEX_FIRST, CODEX_SECOND)
    _seed_usage(home, CLAUDE_FIRST, 10.0)
    out = tmp_path / "choice.json"
    real = AttentionStore.request

    def with_second_process(self, **kwargs):
        process = multiprocessing.get_context("spawn").Process(
            target=choose_once, args=(str(home), OPUS, str(CLAUDE_FIRST), str(out)),
        )
        process.start()
        process.join(hang_guard(30))
        assert process.exitcode == 0
        process.close()
        return real(self, **kwargs)

    # test-contract: seam another process chooses while this one writes its attention item
    monkeypatch.setattr(AttentionStore, "request", with_second_process)
    class_exhausted(AccountStore(home), root, "codex_only", [CODEX])
    assert json.loads(out.read_text()) == "anthropic:first"
    state = AccountStore(home).pool.read()
    assert state is not None and len(state.picks["anthropic:first"]) == 1, "the pick was recorded: the lock was free"
    assert len(_items(home)) == 1


def test_a_login_with_usage_still_spent_narrows_the_item_and_kills_its_link(tmp_path: Path) -> None:
    home, root, _ = _home(tmp_path)
    store = AccountStore(home)
    stamp = time.time() - 120
    os.utime(store.credential_path(CODEX_FIRST), (stamp, stamp))
    assert store.pool.commit([PoolFact(str(CODEX_FIRST), "login", time.time() - 60)])
    until = _spend(home, CODEX_FIRST, CODEX_SECOND)
    # a running serve with a web origin and device pairing
    run = home / "run"
    run.mkdir(mode=0o700, exist_ok=True)
    (run / "serve.ws.json").write_text(json.dumps({
        "port": 1, "pid": os.getpid(), "ws_auth": ["subprotocol", "query", "device", "pair"],
        "web_origin": "https://host.example:8443",
    }))
    class_exhausted(store, root, "codex_only", [CODEX])
    alert = _alert(home)
    assert alert is not None and set(alert["refs"]) == {"codex:first"}
    ref = alert["refs"]["codex:first"]
    (item,) = _items(home)
    assert (
        f"codex:first needs login: https://host.example:8443/#/login/{ref} or on the host "
        "`zeta login codex --account first --replace` or TUI `/accounts login codex first`."
    ) in item["why"], item["why"]
    # the operator logs codex:first in; its usage limit still holds
    os.utime(store.credential_path(CODEX_FIRST))
    assert clear_login_mark(store.credential_path(CODEX_FIRST))
    (item,) = _items(home)
    alert = _alert(home)
    assert item["status"] == "open" and alert is not None and alert["refs"] == {}, "the ref died with the login"
    reset = time.strftime("%Y-%m-%d %H:%M", time.gmtime(until))
    assert f"codex:first resets {reset} UTC." in item["why"] and "/#/login/" not in item["why"]
    # the mark ends early: the class can run again, the item closes once
    assert store.pool.commit([PoolFact(str(CODEX_SECOND), "mark", None)])
    (item,) = _items(home)
    assert (item["status"], item["decision"]) == ("resolved", "accounts available again: codex:second")
    assert _alert(home) is None


def test_without_a_web_origin_the_item_has_host_text_only(tmp_path: Path) -> None:
    home, root, _ = _home(tmp_path)
    store = AccountStore(home)
    stamp = time.time() - 120
    os.utime(store.credential_path(CODEX_FIRST), (stamp, stamp))
    assert store.pool.commit([PoolFact(str(CODEX_FIRST), "login", time.time() - 60)])
    _spend(home, CODEX_SECOND)
    run = home / "run"
    run.mkdir(mode=0o700, exist_ok=True)
    # no device pairing on this serve: no link even with an origin
    (run / "serve.ws.json").write_text(json.dumps({
        "pid": os.getpid(), "ws_auth": ["subprotocol", "query"], "web_origin": "https://host.example",
    }))
    class_exhausted(store, root, "codex_only", [CODEX])
    (item,) = _items(home)
    assert "/#/login/" not in item["why"] and "`zeta login codex --account first --replace`" in item["why"]


@pytest.mark.asyncio
async def test_the_item_renders_in_the_tui_and_as_a_serve_attention_row(tmp_path: Path) -> None:
    project = _seed_slash_fixtures(tmp_path)
    home = tmp_path / "home"
    server = ZetaServer(home=home, cwd=project, port=0, provider="codex")
    reader, writer = await _connect(server)
    try:
        async def rpc(method, params):
            response = (await _request(reader, writer, method, method, params))[-1]
            assert "result" in response, response
            return response["result"]

        await rpc("hello", {"protocol_version": "1.0", "client_version": "1.1", "features": ["state_read_v1"]})
        runtime = server.controllers.attached().runtime
        await asyncio.to_thread(runtime.manager.project_registry.create_project, "local", "test", project)
        session_id = (await rpc("new_session", {"provider": "codex"}))["session"]["session_id"]
        opened = runtime.opened
        project_id = opened.metadata.project_id
        await asyncio.to_thread(_accounts, home)
        await asyncio.to_thread(_spend, home, CODEX_FIRST, CODEX_SECOND)
        await asyncio.to_thread(
            class_exhausted, AccountStore(home), opened.store.session_dir, "codex_only", [CODEX],
        )
        (item,) = await asyncio.to_thread(_items, home)
        assert item["project_id"] == project_id
        page = await rpc("state_attention", {"project_id": project_id, "list": "action"})
        assert [(row["attention_id"], row["kind"], row["title"], row["requires_action"]) for row in page["items"]] == [
            (item["id"], "deferred", item["title"], True),
        ]
        app = await _make_app(home, opened, session_id)
        async with owned_app(app):
            rendered = _rendered_text(app)
            assert item["title"] in rendered, rendered
    finally:
        await close_serve(server, writer)
