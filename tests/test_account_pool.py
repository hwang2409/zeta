"""ZETA-630 S2: the machine-wide account pool (``accounts/pool.json``)."""

from __future__ import annotations

import asyncio
import builtins
import fcntl
import json
import logging
import os
import subprocess
import sys
import threading
import time
from datetime import UTC, datetime, timedelta
from io import StringIO
from pathlib import Path

import pytest
from rich.console import Console
from rich.text import Text
from websockets.asyncio.client import connect

from tests.support.credentials import named_account_credentials
from tests.support.owned import await_or_fail, hang_guard, owned_app
from tests.support.serve_contract import ServeClient
from tests.support.sockets import short_socket_path
from tests.test_accounts_exhaustion import _codex_token
from zeta.accounts import pool as pool_module
from zeta.accounts.pool import Mark, PoolFact, decode_pool, pool_wake_stamp
from zeta.accounts.session import SessionAccountContext
from zeta.accounts.store import AccountId, AccountStore
from zeta.accounts.usage import UsageSnapshot, UsageWindow, record_usage_snapshot
from zeta.core.session import SessionManager
from zeta.oauth import OAuthTokens
from zeta.providers.rate_limit_hold import local_stamp
from zeta.storage_format import advance

MODEL = "gpt-5.6-luna"
FIRST = AccountId("codex", "first")
SECOND = AccountId("codex", "second")


def _home(tmp_path: Path, *, epoch: int | None = None, used=(10.0, 10.0)) -> tuple[Path, AccountStore]:
    tmp_path.mkdir(mode=0o700, exist_ok=True)
    home = tmp_path / "home"
    advance(home, expected_epoch=0, target_epoch=epoch)
    for account in (FIRST, SECOND):
        named_account_credentials(home, account.provider, account.name).save(
            OAuthTokens(_codex_token(account.name), "refresh", 4_000_000_000)
        )
    store = AccountStore(home)
    store.set_default(FIRST)
    now = datetime.now(UTC)
    for account, percent in zip((FIRST, SECOND), used, strict=True):
        window = UsageWindow("primary", percent, 10_080, now + timedelta(days=1))
        record_usage_snapshot(store, account, UsageSnapshot(now, "usage_endpoint", (window,)), now)
    return home, store


def _pool_file(home: Path) -> Path:
    return home / "accounts" / "pool.json"


def _stored(home: Path):
    return decode_pool(_pool_file(home).read_bytes())


def _mark(account: AccountId, minutes: float = 30) -> PoolFact:
    return PoolFact(str(account), "mark", Mark("rate_limit", time.time() + minutes * 60))


@pytest.mark.platform
def test_two_processes_choose_at_once_record_both_picks_and_spread(tmp_path: Path) -> None:
    home, _ = _home(tmp_path)
    go = tmp_path / "go"
    script = (
        "import sys, time\n"
        "from pathlib import Path\n"
        "from zeta.accounts.store import AccountId, AccountStore\n"
        "store = AccountStore(Path(sys.argv[1]))\n"
        "go = Path(sys.argv[2])\n"
        "while not go.exists():\n"
        "    time.sleep(0.005)\n"
        f"print(store.pool.choose(({MODEL!r},), AccountId('codex', 'first')).account)\n"
    )
    workers = [
        subprocess.Popen(
            [sys.executable, "-c", script, str(home), str(go)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        for _ in range(2)
    ]
    try:
        go.touch()
        outputs = [worker.communicate(timeout=hang_guard(60)) for worker in workers]
    finally:
        for worker in workers:
            worker.kill()
    assert all(worker.returncode == 0 for worker in workers), outputs
    assert sorted(out.strip() for out, _ in outputs) == ["codex:first", "codex:second"], (
        f"equal headroom: the second chooser must see the first pick and spread: {outputs}"
    )
    stored = _stored(home)
    assert {account: len(picks) for account, picks in stored.picks.items()} == {
        "codex:first": 1, "codex:second": 1,
    }, "no lost update: both picks are in the shared file"


def test_choose_completes_while_another_thread_holds_the_provider_login_lock(tmp_path: Path) -> None:
    home, store = _home(tmp_path)
    held, release = threading.Event(), threading.Event()

    def login() -> None:
        with AccountStore(home).provider_login_lock("codex"):
            held.set()
            release.wait(hang_guard())

    holder = threading.Thread(target=login)
    holder.start()
    try:
        assert held.wait(hang_guard())
        result: list[object] = []
        chooser = threading.Thread(target=lambda: result.append(store.pool.choose((MODEL,), FIRST)))
        chooser.start()
        chooser.join(hang_guard())
        assert not chooser.is_alive(), "a pool call must not wait on a provider login lock"
        assert result and result[0] is not None
    finally:
        release.set()
        holder.join(hang_guard())


@pytest.mark.platform
def test_a_busy_pool_lock_ranks_by_usage_only_and_records_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    home, store = _home(tmp_path, used=(90.0, 10.0))
    assert store.pool.commit([_mark(SECOND)])
    before = _pool_file(home).read_bytes()
    monkeypatch.setattr(pool_module, "POOL_LOCK_TIMEOUT_SECONDS", 0.05)
    fd = os.open(home / "accounts" / "pool.lock", os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        with caplog.at_level(logging.WARNING, logger="zeta.accounts.pool"):
            choice = store.pool.choose((MODEL,), FIRST)
    finally:
        os.close(fd)
    assert choice is not None and choice.account == SECOND, (
        "without the lock the pool mark is not read; cached usage alone ranks"
    )
    assert _pool_file(home).read_bytes() == before, "a lock timeout records no pick"
    assert "account pool lock busy" in caplog.text


@pytest.mark.parametrize(
    "content",
    [
        b"{not json",
        b"x" * (pool_module.MAX_POOL_BYTES + 1),
        json.dumps({"version": 1, "picks": {}, "marks": {}, "extra_usage": {}, "login": {},
                    "alert": None, "lease": {}}).encode(),
        json.dumps({"version": True, "picks": {}, "marks": {}, "extra_usage": {}, "login": {},
                    "alert": None}).encode(),
        json.dumps({"version": 1, "picks": {"codex:first": [{"at": 1, "model": "m"}] * 17},
                    "marks": {}, "extra_usage": {}, "login": {}, "alert": None}).encode(),
    ],
    ids=["torn", "oversized", "unknown-key", "bool-version", "too-many-picks"],
)
def test_a_malformed_pool_file_is_rebuilt_empty_with_one_warning(
    tmp_path: Path, content: bytes, caplog: pytest.LogCaptureFixture
) -> None:
    home, store = _home(tmp_path)
    assert store.pool.choose((MODEL,), FIRST) is not None  # creates accounts/pool.*
    _pool_file(home).write_bytes(content)
    with caplog.at_level(logging.WARNING, logger="zeta.accounts.pool"):
        choice = store.pool.choose((MODEL,), FIRST)
    assert choice is not None and choice.account == FIRST
    assert [record.getMessage() for record in caplog.records] == [
        "account pool file is malformed; starting it empty"
    ]
    stored = _stored(home)
    assert {account: len(picks) for account, picks in stored.picks.items()} == {"codex:first": 1}


def test_status_polls_of_one_malformed_pool_file_warn_once(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    home, store = _home(tmp_path)
    assert store.pool.choose((MODEL,), FIRST) is not None  # creates accounts/pool.*
    _pool_file(home).write_bytes(b'{"version": 1, "pi')
    with caplog.at_level(logging.WARNING, logger="zeta.accounts.pool"):
        for _ in range(3):
            # serve's account_pool_status builds a new store per request; none of these reads repairs the file
            assert AccountStore(home).pool.status() is not None
    assert [record.getMessage() for record in caplog.records] == [
        "account pool file is malformed; starting it empty"
    ], "one warning per malformed file, not one per poll"


def test_a_crash_mid_write_keeps_the_old_pool_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home, store = _home(tmp_path)
    assert store.pool.commit([_mark(FIRST)])
    before = _pool_file(home).read_bytes()

    def crash(*args, **kwargs):
        raise OSError("crash before rename")

    monkeypatch.setattr(os, "replace", crash)
    with pytest.raises(OSError, match="crash before rename"):
        store.pool.commit([_mark(SECOND)])
    monkeypatch.undo()
    assert _pool_file(home).read_bytes() == before
    assert not [path.name for path in (home / "accounts").iterdir() if path.name.endswith(".tmp")]


def test_below_the_pool_epoch_nothing_is_written(tmp_path: Path) -> None:
    home, store = _home(tmp_path, epoch=32, used=(90.0, 10.0))
    choice = store.pool.choose((MODEL,), FIRST)
    assert choice is not None and choice.account == SECOND, "below the epoch usage still ranks"
    assert not store.pool.commit([_mark(FIRST)])
    store.pool.marks.mark(FIRST, "rate_limit", datetime.now(UTC) + timedelta(minutes=5))
    assert store.pool.marks.wait_idle(hang_guard())
    assert store.pool.status() is None
    assert not [path.name for path in (home / "accounts").iterdir() if path.name.startswith("pool.")]


def test_picks_and_identical_marks_never_wake_and_one_clear_wakes_once(tmp_path: Path) -> None:
    home, store = _home(tmp_path)
    for _ in range(3):
        assert store.pool.choose((MODEL,), FIRST) is not None
    assert pool_wake_stamp(home) is None, "a pick is not a usable-again fact"
    mark = _mark(SECOND)
    assert store.pool.commit([mark])
    written = os.stat(_pool_file(home)).st_ino
    for _ in range(5):
        assert not store.pool.commit([mark]), "an identical mark changes nothing"
    assert os.stat(_pool_file(home)).st_ino == written, "an identical mark writes nothing"
    assert pool_wake_stamp(home) is None, "a new mark is not a usable-again fact"

    assert store.pool.commit([PoolFact(str(SECOND), "mark", None)])
    woke = pool_wake_stamp(home)
    assert woke is not None
    assert json.loads((home / "accounts" / "pool.wake").read_text()) == {"version": 1, "seq": 1}
    assert not store.pool.commit([PoolFact(str(SECOND), "mark", None)])
    assert pool_wake_stamp(home) == woke, "clearing an absent mark wakes no one"


def test_write_behind_marks_coalesce_and_skip_unchanged(tmp_path: Path) -> None:
    home, store = _home(tmp_path)
    until = datetime.now(UTC) + timedelta(minutes=5)
    for _ in range(10):
        store.pool.marks.mark(FIRST, "rate_limit", until)
    assert store.pool.marks.wait_idle(hang_guard())
    written = os.stat(_pool_file(home)).st_ino
    for _ in range(10):
        store.pool.marks.mark(FIRST, "rate_limit", until)
        assert store.pool.marks.wait_idle(hang_guard())
    assert os.stat(_pool_file(home)).st_ino == written
    assert _stored(home).marks == {"codex:first": Mark("rate_limit", until.timestamp())}
    assert pool_wake_stamp(home) is None


@pytest.mark.parametrize("case", ["relogged", "still_out", "newer_logout"])
def test_a_login_mark_is_stale_once_oauth_json_is_newer(tmp_path: Path, case: str) -> None:
    _, store = _home(tmp_path, used=(90.0, 10.0))
    credential = store.credential_path(SECOND)
    mtime = credential.stat().st_mtime
    since = mtime - 60 if case == "relogged" else mtime + 60
    if case == "newer_logout":
        # an older logout first; the newer one must replace it, or the mark looks stale
        assert store.pool.commit([PoolFact(str(SECOND), "login", float(mtime - 60))])
    assert store.pool.commit([PoolFact(str(SECOND), "login", float(since))]), "each newer logout is recorded"
    choice = store.pool.choose((MODEL,), FIRST)
    assert choice is not None
    assert choice.account == (SECOND if case == "relogged" else FIRST), (
        "a login newer than the mark makes it stale; otherwise the account is skipped"
    )
    (row,) = [row for row in store.pool.status(store.list_display()).accounts if row.account == SECOND]
    assert (row.login_since is None) is (case == "relogged"), "the panel row matches choose"


def test_an_unexpected_drain_failure_does_not_stop_later_marks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    home, store = _home(tmp_path)
    original = store.pool.commit
    calls: list[int] = []

    def commit(facts):
        calls.append(len(facts))
        if len(calls) == 1:
            raise RuntimeError("unexpected")
        return original(facts)

    # test-contract: seam the first write-behind commit dies with an exception the drain does not expect
    monkeypatch.setattr(store.pool, "commit", commit)
    with pytest.MonkeyPatch.context() as quiet:
        quiet.setattr(threading, "excepthook", lambda args: None)
        store.pool.marks.mark(FIRST, "rate_limit", datetime.now(UTC) + timedelta(minutes=5))
        worker = store.pool.marks._worker
        assert worker is not None
        worker.join(hang_guard())
        assert not worker.is_alive() and store.pool.marks._worker is None, "the dead worker is released"
    store.pool.marks.mark(SECOND, "rate_limit", datetime.now(UTC) + timedelta(minutes=5))
    assert store.pool.marks.wait_idle(hang_guard())
    assert "codex:second" in _stored(home).marks, "a later mark still reaches the pool"


@pytest.mark.asyncio
async def test_hold_calls_on_the_event_loop_do_no_file_io(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home, _ = await asyncio.to_thread(_home, tmp_path)
    manager = SessionManager(home)
    opened = await asyncio.to_thread(manager.create, provider="codex", model=MODEL, cwd=tmp_path)
    try:
        context = await asyncio.to_thread(SessionAccountContext.load, home, manager, opened.metadata)
        await asyncio.to_thread(context.resolve, "codex")
        loop_thread = threading.get_ident()

        def guarded(original):
            def call(*args, **kwargs):
                if threading.get_ident() == loop_thread:
                    raise AssertionError(f"file I/O on the event loop: {original.__name__}{args[:1]}")
                return original(*args, **kwargs)
            return call

        for module, name in ((os, "open"), (os, "stat"), (os, "replace"), (builtins, "open")):
            monkeypatch.setattr(module, name, guarded(getattr(module, name)))
        now = datetime.now(UTC)
        until = context.record_rate_limit(FIRST, 60)
        assert context.held_until(now) == until
        assert context.clear_limit_hold(FIRST) is True
        assert context.held_until(now) is None
        assert context.clear_limit_hold(FIRST) is False
        monkeypatch.undo()
        assert await asyncio.to_thread(context.store.pool.marks.wait_idle, 10)
    finally:
        await asyncio.to_thread(opened.store.close)


@pytest.mark.asyncio
async def test_accounts_panel_renders_pool_and_account_rows(tmp_path: Path) -> None:
    from tests.support.fake_backend import FakeBackend
    from zeta.runtime.loop import AgentLoop
    from zeta.skills import SkillCatalog
    from zeta.tui.app import TUIApp

    home, store = await asyncio.to_thread(_home, tmp_path)
    until = time.time() + 1800
    await asyncio.to_thread(store.pool.commit, [PoolFact(str(SECOND), "mark", Mark("usage_limit", until))])
    await asyncio.to_thread(store.pool.choose, (MODEL,), FIRST)
    manager = SessionManager(home)
    opened = await asyncio.to_thread(manager.create, provider="codex", model="offline", cwd=tmp_path)
    try:
        context = await asyncio.to_thread(SessionAccountContext.load, home, manager, opened.metadata)
        loop = AgentLoop(FakeBackend([]), opened.store, skill_catalog=SkillCatalog.empty())
        loop.manager = manager
        loop.session_metadata = opened.metadata
        loop.account_context = context
        # one class with a model no provider knows, one with no usable model at all
        loop.tool_registry.model_classes = {"pair": ("gpt-6.2-sol", "mystery-model"), "ghost": ("mystery-model",)}
        app = TUIApp(loop, provider="codex", model="offline", zeta_home=home)
        async with owned_app(app):
            # test-contract: seam dispatch /accounts through the real slash command table.
            assert await app._slash_commands.dispatch_async(app, "/accounts") == ""
            output = StringIO()
            # test-contract: seam render the open picker card exactly as the TUI paints it.
            Console(file=output, force_terminal=False, width=100).print(app._picker_card())
            plain = Text.from_ansi(output.getvalue()).plain
            stamp = local_stamp(datetime.fromtimestamp(until, UTC))
            assert "pool · 2 accounts · 1 live pick · 1 skipped" in plain, plain
            assert f"pool: usage limit until {stamp}" in plain, plain
            assert "pool: 1 live pick" in plain, plain
            # codex:second is marked, so one codex account is ready; the unknown model is dropped
            assert "class pair · gpt-6.2-sol (1 ready)" in plain, plain
            assert "mystery-model" not in plain, plain
            assert "class ghost · no usable model" in plain, plain
            assert "class default · " in plain, plain
    finally:
        await asyncio.to_thread(opened.store.close)


@pytest.mark.asyncio
async def test_serve_account_pool_status_rows_carry_no_identity_or_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zeta.server import ZetaServer

    home, store = await asyncio.to_thread(_home, tmp_path)
    until = time.time() + 1800
    await asyncio.to_thread(store.pool.commit, [PoolFact(str(SECOND), "mark", Mark("rate_limit", until))])
    await asyncio.to_thread(store.pool.choose, (MODEL,), FIRST)
    monkeypatch.setenv("ZETA_ACCOUNT_HOME", str(home))
    await asyncio.to_thread(
        (home / "settings.toml").write_text, '[model_classes]\npair = ["gpt-6.2-sol", "mystery-model"]\n',
    )
    server = ZetaServer(home=home, cwd=tmp_path, socket_path=short_socket_path(home), ws_port=0,
                        ws_discovery=home.parent / "ws.json", provider="codex")
    await await_or_fail(server.start(), what="serve start")
    try:
        # test-contract: seam the serve websocket port and controller token from the started server.
        ws = server._websocket
        subprotocols = ["zeta.v1", f"zeta.bearer.{ws.controller_token}"]
        async with connect(f"ws://127.0.0.1:{ws.port}/", subprotocols=subprotocols) as wire:
            client = ServeClient(websocket=wire)
            hello = await client.request("hello", "hello", {
                "protocol_version": "1.2", "features": ["account_pool_v1"],
            })
            assert "account_pool_status" in hello["result"]["capabilities"]["requests"]
            raw = await client.request("pool", "account_pool_status", {})
    finally:
        await await_or_fail(server.close(), what="serve close")
    assert "result" in raw, raw
    rows = {row["account"]: row for row in raw["result"]["accounts"]}
    assert rows["codex:first"]["picks"] == 1
    assert rows["codex:first"]["headroom"] == pytest.approx(90.0)
    assert rows["codex:second"]["mark"] == {"cause": "rate_limit", "until": pytest.approx(until)}
    assert raw["result"]["alert"] is None
    # the same class rows as /accounts: the configured class (unknown model dropped), then the default
    classes = raw["result"]["classes"]
    assert classes[0] == {"name": "pair", "models": ["gpt-6.2-sol"]}
    assert [row["name"] for row in classes] == ["pair", "default"] and classes[1]["models"]
    text = json.dumps(raw)
    assert _codex_token("first") not in text and "refresh" not in text and "identity" not in text
